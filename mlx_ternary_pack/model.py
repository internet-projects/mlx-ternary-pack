"""Whole-model helpers: convert any mlx-lm model, save and load T5 builds.

A T5 model directory is a normal mlx-lm directory (config.json, tokenizer,
model*.safetensors). Ternary layers keep their usual module path and store
`trits`, `tscales` (and optionally `tbiases`, `bias`). config.json gets a
"trit" section:

    "trit": {"format": "t5", "version": 1, "group_size": 128,
             "layers": {"model.layers.0.mlp.down_proj": {"group_size": 128}, ...}}

Every other layer (embeddings, head, norms, non-ternary linears) loads
exactly as mlx-lm would load it, including its own "quantization" entries.
"""

from __future__ import annotations

import glob
import os
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .layers import TritLinear

FORMAT = "t5"
VERSION = 2  # 2 adds "layout" ("t5" or "p5"); version-1 files are "t5"


def _named_modules(model):
    return [(p, m) for p, m in model.named_modules() if p]


def _set_module(model, path, new):
    parts = path.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if isinstance(parent, list) else getattr(parent, p)
    last = parts[-1]
    if isinstance(parent, list):
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def convert_model(model: nn.Module, predicate=None, verbose=True):
    """Replace every ternary-exact affine 2-bit QuantizedLinear with TritLinear.

    predicate(path, module) -> bool can restrict which layers convert.
    Returns {path: {"group_size": g}} for the converted layers.
    """
    converted = {}
    skipped = []
    from . import hadamard

    for path, mod in _named_modules(model):
        had = hadamard.is_hadamard_linear(mod)
        bit = type(mod).__name__ == "BitLinear"
        if not (had or bit or isinstance(mod, nn.QuantizedLinear)):
            continue
        if predicate is not None and not predicate(path, mod):
            continue
        try:
            if had:
                new = hadamard.from_hadamard_linear(mod)
            elif bit:
                new = TritLinear.from_bitlinear(mod)
            else:
                new = TritLinear.from_quantized_linear(mod)
        except ValueError as e:
            skipped.append((path, str(e)))
            continue
        _set_module(model, path, new)
        tl = new.inner if had else new
        converted[path] = {"group_size": tl.group_size, "layout": tl.layout}
        if had:
            converted[path]["hadamard_block"] = mod.block
    if verbose:
        print(f"[mlx_ternary_pack] converted {len(converted)} layers, skipped {len(skipped)}")
        for p, why in skipped[:10]:
            print(f"[mlx_ternary_pack]   skip {p}: {why}")
    return converted


def save_model(model, src_path, dst_path, converted, group_size=128, shard_gb=5.0):
    """Save a converted model. Copies tokenizer/config files from src_path."""
    if any(type(m).__name__ == "FusedSlice" for _, m in model.named_modules()):
        raise ValueError("save the model before fuse_siblings (fused models are inference-only)")
    src, dst = Path(src_path), Path(dst_path)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.startswith("model") and f.suffix != ".safetensors":
            shutil.copy2(f, dst / f.name)
    cfg = json.loads((src / "config.json").read_text())
    q = cfg.get("quantization")
    if isinstance(q, dict):
        for p in converted:
            q.pop(p, None)
    layouts = {v.get("layout", "t5") for v in converted.values()} or {"t5"}
    cfg["trit"] = {
        "format": FORMAT,
        "version": VERSION,
        "group_size": group_size,
        "layout": layouts.pop() if len(layouts) == 1 else "mixed",
        "layers": converted,
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    weights = dict(tree_flatten(model.parameters()))
    shards, cur, size = [], {}, 0
    limit = int(shard_gb * (1 << 30))
    for k in sorted(weights):
        v = weights[k]
        if cur and size + v.nbytes > limit:
            shards.append(cur)
            cur, size = {}, 0
        cur[k] = v
        size += v.nbytes
    if cur:
        shards.append(cur)
    index = {"metadata": {"total_size": sum(v.nbytes for v in weights.values())}, "weight_map": {}}
    for i, sh in enumerate(shards):
        name = (
            "model.safetensors"
            if len(shards) == 1
            else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        )
        mx.save_safetensors(str(dst / name), sh, metadata={"format": "mlx"})
        for k in sh:
            index["weight_map"][k] = name
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    return dst


def _trit_layers_from_weights(weights):
    paths = {}
    for k in weights:
        if k.endswith(".trits"):
            paths[k[: -len(".trits")]] = None
    return paths


def to_fast(model, verbose=False):
    """Turn every TritLinear back into a stock MLX 2-bit QuantizedLinear.

    "fast" mode: the download stays small, but in memory the layers run at
    stock 2-bit speed (and use 2-bit memory)."""
    n = 0
    for path, mod in _named_modules(model):
        if isinstance(mod, TritLinear):
            _set_module(model, path, mod.to_quantized_linear())
            n += 1
    if verbose:
        print(f"[mlx_ternary_pack] fast mode: {n} layers as MLX 2-bit")
    return n


def install_trit_layers(model, tcfg, weights):
    """Put empty TritLinear (or Hadamard-wrapped) layers at every packed path,
    sized from the checkpoint tensors, so load_weights can fill them."""
    layers = tcfg.get("layers") or _trit_layers_from_weights(weights)
    gdef = tcfg.get("group_size", 128)
    ldef = tcfg.get("layout", "t5") if tcfg.get("layout") != "mixed" else "t5"
    for path in layers:
        ent = (layers[path] or {}) if isinstance(layers, dict) else {}
        g = ent.get("group_size", gdef)
        hblock = ent.get("hadamard_block")
        wpath = f"{path}.inner" if hblock is not None else path
        tr = weights[f"{wpath}.trits"]
        sc = weights[f"{wpath}.tscales"]
        n = tr.shape[0]
        k = sc.shape[1] * g
        layer = TritLinear(
            k,
            n,
            bias=f"{wpath}.bias" in weights,
            group_size=g,
            affine=f"{wpath}.tbiases" in weights,
            scale_dtype=sc.dtype,
            layout=ent.get("layout", ldef),
        )
        if hblock is not None:
            from .hadamard import HadamardTritLinear

            signs = mx.ones((k,), dtype=mx.float32) if hblock else None
            layer = HadamardTritLinear(hblock, signs, layer)
        _set_module(model, path, layer)


def load_model(model_path, lazy=False, mode="small", fuse=None, **kw):
    """Load a T5 model directory with mlx-lm's model classes.

    mode "small": weights stay packed in memory (about 22% less than 2-bit,
    slower decode). mode "fast": transcode to stock MLX 2-bit at load.
    """
    if mode not in ("small", "fast"):
        raise ValueError("mode must be 'small' or 'fast'")
    from mlx_lm import utils as lm_utils

    model_path = Path(model_path)
    # Installed kit: build the stock mlx-lm model, never the shipped model_file.
    kw["model_config"] = dict(kw.get("model_config") or {}, model_file=None)
    model, config = lm_utils.load_model(model_path, lazy=True, strict=False, **kw)
    weights = {}
    for wf in sorted(glob.glob(str(model_path / "model*.safetensors"))):
        weights.update(mx.load(wf))
    if hasattr(model, "sanitize"):
        # Sanitize may rename keys (e.g. strip prefixes); apply it to ours too.
        weights = model.sanitize(weights)
    install_trit_layers(model, config.get("trit", {}), weights)
    model.load_weights(list(weights.items()), strict=True)
    if mode == "fast":
        mx.eval(model.parameters())
        to_fast(model)
    if fuse is None:
        fuse = os.environ.get("TRIT_FUSE", "0") == "1"
    if fuse:
        from .fuse import fuse_siblings

        mx.eval(model.parameters())
        fuse_siblings(model)
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    return model, config


def load(model_path, tokenizer_config=None, lazy=False, mode="small"):
    """Like mlx_lm.load(): returns (model, tokenizer)."""
    from mlx_lm import utils as lm_utils

    model_path = Path(model_path)
    model, config = load_model(model_path, lazy=lazy, mode=mode)
    tok = lm_utils.load_tokenizer(
        model_path, tokenizer_config or {}, eos_token_ids=config.get("eos_token_id")
    )
    return model, tok


def patch_mlx_lm():
    """Make mlx_lm.load / mlx_lm.generate CLI understand T5 directories."""
    from mlx_lm import utils as lm_utils

    orig = lm_utils.load_model
    if getattr(orig, "_mlx_ternary_pack", False):
        return

    def patched(model_path, lazy=False, strict=True, model_config=None, **kw):
        cfg = json.loads((Path(model_path) / "config.json").read_text())
        if "trit" not in cfg:
            return orig(model_path, lazy=lazy, strict=strict, model_config=model_config, **kw)
        lm_utils.load_model = orig
        try:
            mode = os.environ.get("MLX_TERNARY_MODE", "small")
            return load_model(model_path, lazy=lazy, mode=mode, model_config=model_config, **kw)
        finally:
            lm_utils.load_model = patched

    patched._mlx_ternary_pack = True
    lm_utils.load_model = patched


def patch_mlx_vlm():
    """Make mlx_vlm.load (and its generate / chat / server tools) load
    1.75-bit directories, vision included. Mode from MLX_TERNARY_MODE."""
    from mlx_vlm import utils as vlm_utils

    orig = vlm_utils.load_model_weights
    if getattr(orig, "_mlx_ternary_pack", False):
        return

    def patched(model, config, weights, model_path, *a, **kw):
        tcfg = config.get("trit")
        if not tcfg:
            return orig(model, config, weights, model_path, *a, **kw)
        install_trit_layers(model, tcfg, weights)
        q = config.get("quantization")
        if isinstance(q, dict):
            # packed paths are not stock-quantized layers
            for p in list(tcfg.get("layers") or {}):
                q.pop(p, None)
        out = orig(model, config, weights, model_path, *a, **kw)
        m = out[0] if isinstance(out, tuple) else out
        if os.environ.get("MLX_TERNARY_MODE", "small") == "fast":
            mx.eval(m.parameters())
            to_fast(m)
        return out

    patched._mlx_ternary_pack = True
    vlm_utils.load_model_weights = patched
