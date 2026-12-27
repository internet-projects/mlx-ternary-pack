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


MODES = ("small", "fast", "stock")


def env_mode():
    mode = os.environ.get("MLX_TERNARY_MODE", "small")
    if mode not in MODES:
        raise ValueError(f"MLX_TERNARY_MODE must be one of {', '.join(MODES)}")
    return mode


def _get_module(model, path):
    for p in path.split("."):
        model = model[int(p)] if isinstance(model, list) else getattr(model, p)
    return model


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


def _verify(src, new, kind):
    """Bit-exact check of one converted layer against its source module.
    Returns the number of mismatching elements (0 = exact)."""
    import numpy as np

    tl = new.inner if kind == "hadamard" else new
    if kind == "switch":
        back = tl.to_quantized_switch()
        return sum(int(mx.sum(getattr(back, a) != getattr(src, a)).item()) for a in ("weight", "scales", "biases"))
    if kind == "bitlinear":
        from . import planar, pack

        w = np.array(src.weight)
        n = src.out_features
        codes = np.concatenate([(w >> (2 * i)) & 3 for i in range(4)], axis=0)[:n].astype(np.int8) - 1
        unpack = planar.unpack_trits if tl.layout == "p5" else pack.unpack_trits
        got = unpack(np.array(tl.trits), tl.input_dims, tl.group_size)
        return int((got != codes).sum())
    back = tl.to_quantized_linear()
    bad = int(mx.sum(back.weight != src.weight).item())
    bad += int(mx.sum(back.scales != src.scales).item())
    sb = src.biases if src.biases is not None else None
    if sb is not None:
        bad += int(mx.sum(back.biases != sb).item())
    return bad


def convert_model(model: nn.Module, predicate=None, verbose=True, verify=False, embeddings=True):
    """Replace every ternary-exact affine 2-bit QuantizedLinear and
    QuantizedSwitchLinear (mixture-of-experts layers), and, with
    embeddings=True, 2-bit QuantizedEmbedding, with the packed layer.

    predicate(path, module) -> bool can restrict which layers convert.
    verify=True checks every converted layer bit for bit against its source
    (codes, scales, biases) and records "mismatch" per layer (0 = exact).
    Returns {path: {"group_size": g, ...}} for the converted layers.
    """
    from .layers import TritEmbedding
    from .moe import TritSwitchLinear, is_switch_linear

    converted = {}
    skipped = []
    from . import hadamard

    for path, mod in _named_modules(model):
        had = hadamard.is_hadamard_linear(mod)
        bit = type(mod).__name__ == "BitLinear"
        emb = embeddings and isinstance(mod, nn.QuantizedEmbedding)
        switch = is_switch_linear(mod)
        if not (had or bit or emb or switch or isinstance(mod, nn.QuantizedLinear)):
            continue
        if predicate is not None and not predicate(path, mod):
            continue
        try:
            if had:
                new, kind = hadamard.from_hadamard_linear(mod), "hadamard"
            elif bit:
                new, kind = TritLinear.from_bitlinear(mod), "bitlinear"
            elif switch:
                new, kind = TritSwitchLinear.from_quantized_switch(mod), "switch"
            elif emb:
                if getattr(mod, "mode", "affine") != "affine" or mod.bits != 2:
                    raise ValueError("embedding is not affine 2-bit")
                new, kind = TritEmbedding.from_quantized_embedding(mod), "embedding"
            else:
                new, kind = TritLinear.from_quantized_linear(mod), "linear"
        except ValueError as e:
            skipped.append((path, str(e)))
            continue
        tl = new.inner if had else new
        ent = {"group_size": tl.group_size, "layout": tl.layout}
        if had:
            ent["hadamard_block"] = mod.block
        if emb:
            ent["kind"] = "embedding"
        if switch:
            # with one scale per row the input width can't be read off the scales
            ent.update(kind="switch", input_dims=tl.input_dims)
        if verify:
            mx.eval(tl.trits, tl.tscales)
            ent["mismatch"] = _verify(mod, new, kind)
        _set_module(model, path, new)
        converted[path] = ent
    if verbose:
        nemb = sum(1 for v in converted.values() if v.get("kind") == "embedding")
        nsw = sum(1 for v in converted.values() if v.get("kind") == "switch")
        print(f"[mlx_ternary_pack] converted {len(converted)} layers ({nemb} embeddings, {nsw} expert layers), "
              f"skipped {len(skipped)}")
        if verify:
            bad = sum(v["mismatch"] for v in converted.values())
            print(f"[mlx_ternary_pack] bit-exact check: {bad} mismatching elements over {len(converted)} layers")
        for p, why in skipped[:10]:
            print(f"[mlx_ternary_pack]   skip {p}: {why}")
    return converted


def save_model(model, src_path, dst_path, converted, group_size=None, shard_gb=5.0):
    """Save a converted model. Copies tokenizer/config files from src_path."""
    if group_size is None:  # the usual one; every layer entry names its own
        sizes = [v.get("group_size", 128) for v in converted.values()] or [128]
        group_size = max(set(sizes), key=sizes.count)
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
        "layers": {p: {k: v for k, v in e.items() if k != "mismatch"} for p, e in converted.items()},
    }
    if cfg.get("model_file"):
        # The source brings its own model code; our loader builds on that file.
        cfg["trit"]["base_model_file"] = cfg["model_file"]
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


def to_fast(model, stock=False, verbose=False):
    """Unpack every packed layer to 2 bits per weight.

    The download stays small; in memory the layers take about 21% more than
    packed and decode faster. stock=True gives MLX's own 2-bit layers instead
    of ours, which reproduce the source model exactly.

    One layer at a time, so that packed and unpacked weights are not in memory
    together (unless the caller still holds the packed arrays)."""
    from .layers import TritEmbedding
    from .moe import TritSwitchLinear

    paths = [p for p, m in _named_modules(model) if isinstance(m, (TritLinear, TritSwitchLinear))]
    for path in paths:
        mod = _get_module(model, path)
        if not stock:
            new = mod.to_fast()
        elif isinstance(mod, TritSwitchLinear):
            new = mod.to_quantized_switch()
        elif isinstance(mod, TritEmbedding):
            new = mod.to_quantized_embedding()
        else:
            new = mod.to_quantized_linear()
        mx.eval(new.parameters())
        _set_module(model, path, new)
        del mod, new
        mx.clear_cache()
    if verbose:
        print(f"[mlx_ternary_pack] {'stock' if stock else 'fast'} mode: {len(paths)} layers in 2 bits")
    return len(paths)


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
        if ent.get("kind") == "switch":
            from .moe import TritSwitchLinear

            _set_module(model, path, TritSwitchLinear(
                ent["input_dims"], tr.shape[1], tr.shape[0], bias=f"{wpath}.bias" in weights, group_size=g,
                row_scale=sc.shape[2] == 1 and ent["input_dims"] > g, scale_dtype=sc.dtype))
            continue
        n = tr.shape[0]
        k = sc.shape[1] * g
        if ent.get("kind") == "embedding":
            from .layers import TritEmbedding

            _set_module(model, path, TritEmbedding(
                n, k, group_size=g, affine=f"{wpath}.tbiases" in weights,
                scale_dtype=sc.dtype, layout=ent.get("layout", ldef)))
            continue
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

    mode "small": weights stay packed in memory (about 22% less than MLX 2-bit).
    mode "fast": unpacked to 2 bits at load, with our kernels for decoding.
    mode "stock": unpacked to MLX's own 2-bit layers, exactly the source model.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    from mlx_lm import utils as lm_utils

    model_path = Path(model_path)
    # Installed kit: build the stock mlx-lm model, never the shipped model_file.
    # Models mlx-lm does not know (base_model_file) need their own code, which
    # mlx-lm runs only with trust_remote_code=True.
    base_file = json.loads((model_path / "config.json").read_text()).get("trit", {}).get("base_model_file")
    kw["model_config"] = dict(kw.get("model_config") or {}, model_file=base_file)
    model, config = lm_utils.load_model(model_path, lazy=True, strict=False, **kw)
    weights = {}
    for wf in sorted(glob.glob(str(model_path / "model*.safetensors"))):
        weights.update(mx.load(wf))
    if hasattr(model, "sanitize"):
        # Sanitize may rename keys (e.g. strip prefixes); apply it to ours too.
        weights = model.sanitize(weights)
    install_trit_layers(model, config.get("trit", {}), weights)
    model.load_weights(list(weights.items()), strict=True)
    del weights  # or the packed arrays stay in memory beside the unpacked ones
    if mode != "small":
        to_fast(model, stock=mode == "stock")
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


def load(model_path, tokenizer_config=None, lazy=False, mode="small", **kw):
    """Like mlx_lm.load(): returns (model, tokenizer)."""
    from mlx_lm import utils as lm_utils

    model_path = Path(model_path)
    model, config = load_model(model_path, lazy=lazy, mode=mode, **kw)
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
            return load_model(model_path, lazy=lazy, mode=env_mode(), model_config=model_config, **kw)
        finally:
            lm_utils.load_model = patched

    patched._mlx_ternary_pack = True
    lm_utils.load_model = patched


def patch_mlx_vlm():
    """Make mlx_vlm.load (and its generate / chat / server tools) load
    1.75-bit directories, vision included. Mode from MLX_TERNARY_MODE."""
    from mlx_vlm import utils as vlm_utils

    gma = vlm_utils.get_model_and_args
    if not getattr(gma, "_mlx_ternary_pack", False):
        # Our repos name a text-only model file for plain mlx-lm; with the kit,
        # mlx-vlm must build its own (vision) model instead.
        def get_model_and_args(config, *a, **kw):
            if isinstance(config, dict) and "trit" in config and config.get("model_file"):
                config = {k: v for k, v in config.items() if k != "model_file"}
            return gma(config, *a, **kw)

        get_model_and_args._mlx_ternary_pack = True
        vlm_utils.get_model_and_args = get_model_and_args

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
        mode = env_mode()
        if mode != "small":
            if isinstance(weights, dict):
                weights.clear()  # the model has them; mlx-vlm does not read them again
            to_fast(m, stock=mode == "stock")
        return out

    patched._mlx_ternary_pack = True
    vlm_utils.load_model_weights = patched
