"""Repack a ready ternary MLX model (2-bit ternary layers) into the 1.75-bit format.

    mlx-ternary-pack repack SRC_DIR DST_DIR [--check-tokens 32]

Lossless: every ternary 2-bit layer becomes packed trits (planar layout); all
other tensors are kept as they are, including tensors mlx-lm does not load
(vision tower, MTP head), which go to an extra shard so nothing is lost.
Every packed layer is checked bit for bit against the source, and
trit-manifest.json stores a SHA-256 per file and per tensor. Then reloads DST with mlx_ternary_pack.load_model (small and fast) and checks that the
first greedy tokens match the source model.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

from .model import convert_model, load_model, save_model
from .model_file import add_model_file
from .manifest import write_manifest


def greedy(model, tok, n):
    from mlx_lm import stream_generate

    msgs = [{"role": "user", "content": "Write two sentences about the sea."}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except Exception:
        prompt = "Write two sentences about the sea."
    return [r.token for r in stream_generate(model, tok, prompt, max_tokens=n)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlx-ternary-pack repack")
    ap.add_argument("src", help="local folder or Hugging Face repo id of a ternary 2-bit MLX build")
    ap.add_argument("dst")
    ap.add_argument("--check-tokens", type=int, default=32)
    a = ap.parse_args(argv)
    from mlx_lm import load
    from mlx.utils import tree_flatten

    src, dst = Path(a.src), Path(a.dst)
    if not src.exists():  # a Hugging Face repo id
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(a.src))
    if dst.exists():
        shutil.rmtree(dst)
    t0 = time.perf_counter()
    model, tok = load(str(src))
    ref = greedy(model, tok, a.check_tokens)
    conv = convert_model(model, verbose=True, verify=True)
    exact = dict(layers=len(conv), embeddings=sum(1 for v in conv.values() if v.get("kind") == "embedding"),
                 mismatching_elements=sum(v["mismatch"] for v in conv.values()))
    if exact["mismatching_elements"]:
        sys.exit(f"[repack] STOP: packed weights differ from the source: {exact}")
    mx.eval(model.parameters())
    save_model(model, src, dst, conv)
    add_model_file(dst)  # plain mlx-lm can load it with --trust-remote-code
    saved = set(dict(tree_flatten(model.parameters())).keys())
    del model
    gc.collect()
    mx.clear_cache()

    # keep tensors the text model does not load (vision, MTP, ...)
    conv_bases = set(conv)
    extra = {}
    for f in sorted(glob.glob(str(src / "model*.safetensors"))):
        for k, v in mx.load(f).items():
            base = k.rsplit(".", 1)[0]
            if k in saved or base in conv_bases or ("language_model." + k) in saved:
                continue
            if any(k.endswith(s) for s in (".weight", ".scales", ".biases")) and (
                base in conv_bases or ("language_model." + base) in conv_bases
            ):
                continue
            extra[k] = v
    idx_path = dst / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    if extra:
        mx.save_safetensors(str(dst / "model-extra.safetensors"), extra, metadata={"format": "mlx"})
        for k, v in extra.items():
            idx["weight_map"][k] = "model-extra.safetensors"
            idx["metadata"]["total_size"] += v.nbytes
        idx_path.write_text(json.dumps(idx, indent=2) + "\n")
    src_gb = sum(os.path.getsize(f) for f in glob.glob(str(src / "*.safetensors"))) / 1e9
    dst_gb = sum(os.path.getsize(f) for f in glob.glob(str(dst / "*.safetensors"))) / 1e9
    print(f"[repack] {len(conv)} layers packed, {len(extra)} extra tensors kept; {src_gb:.3f} -> {dst_gb:.3f} GB "
          f"in {time.perf_counter() - t0:.0f} s")
    out = dict(src=str(src), dst=str(dst), layers=len(conv), extra=len(extra), src_gb=src_gb, dst_gb=dst_gb,
               bit_exact=exact)
    for mode in ("small", "fast"):
        m2, _ = load_model(dst, mode=mode)
        toks = greedy(m2, tok, a.check_tokens)
        same = next((i for i, (x, y) in enumerate(zip(ref, toks)) if x != y), min(len(ref), len(toks)))
        out[f"{mode}_same"] = same
        print(f"[check] {mode}: first {same}/{len(ref)} greedy tokens identical to the source")
        del m2
        gc.collect()
        mx.clear_cache()
    out["text"] = tok.decode(ref)
    (dst / "repack-check.json").write_text(json.dumps(out, indent=1) + "\n")
    m = write_manifest(dst, check={k: out[k] for k in ("bit_exact", "small_same", "fast_same")})
    print(f"[repack] wrote {m.name}")


if __name__ == "__main__":
    main()
