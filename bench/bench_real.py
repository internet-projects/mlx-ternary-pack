"""tr-14 real model: stock 2-bit, small, small tuned, small tuned+fused, fast+fused.

Usage: python bench_real14.py MODEL_DIR OUT.json [ROUTE_JSON]  (ROUTE_JSON = bench14.json route)

Older notes (bench_real.py): real model decode/prefill, stock MLX 2-bit vs mlx-ternary-pack T5.

Usage: python bench_real.py MODEL_DIR OUT.json   (TRIT_GEN=tokens, default 200)

MODEL_DIR is any ternary MLX build stored as 2-bit (Bonsai, Loyal-6GB-MLX,
stock mlx-lm prism_hadamard_qwen35). The script:
  1. loads it with stock mlx-lm and times prefill + greedy decode ("q2"),
  2. converts the ternary layers in memory to T5 ("small" mode) and times
     the same run, checking the greedy tokens,
  3. turns them back into stock 2-bit ("fast" mode) and times it again.
Weights are never written to disk.
"""

import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm import load, stream_generate

import mlx_ternary_pack
from mlx_ternary_pack import convert_model, to_fast

GEN = int(os.environ.get("TRIT_GEN", "200"))
PARA = (
    "The harbour town woke slowly. Fishing boats came in with the tide, gulls "
    "followed them, and the market stalls opened one by one along the quay. "
)


def say(*a):
    print(*a, flush=True)


def weight_gb(model):
    return sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9


def run(model, tok, prompt, label, reps=2):
    best = None
    for rep in range(reps):
        mx.reset_peak_memory()
        toks, last = [], None
        t0 = time.perf_counter()
        for r in stream_generate(model, tok, prompt, max_tokens=GEN):
            toks.append(r.token)
            last = r
        wall = time.perf_counter() - t0
        row = {
            "prompt_tokens": last.prompt_tokens,
            "prefill_tps": round(last.prompt_tps, 1),
            "decode_tps": round(last.generation_tps, 2),
            "gen_tokens": last.generation_tokens,
            "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            "wall_s": round(wall, 2),
        }
        say(f"[speed] {label} rep{rep} {row}")
        if best is None or row["decode_tps"] > best["decode_tps"]:
            best = row
    best["tokens"] = toks
    return best


def main():
    path, out = sys.argv[1], sys.argv[2]
    route = None
    if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
        route = json.load(open(sys.argv[3])).get("route")
    import mlx_ternary_pack.layers as ly
    from mlx_ternary_pack import fuse_siblings

    mx.set_cache_limit(2 << 30)
    say("mlx", mx.__version__, "mlx-ternary-pack", mlx_ternary_pack.__version__, "route", route and route["TRIT_P5CFG"], route and route["TRIT_P5_MAXROWS"])
    model, tok = load(path)
    msgs = [{"role": "user", "content": PARA * 12 + "\nWrite a short story that continues this scene."}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    res = {"model": path, "gen": GEN, "route": route}
    res["q2"] = run(model, tok, prompt, "q2")
    t0 = time.perf_counter()
    conv = convert_model(model, verbose=True)
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    res["convert_s"] = round(time.perf_counter() - t0, 1)
    res["converted_layers"] = len(conv)
    res["small_weights_gb"] = round(weight_gb(model), 3)
    res["small"] = run(model, tok, prompt, "small")
    if route:
        ly.P5_CFG.update({int(k): v for k, v in json.loads(route["TRIT_P5CFG"]).items()})
        ly.P5_MAX_ROWS = int(route["TRIT_P5_MAXROWS"])
        res["small_tuned"] = run(model, tok, prompt, "small_tuned")
    t0 = time.perf_counter()
    res["fused_groups"] = fuse_siblings(model)
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    say(f"[info] fused {res['fused_groups']} groups in {time.perf_counter() - t0:.1f} s; weights {weight_gb(model):.3f} GB")
    res["small_fused"] = run(model, tok, prompt, "small_fused")
    to_fast(model, verbose=True)
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    res["fast_fused"] = run(model, tok, prompt, "fast_fused")
    model = None
    gc.collect()
    mx.clear_cache()
    model, tok = load(path)
    res["q2_again"] = run(model, tok, prompt, "q2_again")
    ref = res["q2"]["tokens"]
    for m in ("small", "small_tuned", "small_fused", "fast_fused", "q2_again"):
        if m not in res:
            continue
        t = res[m]["tokens"]
        same = next((i for i, (a, b) in enumerate(zip(ref, t)) if a != b), min(len(ref), len(t)))
        res[m]["same_prefix"] = same
        say(f"[check] {m}: first {same}/{len(ref)} greedy tokens identical to q2")
    for m in ("q2", "small", "small_tuned", "small_fused", "fast_fused", "q2_again"):
        if m in res:
            r = res[m]
            say(f"[done] {m}: prefill {r['prefill_tps']} tok/s, decode {r['decode_tps']} tok/s, peak {r['peak_gb']} GB")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
