"""Expert layers in three forms: MLX 2-bit, five per byte (released kernel), zero-aware (formats_moe.py).

Usage: python bench_moe_formats.py OUT_DIR                 checks, then chained expert blocks
       python bench_moe_formats.py OUT_DIR MODEL_DIR ...   whole models, greedy decoding
Needs mlx-ternary-pack 0.2.0 and its bench/ folder on the path. LOAD = JSON keyword arguments for mlx_lm.load.
"""
import gc
import json
import os
import statistics
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import bench_model_formats as bmf
import bench_moe as bm
from formats_moe import BitcosSwitch
from mlx_ternary_pack import convert_model, moe
from mlx_ternary_pack.layers import TritLinear
from mlx_ternary_pack.moe import TritSwitchLinear

OUT = sys.argv[1]
SHIPPED = list(moe.MOE_CFG)
ZEROS = {"nemotron": 0.311, "maple": 0.4067}
TOKENS = (1, 2, 4, 8, 16)


def random_switch(e, n, k, g, row, z):
    q = bm.fast_random(e, n, k, g, row)
    parts = []
    for i in range(0, e, 32):
        m = min(32, e - i)
        zero = mx.random.uniform(shape=(m, n, k)) < z
        code = mx.where(zero, 1, 2 * mx.random.randint(0, 2, (m, n, k))).astype(mx.uint32).reshape(m, n, k // 16, 16)
        parts.append((code << mx.arange(0, 32, 2, dtype=mx.uint32)).sum(axis=-1).astype(mx.uint32))
        mx.eval(parts[-1])
    q.weight = mx.concatenate(parts)
    mx.eval(q.weight)
    return q


def check():
    n = bad = 0
    for e, out, k, g, row in ((6, 70, 2048, 128, True), (6, 33, 512, 128, True), (5, 40, 2688, 64, False), (4, 37, 1856, 64, False)):
        for z in (0.0, 0.31, 0.41, 1.0):
            q = random_switch(e, out, k, g, row, z)
            t = TritSwitchLinear.from_quantized_switch(q)
            b, dense = BitcosSwitch(t), t.dequantize(mx.float32)
            for dt, tol in ((mx.float16, 3e-3), (mx.bfloat16, 2e-2)):
                for toks, top in ((1, 1), (1, 6), (5, 4)):
                    x = mx.random.normal((1, toks, 1, 1, k)).astype(dt)
                    idx = mx.random.randint(0, e, (1, toks, top)).astype(mx.uint32)
                    x32 = mx.broadcast_to(x.astype(mx.float32), (1, toks, top, 1, k))
                    ref = x32 @ dense[idx].swapaxes(-1, -2)
                    size = (mx.abs(x32) @ mx.abs(dense[idx]).swapaxes(-1, -2)).max().item() + 1e-6
                    for kn in (dict(rows=4, simdgroups=2, blocks=1), dict(rows=8, simdgroups=1, blocks=2), dict(rows=2, simdgroups=4, blocks=1)):
                        BitcosSwitch.knobs = kn
                        y = b(x, idx).astype(mx.float32)
                        err = mx.abs(y - ref).max().item() / max(mx.abs(ref).max().item(), 1e-3 * size)
                        n += 1
                        if not err < tol:
                            bad += 1
                            print("[wrong]", e, out, k, g, row, z, dt, toks, top, kn, err)
    print(f"[check] {n - bad}/{n} pass", flush=True)
    return bad == 0


def blocks():
    res = {}
    for name, cfg in bm.MODELS.items():
        mx.random.seed(0)
        rng = np.random.default_rng(1)
        q = [random_switch(cfg["e"], *cfg[s], cfg["g"], cfg["row"], ZEROS[name]) for s in ("up", "down")]
        t = [TritSwitchLinear.from_quantized_switch(v) for v in q]
        b = [BitcosSwitch(v) for v in t]
        moe.MOE_CFG, moe.MOE_MAX_PAIRS = SHIPPED, 1 << 30
        grid = []
        for r in (2, 4, 8):
            for s in (1, 2, 4):
                for bl in (1, 2):
                    BitcosSwitch.knobs = dict(rows=r, simdgroups=s, blocks=bl)
                    grid.append((bm.block_time(*b, cfg, 1, 30, rng, reps=5), dict(BitcosSwitch.knobs)))
        grid.sort(key=lambda v: v[0])
        BitcosSwitch.knobs = grid[0][1]
        rows = []
        for toks in TOKENS:
            ms = {"mlx2": [], "p5": [], "bitcos": []}
            for _ in range(7):
                for key, pair in (("mlx2", q), ("p5", t), ("bitcos", b)):
                    ms[key].append(bm.block_time(*pair, cfg, toks, 20, rng, reps=1))
            rows.append(dict(tokens=toks, ms=ms, median={k: statistics.median(v) for k, v in ms.items()}))
            print(f"[block] {name} {toks:2d} tokens", {k: f"{statistics.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]" for k, v in ms.items()}, flush=True)
        res[name] = dict(knobs=grid[0][1], grid=grid, rows=rows, zeros=ZEROS[name],
                         bits={"p5": [v.bits_per_weight for v in t], "bitcos": [v.bits_per_weight for v in b]})
        print("[knobs]", name, grid[0], res[name]["bits"], flush=True)
        json.dump(res, open(os.path.join(OUT, "moe_blocks.json"), "w"), indent=1)
        del q, t, b
        gc.collect()
        mx.clear_cache()


class Experts(nn.Module):
    def __init__(self, q, t):
        super().__init__()
        self._q, self._t, self._b = q, t, BitcosSwitch(t)
        self._cast = q.scales.astype(mx.float32), q.biases.astype(mx.float32)
        mx.eval(self._cast)

    def __call__(self, x, indices, sorted_indices=False):
        mode = bmf.MODE
        few = x.shape[-2] == 1 and indices.size <= moe.MOE_MAX_PAIRS
        if mode == "p5" and few:
            return self._t(x, indices, sorted_indices)
        if mode == "bitcos" and few:
            return self._b(x, indices, sorted_indices)
        q = self._q
        if mode == "mlx2 f32":
            y = mx.gather_qmm(x, q.weight, *self._cast, rhs_indices=indices, transpose=True, group_size=q.group_size, bits=2,
                              sorted_indices=sorted_indices).astype(x.dtype)
            return y + mx.expand_dims(q.bias[indices], -2) if "bias" in q else y
        return q(x, indices, sorted_indices)


class Dense(bmf.Switch):
    """bmf.Switch with one more mode: stock 2-bit with FP32 scales."""

    def __init__(self, layer):
        super().__init__(layer, {})
        self._q2f = layer.to_quantized_linear()
        self._q2f.weight = self._q2.weight
        self._q2f.scales, self._q2f.biases = self._q2.scales.astype(mx.float32), self._q2.biases.astype(mx.float32)
        mx.eval(self._q2f.parameters())

    def __call__(self, x):
        return self._q2f(x) if bmf.MODE == "mlx2 f32" else super().__call__(x)


def replace(mod, seen, sources):
    """Swap every packed layer for one that can run in each mode."""
    kids = mod.items() if isinstance(mod, dict) else enumerate(mod)
    for key, v in list(kids):
        path = (id(mod), key)
        if type(v) is TritSwitchLinear:
            mod[key] = Experts(sources[path], v)
            seen["experts"] += 1
        elif type(v) is TritLinear:
            mod[key] = Dense(v)
            seen["dense"] += 1
        elif isinstance(v, (dict, list)):
            replace(v, seen, sources)


def experts_of(mod, out):
    for key, v in list(mod.items() if isinstance(mod, dict) else enumerate(mod)):
        if moe.is_switch_linear(v):
            out[(id(mod), key)] = v
        elif isinstance(v, (dict, list)):
            experts_of(v, out)
    return out


def model(path, knobs):
    from mlx_lm import load, stream_generate

    moe.MOE_CFG, moe.MOE_MAX_PAIRS = SHIPPED, 384
    m, tok = load(path, **json.loads(os.environ.get("LOAD", "{}")))
    name = "maple" if "maple" in path.lower() else "nemotron"
    if name in knobs:
        BitcosSwitch.knobs = knobs[name]["knobs"]
    sources = experts_of(m, {})
    convert_model(m, verbose=False)
    seen = dict(experts=0, dense=0)
    replace(m, seen, sources)
    gc.collect()
    mx.clear_cache()
    print("[model]", path, seen, BitcosSwitch.knobs, f"{mx.get_active_memory() / 1e9:.1f} GB held", flush=True)
    if not seen["experts"]:
        sys.exit("no packed expert layer found")
    prompt = tok.apply_chat_template([{"role": "user", "content": bmf.PARA * 6 + "\nWrite a short story that continues this scene."}],
                                     add_generation_prompt=True)
    modes = ["mlx2", "mlx2 f32", "p5", "bitcos"]
    runs, tokens = {k: [] for k in modes}, {}
    for rep in range(bmf.REPS + 1):
        for bmf.MODE in (modes if rep % 2 else modes[::-1]):
            toks = []
            for r in stream_generate(m, tok, prompt, max_tokens=bmf.GEN):
                toks.append(r.token)
            tokens[bmf.MODE] = toks
            if rep:
                runs[bmf.MODE].append(r.generation_tps)
    for k in modes:
        same = next((i for i, (a, b) in enumerate(zip(tokens["mlx2"], tokens[k])) if a != b), len(tokens[k]))
        print(f"[decode] {name} {k:8s} {statistics.median(runs[k]):.1f} tok/s [{min(runs[k]):.1f}, {max(runs[k]):.1f}], first {same} tokens as mlx2", flush=True)
    json.dump(dict(model=os.path.basename(path.rstrip("/")), mlx=mx.__version__, layers=seen, runs=runs, tokens=tokens,
                   knobs=BitcosSwitch.knobs), open(os.path.join(OUT, f"moe_model_{name}.json"), "w"))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        if not check():
            sys.exit(3)
        blocks()
    else:
        f = os.path.join(OUT, "moe_blocks.json")
        for p in sys.argv[2:]:
            model(p, json.load(open(f)) if os.path.exists(f) else {})
            gc.collect()
            mx.clear_cache()
