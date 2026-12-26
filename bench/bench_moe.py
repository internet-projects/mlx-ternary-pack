"""Expert-layer kernels: correctness, then speed at real model shapes (Metal).

1. pack on the GPU against numpy, kernel output against dequantized weights
   (groups of 32 / 64 / 128, scales per group and per row, 1 to 40 pairs,
   three dtypes, all knobs), and the layer in every call shape mlx-lm uses
2. a chained expert block (project up, activation, project down, sum over the
   experts) with the shapes of Nemotron 3.5 Lightning 30B-A3B and Maple 20B-A1B,
   random experts at every step: stock 2-bit gather_qmm against the gather
   kernel's settings and against the 2-bit transcode, for 1 to 64 tokens

Usage: python bench/bench_moe.py OUT_DIR [--quick]    (exit 3 on a wrong result)
"""

from __future__ import annotations

import itertools
import json
import os
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlx_lm.models.switch_layers import QuantizedSwitchLinear  # noqa: E402

from mlx_ternary_pack import kernels_moe, moe, planar  # noqa: E402
from mlx_ternary_pack.layers import TritLinear  # noqa: E402

mx.set_cache_limit(2 << 30)
OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "moe-out"
QUICK = "--quick" in sys.argv
os.makedirs(OUT, exist_ok=True)
res = {"mlx": mx.__version__, "correct": {}, "errors": [], "grid": {}, "tokens": {}}


def save():
    with open(os.path.join(OUT, "bench_moe.json"), "w") as f:
        json.dump(res, f, indent=1)


def words(t):
    c = (t + 1).astype(np.uint32).reshape(*t.shape[:-1], -1, 16)
    return (c << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32)


def switch(e, n, k, g, rng, row=False, dt=mx.float16):
    q = QuantizedSwitchLinear(g, 1, 1, bias=False, group_size=g, bits=2)
    q.weight = mx.array(words(rng.integers(-1, 2, size=(e, n, k), dtype=np.int8)))
    s = (rng.random((e, n, 1 if row else k // g)) * 0.02 + 0.005).astype(np.float32)
    q.scales = mx.contiguous(mx.broadcast_to(mx.array(s).astype(dt), (e, n, k // g)))
    q.biases = -q.scales
    return q


def check(knobs=None):
    rng = np.random.default_rng(0)
    knobs = knobs or [dict(rows=r, simdgroups=s, blocks=b, lut=lut)
             for r, s, b, lut in [(4, 2, 4, "tg"), (4, 2, 4, "const"), (1, 1, 1, "tg"), (2, 4, 2, "tg"),
                                  (8, 1, 8, "const"), (8, 2, 1, "tg"), (4, 4, 8, "tg")]]
    n = bad = 0
    for e, out, k, g, row in [(5, 40, 1856, 64, 0), (4, 37, 2688, 64, 0), (6, 33, 2048, 128, 1), (6, 70, 512, 128, 1),
                              (3, 50, 640, 128, 0), (3, 20, 224, 32, 0), (4, 16, 128, 128, 0)]:
        q = switch(e, out, k, g, rng, bool(row))
        w = np.array(q.weight)
        t = moe.TritSwitchLinear.from_quantized_switch(q, chunk=2)
        d = ((w[..., None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(e * out, k).astype(np.int8) - 1
        ok = np.array_equal(np.array(t.trits).reshape(e * out, -1), planar.pack_trits(d, g))
        b = t.to_quantized_switch()
        ok = ok and all(mx.array_equal(getattr(b, a), getattr(q, a)).item() for a in ("weight", "scales", "biases"))
        n += 1
        if not ok:
            bad += 1
            res["errors"].append(dict(what="pack", e=e, out=out, k=k, g=g, row=row))
        dense = t.dequantize(mx.float32)
        for dt, tol in ((mx.float32, 1e-5), (mx.float16, 3e-3), (mx.bfloat16, 2e-2)):
            for p in (1, 2, 3, 6, 8, 40):
                m = max(1, p // 3)
                x = mx.array(rng.standard_normal((m, k)).astype(np.float32)).astype(dt)
                lhs = mx.array(rng.integers(0, m, p).astype(np.uint32))
                rhs = mx.array(rng.integers(0, e, p).astype(np.uint32))
                ref = (dense[rhs] @ x.astype(mx.float32)[lhs][..., None])[..., 0]
                scale = mx.abs(ref).max().item() + 1e-6
                for kn in knobs:
                    y = kernels_moe.p5_gather_qmv(x, t.trits, t.tscales, lhs, rhs, k, g, **kn)
                    err = mx.abs(y.astype(mx.float32) - ref).max().item() / scale
                    n += 1
                    if not err < tol:
                        bad += 1
                        res["errors"].append(dict(what="kernel", k=k, g=g, row=row, dt=str(dt), p=p, err=err, **kn))
        # the layer itself, in mlx-lm's unsorted and sorted call shapes, below and above the pair limit
        for toks, top in ((1, 2), (5, 3), (60, 3)):
            x = mx.array(rng.standard_normal((1, toks, 1, 1, k)).astype(np.float32)).astype(mx.float16)
            idx = mx.array(rng.integers(0, e, (1, toks, top)).astype(np.uint32))
            order = mx.argsort(idx.reshape(-1))
            xs = x.reshape(toks, 1, k)[order // top]
            for a, b2 in ((t(x, idx), q(x, idx)),
                          (t(xs, idx.reshape(-1)[order], sorted_indices=True),
                           q(xs, idx.reshape(-1)[order], sorted_indices=True))):
                err = (mx.abs(a - b2).max() / (mx.abs(b2).max() + 1e-6)).item()
                n += 1
                if a.shape != b2.shape or not err < 5e-3:
                    bad += 1
                    res["errors"].append(dict(what="layer", k=k, g=g, toks=toks, err=err))
    # ordinary layers with groups of 64, at the widths of the hybrid model
    for out, k in ((70, 1856), (64, 2688), (50, 3712), (40, 4096)):
        q = switch(1, out, k, 64, rng)
        d = ((np.array(q.weight)[0][..., None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(out, k)
        t = TritLinear.from_trits(d.astype(np.int8) - 1, q.scales[0], group_size=64, layout="p5")
        for m in (1, 2, 3, 4, 9):
            x = mx.array(rng.standard_normal((m, k)).astype(np.float32)).astype(mx.float16)
            ref = mx.quantized_matmul(x, q.weight[0], q.scales[0], q.biases[0], transpose=True, group_size=64, bits=2)
            err = (mx.abs(t(x) - ref).max() / mx.abs(ref).max()).item()
            n += 1
            if not err < 5e-3:
                bad += 1
                res["errors"].append(dict(what="linear g64", k=k, m=m, err=err))
    res["correct"] = dict(checks=n, wrong=bad)
    save()
    print("correctness:", res["correct"], flush=True)
    if bad:
        print(json.dumps(res["errors"][:10], indent=1))
        sys.exit(3)


MODELS = {
    # experts, per token, (out, in) of both projections, group, row scale, dtype, gated activation
    "nemotron": dict(e=128, top=6, up=(1856, 2688), down=(2688, 1856), g=64, row=False, glu=False),
    "maple": dict(e=256, top=8, up=(1024, 2048), down=(2048, 512), g=128, row=True, glu=True),
}


def fast_random(e, n, k, g, row):
    """Random ternary expert layer at full size, made on the GPU."""
    q = QuantizedSwitchLinear(g, 1, 1, bias=False, group_size=g, bits=2)
    lo = mx.random.randint(0, 2**16, (e, n, k // 16), dtype=mx.uint32)
    hi = mx.random.randint(0, 2**16, (e, n, k // 16), dtype=mx.uint32)
    a = lo | (hi << 16)
    q.weight = a & ~((a >> 1) & 0x55555555)  # 3 -> 2
    s = mx.random.uniform(0.005, 0.02, (e, n, 1 if row else k // g)).astype(mx.float16)
    q.scales = mx.contiguous(mx.broadcast_to(s, (e, n, k // g)))
    q.biases = -q.scales
    mx.eval(q.weight, q.scales, q.biases)
    return q


def block_time(up, down, cfg, toks, steps, rng, how="layer", reps=5):
    """Milliseconds per expert block, chained so nothing can run in parallel."""
    e, top, k = cfg["e"], cfg["top"], cfg["up"][1]
    n = toks * top

    def call(lay, x, idx, **kw):
        if how == "q2":  # transcode to 2-bit, then the stock product
            s = lay.group_scales()
            return mx.gather_qmm(x, lay._q2_words(), s, -s, rhs_indices=idx, transpose=True, group_size=lay.group_size,
                                 bits=2, **kw)
        return lay(x, idx, **kw)

    def run():
        x = mx.random.normal((1, toks, k)).astype(mx.float16)
        ids = [mx.array(np.sort(np.stack([rng.choice(e, top, replace=False) for _ in range(toks)]), 1)
                        .astype(np.uint32))[None] for _ in range(steps)]
        mx.eval(x, ids)
        t0 = time.perf_counter()
        for idx in ids:
            h = x[..., None, None, :]
            kw = {}
            if n >= 64:  # mlx-lm sorts from here on
                order = mx.argsort(idx.reshape(-1))
                h, idx2, kw = h.reshape(toks, 1, k)[order // top], idx.reshape(-1)[order], dict(sorted_indices=True)
            else:
                idx2 = idx
            h = call(up, h, idx2, **kw)
            if cfg["glu"]:
                a, b = mx.split(h, 2, axis=-1)
                h = mx.maximum(b, 0) * a
            else:
                h = mx.maximum(h, 0)
            h = call(down, h, idx2, **kw)
            if n >= 64:
                h = h[mx.argsort(order)].reshape(1, toks, top, 1, k)
            y = h.squeeze(-2).sum(-2)
            x = y / (mx.abs(y).max() + 1e-3)
        mx.eval(x)
        return (time.perf_counter() - t0) * 1e3 / steps

    run()
    return statistics.median(run() for _ in range(reps))


def bench(name):
    cfg = MODELS[name]
    rng = np.random.default_rng(1)
    mx.random.seed(0)
    qu, qd = (fast_random(cfg["e"], *cfg[s], cfg["g"], cfg["row"]) for s in ("up", "down"))
    t0 = time.perf_counter()
    tu, td = (moe.TritSwitchLinear.from_quantized_switch(q) for q in (qu, qd))
    mx.eval(tu.trits, td.trits, tu.tscales, td.tscales)
    print(f"{name}: packed two expert layers in {time.perf_counter() - t0:.1f} s, "
          f"{tu.bits_per_weight:.3f} / {td.bits_per_weight:.3f} bits per weight", flush=True)
    steps = 30
    stock = block_time(qu, qd, cfg, 1, steps, rng)
    grid = []
    for r, s, b, lut in itertools.product((2, 4, 8), (1, 2, 4), (1, 2, 4, 8), ("tg", "const")):
        if QUICK and (r, s, b, lut) not in ((4, 2, 4, "tg"), (4, 2, 4, "const")):
            continue
        moe.MOE_CFG, moe.MOE_MAX_PAIRS = [r, s, b, lut], 1 << 30
        grid.append((block_time(tu, td, cfg, 1, steps, rng, reps=3), [r, s, b, lut]))
    grid.sort(key=lambda v: v[0])
    final = []
    for _, c in grid[:6]:
        moe.MOE_CFG = c
        final.append((block_time(tu, td, cfg, 1, steps, rng, reps=9), c))
    final.sort(key=lambda v: v[0])
    stock = min(stock, block_time(qu, qd, cfg, 1, steps, rng, reps=9))
    res["grid"][name] = dict(stock_ms=stock, final=final, grid=grid)
    save()
    print(f"{name} 1 token: stock 2-bit {stock:.3f} ms; best {final[0][0]:.3f} ms {final[0][1]}; "
          f"default [4, 2, 4, 'tg'] {dict((json.dumps(c), v) for v, c in grid).get(json.dumps([4, 2, 4, 'tg'])):.3f} ms", flush=True)
    rows = []
    moe.MOE_CFG = final[0][1]
    for toks in (1, 2, 4, 8, 12, 16, 24, 32, 64):
        st = 10 if toks > 8 else 20
        a = block_time(qu, qd, cfg, toks, st, rng, reps=3)
        b = block_time(tu, td, cfg, toks, st, rng, reps=3)
        c = block_time(tu, td, cfg, toks, st, rng, how="q2", reps=3)
        rows.append(dict(tokens=toks, pairs=toks * cfg["top"], stock=a, kernel=b, transcode=c))
        print(f"  {toks:3d} tokens ({toks * cfg['top']:3d} pairs): stock {a:7.3f}  kernel {b:7.3f}  transcode {c:7.3f} ms", flush=True)
    res["tokens"][name] = rows
    save()
    del qu, qd, tu, td
    mx.clear_cache()


if __name__ == "__main__":
    t0 = time.perf_counter()
    check()
    for m in MODELS:
        bench(m)
    print(f"peak memory {mx.get_peak_memory() / 1e9:.2f} GB, {time.perf_counter() - t0:.0f} s")
