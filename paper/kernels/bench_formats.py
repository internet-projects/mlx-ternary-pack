"""One token (and 2, 4) through a chain of large ternary products, per weight format.

Usage: python bench_formats.py OUT.json        (needs mlx-ternary-pack 0.2.0 on the path)
Steps: check every kernel, pick knobs per format, then timed rounds in random order.
A file named STOP next to OUT.json ends the run after the current round.
"""
import json
import os
import random
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from formats import Fmt, run
from mlx_ternary_pack.layers import TritLinear

OUT = sys.argv[1]
STOP = os.path.join(os.path.dirname(os.path.abspath(OUT)), "STOP")
G, COPIES, UP, DOWN = 128, 8, (17408, 5120), (5120, 17408)
ZEROS = (0.20, 0.297, 0.375, 0.422, 0.515)  # 0.297 Bonsai 27B, 0.375 break-even, 0.422 BitNet, 0.515 the largest in arXiv:2609.16338
READ_BITS = (1.0, 1.61, 1.75, 2.25, 3.0, 4.0)
ROUNDS, ITERS = int(os.environ.get("ROUNDS", 11)), int(os.environ.get("ITERS", 25))
mx.set_cache_limit(2 << 30)
rng = np.random.default_rng(0)
res = {"mlx": mx.__version__, "device": mx.device_info().get("device_name"), "check": [], "knobs": {}, "timing": [], "bytes": {}}


def save():
    json.dump(res, open(OUT, "w"), indent=1)


def trits(shape, z):
    return np.where(rng.random(shape, dtype=np.float32) < z, 0, rng.integers(0, 2, shape, dtype=np.int8) * 2 - 1).astype(np.int8)


def scales(shape):
    return (rng.random((shape[0], shape[1] // G)) * 0.02 + 0.005).astype(np.float16)


def check():
    bad = 0
    for shape in ((37, 1152), (64, 5120), (130, 2176)):
        for z in (0.0, 0.3, 0.42, 1.0):
            t, s = trits(shape, z), scales(shape)
            t[1] = 0
            w = mx.array(t.astype(np.float32) * np.repeat(s.astype(np.float32), G, axis=1))
            for dt, tol in ((mx.float16, 3e-3), (mx.bfloat16, 2e-2)):
                for m in (1, 2, 4):
                    x = mx.random.normal((m, shape[1])).astype(dt)
                    ref = x.astype(mx.float32) @ w.T
                    # an all-zero matrix leaves only rounding residue: scale the error also by the size of the summed terms
                    terms = float((mx.abs(x.astype(mx.float32)) @ mx.repeat(mx.array(s).astype(mx.float32), G, axis=1).T).max().item())
                    for kind in ("fp5", "bp2", "bitcos"):
                        for kn in ({}, dict(rows=8, simdgroups=1), dict(rows=2, simdgroups=4), dict(lut="const")):
                            if "lut" in kn and kind != "bitcos":
                                continue
                            y = Fmt(kind, t, s, G, **kn)(x).astype(mx.float32)
                            err = float(mx.abs(y - ref).max().item()) / max(float(mx.abs(ref).max().item()), 1e-3 * terms)
                            ok = err < tol
                            bad += not ok
                            res["check"].append(dict(kind=kind, shape=shape, z=z, dtype=str(dt), m=m, knobs=kn, err=err, ok=ok))
    print(f"[check] {len(res['check']) - bad}/{len(res['check'])} pass", flush=True)
    save()
    return bad == 0


class Read:
    def __init__(self, shape, bits):
        self.n, self.k = shape
        self.w = round(bits * self.k / 32)
        self.a = [mx.random.randint(0, 2**31 - 1, (self.n, self.w)).astype(mx.uint32)]

    def __call__(self, x):
        return run("read", x, self.a, self.n, self.k, G, extra=(("RBW", self.w),))


def pair(make):
    """COPIES separate up/down matrices, so that no product finds its weights in a cache."""
    out = [(make(UP), make(DOWN)) for _ in range(COPIES)]
    for u, d in out:
        for l in (u, d):
            mx.eval(l.parameters() if isinstance(l, nn.Module) else l.a)
    return out


def chain(layers, m):
    x0 = mx.random.normal((m, UP[1])).astype(mx.bfloat16) * 0.1
    mx.eval(x0)

    def go():
        x = x0
        for u, d in layers:
            x = d(u(x))
        mx.eval(x)

    return go


def us(fn, iters):
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    mx.synchronize()
    return (time.perf_counter() - t0) / iters / (2 * COPIES) * 1e6


def main():
    if not check():
        sys.exit(3)
    base = {s: (trits(s, 0.375), scales(s)) for s in (UP, DOWN)}
    p5 = {s: TritLinear.from_trits(t, mx.array(sc), layout="p5") for s, (t, sc) in base.items()}
    q2 = {s: l.to_quantized_linear() for s, l in p5.items()}

    def clone(l):
        c = (nn.QuantizedLinear(l.weight.shape[1] * 16, l.weight.shape[0], bias=False, group_size=G, bits=2)
             if isinstance(l, nn.QuantizedLinear) else TritLinear(l.input_dims, l.output_dims, layout="p5"))
        c.update({k: v + mx.zeros_like(v) for k, v in l.parameters().items()})
        return c

    sets = {"mlx2": pair(lambda s: clone(q2[s])), "p5": pair(lambda s: clone(p5[s]))}
    proto = {}

    def fmt_set(kind, z=None, **kn):
        key = (kind, z)
        if key not in proto:
            proto[key] = {}
            for s in (UP, DOWN):
                t = base[s][0] if z is None else trits(s, z)
                proto[key][s] = Fmt(kind, t, base[s][1], G)
        def make(s):
            f = object.__new__(Fmt)
            f.__dict__.update(proto[key][s].__dict__)
            f.a = [v + mx.zeros_like(v) for v in f.a]
            f.knobs = kn
            return f
        return pair(make)

    # knobs, one token
    grid = [dict(rows=r, simdgroups=s) for r in (1, 2, 4, 8) for s in (1, 2, 4)]
    for kind in ("fp5", "bp2", "bitcos"):
        layers = fmt_set(kind)
        cand = grid + ([dict(g, lut="const") for g in grid] if kind == "bitcos" else [])
        rows = []
        for m in (1, 2, 4):
            for kn in cand:
                for u, d in layers:
                    u.knobs = d.knobs = kn
                fn = chain(layers, m)
                us(fn, 4)
                rows.append((m, min(us(fn, 8) for _ in range(3)), kn))
        res["knobs"][kind] = {m: min((r for r in rows if r[0] == m), key=lambda r: r[1])[2] for m in (1, 2, 4)}
        res["knobs"][kind + "_grid"] = rows
        print("[knobs]", kind, res["knobs"][kind], flush=True)
        for u, d in layers:
            u.knobs = d.knobs = res["knobs"][kind][1]
        sets[kind] = layers
        save()
    del sets["bitcos"]  # replaced by the sweep over the share of zeros
    for z in ZEROS:
        sets[f"bitcos z={z}"] = fmt_set("bitcos", z, **res["knobs"]["bitcos"][1])
    for b in READ_BITS:
        sets[f"read {b}"] = pair(lambda s: Read(s, b))
    weights = UP[0] * UP[1]
    for name, layers in sets.items():
        l = layers[0]
        nb = [sum(v.nbytes for v in l_.parameters().values()) if isinstance(l_, nn.Module) else sum(v.nbytes for v in l_.a) for l_ in l]
        res["bytes"][name] = dict(up=nb[0], down=nb[1], bits=8 * sum(nb) / (2 * weights))
    jobs = [(name, m) for name in sets for m in ((1, 2, 4) if not name.startswith("read") else (1,))]
    fns = {}
    for name, m in jobs:
        kind = name.split()[0]
        layers = sets[name]
        if kind in res["knobs"] and m > 1:
            layers = []
            for pr in sets[name]:
                two = []
                for f in pr:
                    c = object.__new__(Fmt)
                    c.__dict__.update(f.__dict__)
                    c.knobs = res["knobs"][kind][m]
                    two.append(c)
                layers.append(tuple(two))
        fns[name, m] = chain(layers, m)
        us(fns[name, m], 4)
    times = {j: [] for j in jobs}
    order = random.Random(1)
    for rd in range(ROUNDS):
        order.shuffle(jobs)
        for j in jobs:
            times[j].append(us(fns[j], ITERS))
        res["timing"] = [dict(name=n, m=m, us=v, median=statistics.median(v)) for (n, m), v in sorted(times.items())]
        save()
        if os.path.exists(STOP):
            print("[stop] after round", rd + 1)
            break
    ref = {m: statistics.median(times["mlx2", m]) for m in (1, 2, 4)}
    for r in res["timing"]:
        b = res["bytes"][r["name"]]["bits"]
        print(f"[time] m={r['m']} {r['name']:16s} {b:.3f} bits {r['median']:.1f} us [{min(r['us']):.1f}, {max(r['us']):.1f}] {r['median'] / ref[r['m']]:.2f}x")
    res["peak_gb"] = mx.get_peak_memory() / 1e9
    save()


if __name__ == "__main__":
    main()
