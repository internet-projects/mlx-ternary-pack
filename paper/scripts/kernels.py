"""kernels.py OUT.json [REPEATS=7]   Chained up/down products (17,408 x 5,120 and back):
each product waits for the previous one. Designs run in a new random order in every round; median, min and max per product."""
import json, random, statistics, sys, time
import mlx.core as mx, numpy as np
import common as C
from mlx_ternary_pack import kernels, kernels7, kernels14, layers, pack, planar

out = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 7; assert R >= 5
G, U, D, COPIES = 128, 17408, 5120, 8; rng = np.random.default_rng(1); random.seed(1)


def make(n, k):
    t = rng.integers(-1, 2, size=(n, k), dtype=np.int8); s = mx.array((rng.random((n, k // G)) * .02 + .005).astype(np.float16))
    q = ((t + 1).astype(np.uint32).reshape(n, -1, 16) << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32); sb = s.astype(mx.bfloat16)
    r = dict(k=k, c5=mx.array(pack.pack_trits(t, G)), cp=mx.array(planar.pack_trits(t, G)), s=s, q=mx.array(q), qs=sb, qb=-sb); mx.eval(list(r.values())[1:]); return r


def current(x, w):
    m = x.shape[0]; c = layers.P5_CFG.get(m)
    if m > layers.P5_MAX_ROWS: return kernels7.p5_qmm_via_q2(x, w["cp"], w["s"], None, w["k"], G)
    if c is None: return kernels7.p5_qmv(x, w["cp"], w["s"], None, w["k"], G, rows=4)
    r, sg, tb, vec, wpl, lut = c; return kernels14.p5x_qmv(x, w["cp"], w["s"], None, w["k"], G, rows=r, simdgroups=sg, tb=tb, vec=bool(vec), wpl=wpl, lut=lut)


F = {"stock2": lambda x, w: mx.quantized_matmul(x, w["q"], w["qs"], w["qb"], True, G, 2),
     "v4": lambda x, w: kernels.qmv_bytes(x, w["c5"], w["s"], None, w["k"], G, rows=8),
     "p5_r8": lambda x, w: kernels7.p5_qmv(x, w["cp"], w["s"], None, w["k"], G, rows=8),
     "p5_r4": lambda x, w: kernels7.p5_qmv(x, w["cp"], w["s"], None, w["k"], G, rows=4),
     "gt27": lambda x, w: kernels7.gt27_qmv(x, w["c5"], w["s"], None, w["k"], G),
     "kit-0.2.0": current}  # what the released kit picks at this token count
W = [(make(U, D), make(D, U)) for _ in range(COPIES)]; res = dict(mlx=mx.__version__, repeats=R, us_per_product={}, not_run={})
for m in (1, 2, 4, 8, 64):
    x0 = mx.random.normal((m, D)).astype(mx.bfloat16) * .1; mx.eval(x0); ref = F["stock2"](x0, W[0][0]).astype(mx.float32); ok = {}

    def chain(f):
        x = x0
        for a, b in W: x = f(f(x, a), b)
        mx.eval(x)
    for n, f in F.items():
        try:
            y = f(x0, W[0][0]).astype(mx.float32); e = (mx.abs(y - ref).max() / mx.abs(ref).max()).item(); assert e < .02, f"wrong result, relative error {e:.3f}"
            chain(f); ok[n] = []
        except Exception as e: res["not_run"][f"{n} at {m}"] = str(e)[:200]
    it = 20 if m < 64 else 8
    for _ in range(R):
        for n in random.sample(list(ok), len(ok)):
            chain(F[n]); mx.synchronize(); t = time.perf_counter()
            for _ in range(it): chain(F[n])
            mx.synchronize(); ok[n].append((time.perf_counter() - t) / it / (2 * COPIES) * 1e6)
    res["us_per_product"][m] = {n: dict(median=round(statistics.median(v), 1), min=round(min(v), 1), max=round(max(v), 1)) for n, v in ok.items()}
    print(m, res["us_per_product"][m], flush=True)
json.dump(res, open(out, "w"), indent=1); print("not run:", res["not_run"]); print("RESULT written")
