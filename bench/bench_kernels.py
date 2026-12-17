"""tr-14: try-all-ideas round for the planar kernel.

1. correctness of kernels14.p5x_qmv (all knobs) and of fused sibling layers
2. chained up->down timing, grid over rows/simdgroups/tb/vec/wpl/lut for 1..8
   tokens, then a re-timed final of the top 3 per token count
3. MLP-block timing: separate gate, up, down vs fused gate+up (p5 and stock 2-bit)
4. writes the best setting per token count (TRIT_P5CFG / TRIT_P5_MAXROWS) and
   standalone .metal files of the winners for metal-xray

Usage: python bench_kernels14.py OUT_DIR   (exit 3 on a wrong result)
"""

from __future__ import annotations

import itertools
import json
import os
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlx_ternary_pack import kernels7, kernels14  # noqa: E402
from mlx_ternary_pack.fuse import fuse_siblings  # noqa: E402
from mlx_ternary_pack.layers import TritLinear  # noqa: E402

mx.set_cache_limit(2 << 30)
mx.set_memory_limit(12 << 30)
OUT = sys.argv[1] if len(sys.argv) > 1 else "tr14-out"
os.makedirs(OUT, exist_ok=True)
res = {"mlx": mx.__version__, "correct": [], "grid": [], "final": [], "mlp": [], "errors": []}


def save():
    json.dump(res, open(os.path.join(OUT, "bench14.json"), "w"), indent=1)


def check():
    rng = np.random.default_rng(0)
    knob_sets = [dict(rows=4, simdgroups=2, tb=tb, vec=v, wpl=w, lut=l)
                 for tb in (1, 2, 4) for v in (0, 1) for w in (1, 2) for l in ("tg", "const")]
    knob_sets += [dict(rows=r, simdgroups=s, tb=4, vec=1, wpl=2, lut="tg") for r in (1, 2, 8) for s in (1, 4)]
    for n, k, g in [(64, 512, 128), (40, 384, 64), (24, 768, 256), (37, 1024, 32), (136, 2176, 128), (100, 5120, 128)]:
        for affine in (False, True):
            t = rng.integers(-1, 2, size=(n, k), dtype=np.int8)
            s = (rng.random((n, k // g)) * 0.02 + 0.005).astype(np.float16)
            z = (-rng.random((n, k // g)) * 0.02).astype(np.float16) if affine else None
            lay = TritLinear.from_trits(t, mx.array(s), group_size=g, biases=z, layout="p5")
            wref = lay.dequantize(mx.float32)
            for dt in (mx.float16, mx.bfloat16):
                tol = 2e-2 if dt == mx.bfloat16 else 3e-3
                for m in (1, 2, 3, 4, 5, 6, 8):
                    x = mx.array(rng.standard_normal((m, k)).astype(np.float32)).astype(dt)
                    yref = x.astype(mx.float32) @ wref.T
                    scale = float(mx.abs(yref).max().item()) + 1e-6
                    for kn in knob_sets:
                        try:
                            y = kernels14.p5x_qmv(x, lay.trits, lay.tscales, lay.get("tbiases"), k, g, **kn)
                            err = float(mx.abs(y.astype(mx.float32) - yref).max().item()) / scale
                        except Exception as e:  # compile errors etc.
                            res["errors"].append(dict(kn=kn, g=g, err=str(e)[:400]))
                            err = 9.0
                        res["correct"].append(dict(n=n, k=k, g=g, affine=affine, dtype=str(dt), m=m, kn=kn,
                                                   rel_err=err, ok=err < tol))
    # fused siblings (TritLinear, stock 2-bit, Hadamard) == unfused
    for kind in ("trit", "q2", "had"):
        par = nn.Module()
        mods = {}
        for nm, n in (("q_proj", 96), ("k_proj", 32), ("v_proj", 32), ("gate_proj", 160), ("up_proj", 160)):
            t = rng.integers(-1, 2, size=(n, 512), dtype=np.int8)
            s = mx.array((rng.random((n, 4)) * 0.02 + 0.005).astype(np.float16))
            l = TritLinear.from_trits(t, s, layout="p5")
            if kind == "q2":
                l = l.to_quantized_linear()
            elif kind == "had":
                from mlx_ternary_pack.hadamard import HadamardTritLinear

                l = HadamardTritLinear(128, mx.ones((512,)), l)
            mods[nm] = l
            setattr(par, nm, l)
        root = nn.Module()
        root.blk = par
        for m in (1, 3, 8, 40):
            x = mx.random.normal((1, m, 512)).astype(mx.bfloat16)
            ref = {nm: mods[nm](x) for nm in mods}
            mx.eval(ref)
            if m == 1:
                nf = fuse_siblings(root)
                assert nf == 2, nf
            out = {nm: getattr(par, nm)(x) for nm in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")}
            for nm in out:
                err = float(mx.abs(out[nm].astype(mx.float32) - ref[nm].astype(mx.float32)).max().item())
                ok = out[nm].shape == ref[nm].shape and err <= 2e-2
                res["correct"].append(dict(fused=kind, layer=nm, m=m, rel_err=err, ok=ok))
    bad = [r for r in res["correct"] if not r["ok"]]
    print(f"[ok] correctness {len(res['correct']) - len(bad)}/{len(res['correct'])} pass")
    for r in bad[:12]:
        print(f"[bad] {r}")
    for e in res["errors"][:3]:
        print(f"[error] {e}")
    return not bad


def timeit(fn, iters):
    for _ in range(3):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


COPIES = 8


def build():
    rng = np.random.default_rng(1)
    L = {}
    for name, n, k in [("gate", 17408, 5120), ("up", 17408, 5120), ("down", 5120, 17408)]:
        p5s, q2s = [], []
        for _ in range(COPIES):
            t = rng.integers(-1, 2, size=(n, k), dtype=np.int8)
            s = mx.array((rng.random((n, k // 128)) * 0.02 + 0.005).astype(np.float16))
            p5s.append(TritLinear.from_trits(t, s, layout="p5"))
            q2s.append(p5s[-1].to_quantized_linear())
        mx.eval([l.parameters() for l in p5s + q2s])
        L[name] = (p5s, q2s)
    return L


def chain_fn(L, m, kind, kn=None):
    up_p, up_q = L["up"]
    dn_p, dn_q = L["down"]
    x0 = mx.random.normal((m, 5120)).astype(mx.bfloat16) * 0.1

    def mm(lay, x):
        if kind == "q2":
            return lay(x)
        if kind == "p5_default":
            return lay(x)  # layer routing (kernels7 rows=4 up to 4 tokens, else transcode)
        if kind == "p5_viaq2":
            return kernels7.p5_qmm_via_q2(x, lay.trits, lay.tscales, None, lay.input_dims, 128)
        return kernels14.p5x_qmv(x, lay.trits, lay.tscales, None, lay.input_dims, 128, **kn)

    def run():
        x = x0
        for i in range(COPIES):
            if kind == "q2":
                x = dn_q[i](up_q[i](x))
            else:
                x = mm(dn_p[i], mm(up_p[i], x))
        return x

    return run


def grid(L):
    final_cfg = {}
    for m in range(1, 9):
        tbs = [m] if m <= 4 else sorted({2, 4, m if m <= 8 else 4})
        rows_l = (2, 4, 8) if m <= 4 else (1, 2, 4)
        cands = [("q2", None), ("p5_default", None)] + ([("p5_viaq2", None)] if m >= 3 else [])
        for r, s, tb, v, w, l in itertools.product(rows_l, (1, 2, 4), tbs, (0, 1), (1, 2), ("tg", "const")):
            cands.append(("p5x", dict(rows=r, simdgroups=s, tb=tb, vec=v, wpl=w, lut=l)))
        times = []
        for kind, kn in cands:
            try:
                t = timeit(chain_fn(L, m, kind, kn), 15) / (2 * COPIES) * 1e6
            except Exception as e:
                res["errors"].append(dict(m=m, kind=kind, kn=kn, err=str(e)[:300]))
                continue
            times.append((t, kind, kn))
            res["grid"].append(dict(m=m, kind=kind, kn=kn, us=t))
        save()
        times.sort(key=lambda z: z[0])
        q2 = next(t for t, k_, _ in times if k_ == "q2")
        top = [z for z in times if z[1] == "p5x"][:3]
        base = [z for z in times if z[1] in ("q2", "p5_default", "p5_viaq2")]
        # final: interleaved re-timing, 3 rounds x 40 iters, median
        fin = {}
        for _ in range(3):
            for t, kind, kn in base + top:
                key = kind + ("" if kn is None else json.dumps(kn, sort_keys=True))
                fin.setdefault(key, (kind, kn, []))[2].append(timeit(chain_fn(L, m, kind, kn), 40) / (2 * COPIES) * 1e6)
        rows = []
        for key, (kind, kn, ts) in fin.items():
            med = statistics.median(ts)
            rows.append(dict(m=m, kind=kind, kn=kn, us=med))
        q2m = next(r["us"] for r in rows if r["kind"] == "q2")
        for r in sorted(rows, key=lambda r: r["us"]):
            r["vs_q2"] = r["us"] / q2m
            res["final"].append(r)
            print(f"[final] M={m} {r['kind']} {r['kn'] or ''} {r['us']:.1f} us ({r['vs_q2']:.2f}x q2)")
        best_x = min((r for r in rows if r["kind"] == "p5x"), key=lambda r: r["us"])
        cur = next(r for r in rows if r["kind"] == "p5_default")
        final_cfg[m] = dict(best=best_x, default_us=cur["us"], q2_us=q2m,
                            viaq2_us=next((r["us"] for r in rows if r["kind"] == "p5_viaq2"), None))
        save()
        del q2
    # routing recommendation
    cfg, maxrows = {}, 4
    for m, d in final_cfg.items():
        b = d["best"]
        kn = b["kn"]
        if m <= 4:
            if b["us"] < 0.97 * d["default_us"]:
                cfg[m] = [kn["rows"], kn["simdgroups"], kn["tb"], kn["vec"], kn["wpl"], kn["lut"]]
        elif d["viaq2_us"] and b["us"] < 0.97 * d["viaq2_us"] and maxrows == m - 1:
            cfg[m] = [kn["rows"], kn["simdgroups"], kn["tb"], kn["vec"], kn["wpl"], kn["lut"]]
            maxrows = m
    res["route"] = dict(TRIT_P5CFG=json.dumps(cfg), TRIT_P5_MAXROWS=maxrows, per_m=final_cfg)
    with open(os.path.join(OUT, "route.env"), "w") as f:
        f.write(f"export TRIT_P5CFG='{json.dumps(cfg)}'\nexport TRIT_P5_MAXROWS={maxrows}\n")
    print(f"[route] TRIT_P5CFG={json.dumps(cfg)} TRIT_P5_MAXROWS={maxrows}")
    # standalone .metal for metal-xray (M=1 and M=8 winners, half activations, gate/up shape)
    for m in (1, 8):
        kn = final_cfg[m]["best"]["kn"]
        src = kernels14.standalone_metal(
            vec=bool(kn["vec"]), wpl=kn["wpl"], lut=kn["lut"], affine=False, T="half", G=128, BB=24, BT=2,
            K=5120, N=17408, NG=40, RBW=260, R=kn["rows"], SGS=kn["simdgroups"], MT=m, TB=kn["tb"])
        open(os.path.join(OUT, f"p5x_m{m}.metal"), "w").write(src)
    save()
    return cfg, maxrows


def mlp(L, cfg, maxrows):
    """Per MLP block: gate, up, silu*mul, down. Separate vs fused gate+up."""
    gp, gq = L["gate"]
    up, uq = L["up"]
    dp, dq = L["down"]
    fp = [TritLinear(5120, 2 * 17408, layout="p5") for _ in range(COPIES)]
    fq = []
    for i in range(COPIES):
        fp[i].trits = mx.concatenate([gp[i].trits, up[i].trits])
        fp[i].tscales = mx.concatenate([gp[i].tscales, up[i].tscales])
        q = nn.QuantizedLinear(5120, 2 * 17408, bias=False, group_size=128, bits=2)
        q.weight = mx.concatenate([gq[i].weight, uq[i].weight])
        q.scales = mx.concatenate([gq[i].scales, uq[i].scales])
        q.biases = mx.concatenate([gq[i].biases, uq[i].biases])
        fq.append(q)
    mx.eval([l.parameters() for l in fp + fq])
    import mlx_ternary_pack.layers as ly

    for m in (1, 2, 4, 8):
        x0 = mx.random.normal((m, 5120)).astype(mx.bfloat16) * 0.1

        def sep(G, U, D):
            def run():
                x = x0
                for i in range(COPIES):
                    x = D[i](nn.silu(G[i](x)) * U[i](x))
                return x
            return run

        def fus(F, D):
            def run():
                x = x0
                for i in range(COPIES):
                    gu = F[i](x)
                    x = D[i](nn.silu(gu[:, :17408]) * gu[:, 17408:])
                return x
            return run

        row = dict(m=m)
        for tuned in (False, True):
            ly.P5_CFG.clear()
            ly.P5_MAX_ROWS = 4
            if tuned:
                ly.P5_CFG.update(cfg)
                ly.P5_MAX_ROWS = maxrows
            tag = "tuned" if tuned else "def"
            row[f"p5_sep_{tag}"] = timeit(sep(gp, up, dp), 30) / COPIES * 1e6
            row[f"p5_fused_{tag}"] = timeit(fus(fp, dp), 30) / COPIES * 1e6
        row["q2_sep"] = timeit(sep(gq, uq, dq), 30) / COPIES * 1e6
        row["q2_fused"] = timeit(fus(fq, dq), 30) / COPIES * 1e6
        res["mlp"].append(row)
        q = row["q2_sep"]
        print(f"[mlp] M={m} us/block: " + " ".join(f"{k_}={v:.0f} ({v / q:.2f}x)" for k_, v in row.items() if k_ != "m"))
        save()
    ly.P5_CFG.clear()
    ly.P5_MAX_ROWS = 4


if __name__ == "__main__":
    t0 = time.time()
    good = check()
    save()
    if not good:
        print("[stop] correctness failed")
        sys.exit(3)
    L = build()
    cfg, maxrows = grid(L)
    mlp(L, cfg, maxrows)
    res["seconds"] = time.time() - t0
    res["peak_gb"] = mx.get_peak_memory() / 1e9
    save()
    print(f"[done] {res['seconds']:.0f} s, peak {res['peak_gb']:.2f} GB -> {OUT}")
