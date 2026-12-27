"""Checks and timings of the 0.3 kernels and modes on a Mac.

  python bench_v3.py check                      every kernel and setting against a plain product
  python bench_v3.py knobs OUT.json             settings timed on synthetic layers; writes the best ones
  python bench_v3.py model DIR OUT.json [KNOBS.json]   one packed model in every mode, a process per mode

Speed runs need a quiet Mac. The model step uses the settings built
into the package, or those in KNOBS.json.
"""
from __future__ import annotations

import itertools
import json
import os
import resource
import statistics
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

from mlx_ternary_pack import kernels7, kernels14, kernels_v3, planar

# The machine is shared: bounded buffers, also so that footprints compare.
mx.set_cache_limit(2 << 30)
mx.set_memory_limit(40 << 30)
PAUSE = float(os.environ.get("BENCH_PAUSE", "15"))  # seconds before each generation

Q2 = [(r, s, c) for r in (2, 4, 8) for s in (1, 2, 4) for c in (8, 16, 32) if r * s <= 16]
FP5 = [(r, s) for r in (2, 4, 8) for s in (1, 2, 4) if r * s <= 16]
DENSE = (128, 5120, 17408)  # group, inputs, outputs of an up projection of a 27B model
# name, experts, model width, expert width, group, experts per token, one scale per row
EXPERTS = (("nemotron", 128, 2688, 1280, 64, 6, False), ("maple", 64, 2048, 1024, 128, 8, True))
PARA = ("The harbour town woke slowly. Fishing boats came in with the tide, gulls "
        "followed them, and the market stalls opened one by one along the quay. ")


def words(t):
    d = (t + 1).astype(np.uint32).reshape(*t.shape[:-1], -1, 16)
    return mx.array((d << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32))


def codes(t, g):
    return mx.array(planar.pack_trits(t.reshape(-1, t.shape[-1]), g).reshape(*t.shape[:-1], -1))


def make(shape, g, st, row_scale=False, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(-1, 2, size=shape).astype(np.int8)
    k = shape[-1]
    s = rng.uniform(0.8, 1.2, size=(*shape[:-1], 1 if row_scale else k // g)) / np.sqrt(k * 2 / 3)
    return t, mx.array(s.astype(np.float32)).astype(st)


# ------------------------------------------------------------------- check


def check():
    n_ok = n_bad = 0

    def cmp(tag, y, ref, dt):
        nonlocal n_ok, n_bad
        tol = {mx.float32: 1e-4, mx.float16: 4e-3, mx.bfloat16: 2e-2}[dt]
        err = float(np.abs(np.array(y.astype(mx.float32)) - ref).max() / max(1e-6, np.abs(ref).max()))
        n_ok, n_bad = n_ok + (err < tol), n_bad + (err >= tol)
        if err >= tol:
            print("BAD", tag, err, flush=True)

    types = [(mx.float32, mx.float16), (mx.bfloat16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.float16, mx.float32)]
    for (n, k, g), (xt, st) in itertools.product([(17, 1024, 128), (257, 5120, 128), (130, 640, 64), (9, 256, 32)], types):
        t, s = make((n, k), g, st)
        w, c = words(t), codes(t, g)
        dense = t * np.repeat(np.array(s.astype(mx.float32)), g, axis=1)
        for m in (1, 2, 3, 4):
            x = mx.random.normal((m, k), key=mx.random.key(m)).astype(xt)
            ref = np.array(x.astype(mx.float32)) @ dense.T
            for r, sg, ch in Q2 if xt == mx.float32 else Q2[m::5]:
                cmp(("q2", n, k, g, str(xt), str(st), m, r, sg, ch), kernels_v3.q2_qmv(x, w, s, k, g, r, sg, ch), ref, xt)
            if m <= 2:
                for r, sg in FP5:
                    cmp(("fp5", n, k, g, str(xt), str(st), m, r, sg), kernels_v3.fp5_qmv(x, c, s, k, g, r, sg), ref, xt)
    for (e, n, k, g), row, (xt, st) in itertools.product([(6, 65, 512, 64), (5, 40, 1024, 128)], (False, True), types):
        t, s = make((e, n, k), g, st, row)
        w, c = words(t), codes(t, g)
        sf = np.array(s.astype(mx.float32))
        dense = t * np.repeat(sf, k // sf.shape[-1], axis=-1)
        x = mx.random.normal((3, k), key=mx.random.key(1)).astype(xt)
        xf = np.array(x.astype(mx.float32))
        for np_ in (1, 3, 4, 11):
            ex = np.random.default_rng(np_).integers(0, e, size=np_ * 3).astype(np.uint32)
            m = 3 if np_ == 4 else 1  # 3 rows with 4 experts each, or one row with all
            ref = np.stack([dense[b] @ xf[i // (len(ex) // m)] for i, b in enumerate(ex)])
            for r, sg, ch in Q2 if xt == mx.float32 else Q2[np_ % 5 :: 5]:
                cmp(("q2g", e, n, k, g, row, str(xt), str(st), np_, r, sg, ch),
                    kernels_v3.q2_gather_qmv(x[:m], w, s, mx.array(ex), k, g, r, sg, ch), ref, xt)
            for r, sg in FP5:
                cmp(("fp5g", e, n, k, g, row, str(xt), str(st), np_, r, sg),
                    kernels_v3.fp5_gather_qmv(x[:m], c, s, mx.array(ex), k, g, r, sg), ref, xt)
    print(f"[check] {n_ok} right, {n_bad} wrong")
    return n_bad


# ------------------------------------------------------------------- knobs


def timed(chain, x, reps):
    """us per link; chain is a list of functions that keep the shape of x, so nothing overlaps."""
    n = max(1, 48 // len(chain))
    out = []
    for i in range(reps + 1):
        y = x
        t0 = time.perf_counter()
        for _ in range(n):
            for f in chain:
                y = f(y)
        mx.eval(y)
        if i:
            out.append((time.perf_counter() - t0) / (n * len(chain)) * 1e6)
    return statistics.median(out)


def rounds(cands, x, reps=2, passes=4):
    """Every candidate in turn, several passes, so that a slow moment hits them all."""
    got = {k: [] for k in cands}
    for p in range(passes):
        for k in (list(cands) if p % 2 == 0 else list(cands)[::-1]):
            v = timed(cands[k], x, reps)
            if p:  # the first pass warms up and compiles
                got[k].append(v)
    return {k: statistics.median(v) for k, v in got.items()}


def copies(arrays, n):
    """n copies in memory: one alone would be served partly from the cache."""
    out = [[mx.array(np.array(a.view(mx.uint8)) if a.dtype == mx.bfloat16 else np.array(a)) for a in arrays] for _ in range(n)]
    out = [[b.view(a.dtype) if b.dtype != a.dtype else b for a, b in zip(arrays, c)] for c in out]
    mx.eval(out)
    return out


def best(r, prefix):
    return min((k for k in r if k.startswith(prefix)), key=r.get)


def knobs(out):
    res = dict(mlx=mx.__version__, dense={}, moe={}, best={})
    save = lambda: json.dump(res, open(out, "w"), indent=1)  # noqa: E731
    cfg = lambda name: [int(v) for v in name.split()[1:]]  # noqa: E731
    g, a, b = DENSE
    (tu, su), (td, sd) = make((b, a), g, mx.bfloat16, seed=1), make((a, b), g, mx.bfloat16, seed=2)
    q2w, p5w = copies([words(tu), su, words(td), sd], 6), copies([codes(tu, g), su, codes(td, g), sd], 6)
    qm = lambda x, w, s, k: mx.quantized_matmul(x, w, s, -s, transpose=True, group_size=g, bits=2)  # noqa: E731
    pair = lambda sets, f: [lambda x, c=c: f(f(x, c[0], c[1], a), c[2], c[3], b) for c in sets]  # noqa: E731
    for m in (1, 2, 3, 4):
        x = mx.random.normal((m, a), key=mx.random.key(0)).astype(mx.bfloat16)
        cands = {"mlx": pair(q2w, qm)}
        for r, s, c in Q2:
            if c * m <= 64:
                cands[f"q2 {r} {s} {c}"] = pair(q2w, lambda x, w, sc, k, r=r, s=s, c=c: kernels_v3.q2_qmv(x, w, sc, k, g, r, s, c))
        if m == 1:
            for r, s in FP5:
                cands[f"fp5 {r} {s}"] = pair(p5w, lambda x, w, sc, k, r=r, s=s: kernels_v3.fp5_qmv(x, w, sc, k, g, r, s))
        if m <= 2:
            cands["table"] = pair(p5w, lambda x, w, sc, k: kernels7.p5_qmv(x, w, sc, None, k, g, rows=4))
        else:
            kn = dict(rows=2, simdgroups={3: 4, 4: 2}[m], tb=m)
            cands["table"] = pair(p5w, lambda x, w, sc, k: kernels14.p5x_qmv(x, w, sc, None, k, g, **kn))
        r = {k: v / 2 for k, v in rounds(cands, x).items()}
        res["dense"][m] = r
        res["best"][f"q2_{m}"] = cfg(best(r, "q2"))
        if m == 1:
            res["best"]["fp5_1"] = cfg(best(r, "fp5"))
        print(f"[dense] {m} tokens: " + ", ".join(f"{k} {r[k]:.1f}" for k in ("mlx", "table", best(r, "q2"))
                                                  + ((best(r, "fp5"),) if m == 1 else ())), flush=True)
        save()
    del q2w, p5w
    # expert blocks: up and down of one SwitchGLU; every link of the chain has its own experts
    for name, e, d, h, g, top, row in EXPERTS:
        (tu, su), (td, sd) = make((e, h, d), g, mx.bfloat16, row, 3), make((e, d, h), g, mx.bfloat16, row, 4)
        wu, wd, cu, cd = words(tu), words(td), codes(tu, g), codes(td, g)
        fu, fd = (mx.contiguous(mx.broadcast_to(v, (*v.shape[:2], q // g))) for v, q in ((su, d), (sd, h)))
        mx.eval(wu, wd, cu, cd, su, sd, fu, fd)
        for toks in (1, 2, 4, 8, 16, 32, 64):
            x = mx.random.normal((toks, d), key=mx.random.key(0)).astype(mx.bfloat16)
            routes, sort = [], toks * top >= 64  # as mlx-lm does
            for link in range(24):
                idx = np.stack([np.random.default_rng(100 * link + i).permutation(e)[:top] for i in range(toks)]).astype(np.uint32)
                order = np.argsort(idx.reshape(-1), kind="stable")
                flat = idx.reshape(-1)[order] if sort else idx.reshape(-1)
                routes.append([mx.array(v) for v in (flat, order // top, np.argsort(order))])
            mx.eval(routes)

            def block(prod):
                def link(x, rt):
                    y = prod(prod(x[rt[1]] if sort else x, "u", rt[0]), "d", rt[0])  # [pairs, d]
                    return (y[rt[2]] if sort else y).reshape(toks, top, d).sum(1) * (1 / np.sqrt(top))
                return [lambda x, rt=rt: link(x, rt) for rt in routes]

            def mlxp(x, w, ex):
                W, S = (wu, fu) if w == "u" else (wd, fd)
                if x.shape[0] == ex.size:
                    y = mx.gather_qmm(x[:, None], W, S, -S, rhs_indices=ex, transpose=True, group_size=g, bits=2, sorted_indices=sort)
                    return y[:, 0]
                y = mx.gather_qmm(x[:, None, None], W, S, -S, rhs_indices=ex.reshape(toks, top), transpose=True, group_size=g, bits=2)
                return y.reshape(ex.size, -1)

            def own(f, u, dn, c):
                return lambda x, w, ex: f(x, u if w == "u" else dn, su if w == "u" else sd, ex, d if w == "u" else h, g, *c)

            cands = {"mlx": block(mlxp)}
            cands.update({f"q2 {r} {s} {c}": block(own(kernels_v3.q2_gather_qmv, wu, wd, (r, s, c))) for r, s, c in Q2 if c >= 16})
            cands.update({f"fp5 {r} {s}": block(own(kernels_v3.fp5_gather_qmv, cu, cd, (r, s))) for r, s in FP5})
            r = rounds(cands, x)
            res["moe"].setdefault(name, {})[toks] = r
            print(f"[moe] {name} {toks} tokens, {toks * top} pairs: " + ", ".join(f"{k} {r[k]:.1f}" for k in ("mlx", best(r, "q2"), best(r, "fp5"))), flush=True)
            save()
    # one setting for both expert shapes: least total time over 1 to 8 tokens, relative to the best
    for p in ("q2", "fp5"):
        names = [k for k in res["moe"]["maple"][1] if k.startswith(p)]
        cost = {k: sum(res["moe"][m][t][k] / min(res["moe"][m][t][j] for j in names) for m in res["moe"] for t in (1, 2, 4, 8)) for k in names}
        res["best"][f"{p}_moe"] = cfg(min(cost, key=cost.get))
    save()
    print("[best]", res["best"])


# ------------------------------------------------------------------- model


def one(path, mode, gen):
    from mlx_lm import stream_generate

    from mlx_ternary_pack import load

    t0 = time.perf_counter()
    model, tok = load(path, mode=mode, trust_remote_code=True)
    r = dict(load_s=time.perf_counter() - t0, load_peak=mx.get_peak_memory() / 1e9, active=mx.get_active_memory() / 1e9)
    mx.reset_peak_memory()
    text = PARA * 80 + "\nWrite a short story that continues this scene."
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
    step = 512 if mode == "small" else 2048
    tok.eos_token_ids = []  # always the full length, or a short answer gives a noisy speed
    runs = []
    for i in range(4):
        toks = []
        time.sleep(PAUSE)
        for x in stream_generate(model, tok, ids, max_tokens=gen, prefill_step_size=step):
            toks.append(x.token)
        if i:
            runs.append((x.generation_tps, x.prompt_tps))
    r.update(prompt_tokens=len(ids), decode=[a for a, _ in runs], prompt=[b for _, b in runs], tokens=toks,
             run_peak=mx.get_peak_memory() / 1e9)
    # the same 256 tokens fed one at a time in every mode: which token comes first
    from mlx_lm.models.cache import make_prompt_cache

    cache, top = make_prompt_cache(model), []
    for t in tok.encode(PARA * 10)[:256]:
        y = model(mx.array([[t]]), cache=cache)[0, -1]
        top.append(mx.argmax(y))
        mx.eval(top[-1])
    r["top"] = [t.item() for t in top]
    r["max_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print("RESULT " + json.dumps(r))


def model(path, out, kn=None):
    b = json.load(open(kn))["best"] if kn else None  # None: the settings built into the package
    env = dict(os.environ)
    if b:
        env.update(TRIT_Q2_CFG=json.dumps({m: b[f"q2_{m}"] for m in (1, 2, 3, 4)}), TRIT_Q2_MOE_CFG=json.dumps(b["q2_moe"]),
                   TRIT_FP5_MOE_CFG=json.dumps(b["fp5_moe"]), TRIT_FP5_CFG=json.dumps(b["fp5_1"]))
    res = dict(model=os.path.basename(path.rstrip("/")), best=b, modes={})
    variants = {"stock": {}, "small, table": dict(TRIT_P5_ONE="table"), "small, fp5": dict(TRIT_P5_ONE="fp5"), "fast": {}}
    for name, extra in variants.items():
        p = subprocess.run(["/usr/bin/time", "-l", sys.executable, __file__, "one", path, name.split(",")[0]],
                           env=dict(env, **extra), capture_output=True, text=True)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if line is None:
            print(f"[model] {name} FAILED\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}", flush=True)
            continue
        r = json.loads(line[7:])
        r["footprint"] = next((int(ln.split()[0]) / 1e9 for ln in p.stderr.splitlines() if "peak memory footprint" in ln), None)
        res["modes"][name] = r
        ref = res["modes"].get("stock", r)
        same = next((i for i, (x, y) in enumerate(zip(ref["tokens"], r["tokens"])) if x != y), len(r["tokens"]))
        agree = sum(x == y for x, y in zip(ref["top"], r["top"]))
        print(f"[model] {res['model']} {name}: {len(r['tokens'])} tokens, decode {statistics.median(r['decode']):.1f} [{min(r['decode']):.1f}, {max(r['decode']):.1f}], "
              f"prompt {statistics.median(r['prompt']):.0f} ({r['prompt_tokens']} tokens), load peak {r['load_peak']:.2f}, run peak {r['run_peak']:.2f}, "
              f"footprint {r['footprint'] or 0:.2f} GB, first {same} tokens as stock, same top token {agree}/{len(r['top'])}", flush=True)
        json.dump(res, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["check"]:
        sys.exit(1 if check() else 0)
    elif a[:1] == ["knobs"]:
        knobs(a[1])
    elif a[:1] == ["one"]:
        one(a[1], a[2], 128)
    elif a[:1] == ["model"]:
        model(*a[1:4])
    else:
        sys.exit(__doc__)
