"""moe_block.py OUT.json    Chained expert block at 1 to 256 tokens for both model shapes: stock 2-bit, packed kernel at every size,
expansion to 2-bit at every size. Uses the kit's bench_moe.block_time and the SHIPPED setting for both shapes. Random order per size."""
import json, random, sys, tempfile
out = sys.argv[1]; sys.argv = ["bench_moe", tempfile.mkdtemp()]
import common as C
import mlx.core as mx, numpy as np
import bench_moe as B
from mlx_ternary_pack import moe
res = dict(mlx=mx.__version__, setting=moe.MOE_CFG, shipped_limit=moe.MOE_MAX_PAIRS, repeats=5, ms_per_block={}); moe.MOE_MAX_PAIRS = 1 << 30; random.seed(1)
for name, cfg in B.MODELS.items():
    mx.random.seed(0); rows = []; qu, qd = (B.fast_random(cfg["e"], *cfg[s], cfg["g"], cfg["row"]) for s in ("up", "down"))
    tu, td = (moe.TritSwitchLinear.from_quantized_switch(q) for q in (qu, qd)); mx.eval(tu.trits, td.trits, tu.tscales, td.tscales)
    for toks in (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256):
        F = {"stock": (qu, qd, "layer"), "kernel": (tu, td, "layer"), "expand": (tu, td, "q2")}; r = dict(tokens=toks, pairs=toks * cfg["top"])
        for n in random.sample(list(F), 3): r[n] = round(B.block_time(F[n][0], F[n][1], cfg, toks, 20 if toks <= 8 else 10, np.random.default_rng(1), how=F[n][2], reps=5), 4)
        rows.append(r); print(name, r, flush=True)
    res["ms_per_block"][name] = rows; del qu, qd, tu, td; mx.clear_cache()
json.dump(res, open(out, "w"), indent=1); print("RESULT written")
