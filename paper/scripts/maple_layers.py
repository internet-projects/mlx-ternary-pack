"""maple_layers.py DIR OUT.json   Where do steps of 1 and of 64 tokens start to differ? Median relative difference of every layer's attention and expert output,
BF16 and FP32, on 256 public tokens in windows of 64. Also the same step size twice (is the model repeatable?)."""
import json, os, sys
import mlx.core as mx, numpy as np
import common as C
from mlx_lm.models.cache import make_prompt_cache

path, out = sys.argv[1:3]; W = 64; model, tok = C.source(path); n = len(model.layers); rec = {}
ids = tok.encode(open(os.environ["TEXT"] + "/wiki.txt").read(), add_special_tokens=False)[:256]; wins = [ids[i:i + W] for i in range(0, 256, W)]
kinds = {"attn": type(model.layers[0].self_attn), "mlp": type(model.layers[0].mlp), "gate": type(model.layers[0].mlp.gate)}; orig = {k: c.__call__ for k, c in kinds.items()}


def hook(k):
    def call(self, *a, **kw):
        r = orig[k](self, *a, **kw); v = mx.sort(r[0].astype(mx.int32), axis=-1) if k == "gate" else r
        rec[k].append(v.reshape(-1, v.shape[-1]) if k == "gate" else v.astype(mx.float32).reshape(-1, v.shape[-1])); return r
    return call


def go(step):
    o = {k: [] for k in kinds}
    for k, c in kinds.items(): c.__call__ = hook(k)
    for w in wins:
        cache = make_prompt_cache(model)
        for i in range(0, W, step):
            for k in kinds: rec[k] = []
            mx.eval(model(mx.array([w[i:i + step]]), cache=cache), rec)
            for k in kinds: o[k].append(np.stack([np.array(v) for v in rec[k]], 1) if len(rec[k]) == n else None)
    for k, c in kinds.items(): c.__call__ = orig[k]
    return {k: None if any(v is None for v in vs) else np.concatenate(vs) for k, vs in o.items()}


def cmp(name, a, b):
    r = {}
    for k in kinds:
        if a[k] is None or b[k] is None: r[k] = "not seen"; continue
        if k == "gate": v = 100 * (a[k] != b[k]).any(-1).mean(0)
        else: v = np.median(np.linalg.norm(a[k] - b[k], axis=-1) / (np.linalg.norm(b[k], axis=-1) + 1e-9), axis=0)
        r[k] = [float(f"{x:.3g}") for x in v]
    print("[model]", name, json.dumps(r), flush=True); return r


res = {}; one, full = go(1), go(W); res["bf16 1/64"] = cmp("bf16 1/64", one, full); res["bf16 64 twice"] = cmp("bf16 64 twice", go(W), full); res["bf16 1 twice"] = cmp("bf16 1 twice", go(1), one)
model.set_dtype(mx.float32); mx.eval(model.parameters()); a, b = go(1), go(W); res["fp32 1/64"] = cmp("fp32 1/64", a, b); json.dump(res, open(out, "w"), indent=1)
