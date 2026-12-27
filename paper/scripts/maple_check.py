"""maple_check.py DIR OUT.json   Why does Maple change 10% of its top tokens when only the step size changes? 2,048 public tokens in windows of 512.
If rounding is the cause, the same comparison with every float in FP32 agrees almost fully. If the cache or a single-token path is wrong, FP32 does not help."""
import json, os, sys
import mlx.core as mx, numpy as np
import common as C
from mlx_lm.models.cache import make_prompt_cache

path, out = sys.argv[1:3]; W = 512; T = os.environ["TEXT"] + "/"; model, tok = C.source(path); ids = []
for f in ("wiki", "code"): ids += tok.encode(open(T + f + ".txt").read(), add_special_tokens=False)[:1024]
wins = [ids[i:i + W] for i in range(0, len(ids), W)]


def steps(step):
    o = []
    for w in wins:
        c = make_prompt_cache(model)
        for i in range(0, W, step): l = model(mx.array([w[i:i + step]]), cache=c)[0].astype(mx.float32); mx.eval(l); o.append(np.array(l))
    return np.concatenate(o)


def cmp(name, a, b):
    d = np.abs(a - b).max(-1); s = a.argmax(-1) == b.argmax(-1); pos = [round(100 * float(s.reshape(-1, W)[:, i:i + 128].mean()), 1) for i in range(0, W, 128)]
    r = dict(same_top1_pct=round(100 * float(s.mean()), 2), max_diff=round(float(d.max()), 3), median_diff=round(float(np.median(d)), 4), by_position_128=pos); print("[model]", name, r, flush=True); return r


gates = [m for _, m in model.named_modules() if type(m).__name__ == "MapleGate"]; G = type(gates[0]); gate = G.__call__; picked = []


def spy(self, x):  # keeps the chosen experts of every layer, in order
    r = gate(self, x); picked.append(mx.sort(r[0].reshape(-1, r[0].shape[-1]).astype(mx.int32), axis=-1)); return r


def chosen(step):  # [tokens, layers, 8]
    picked.clear(); G.__call__ = spy; o = steps(step); G.__call__ = gate; mx.eval(picked); n = len(gates)
    calls = [np.stack([np.array(v) for v in picked[i:i + n]], 1) for i in range(0, len(picked), n)]; picked.clear(); return o, np.concatenate(calls)


def experts(name, a, b):
    d = (a != b).any(-1); r = dict(tokens_with_any_change_pct=round(100 * float(d.any(-1).mean()), 1), token_layer_pairs_changed_pct=round(100 * float(d.mean()), 2)); print("[model]", name, r, flush=True); return r


res = {}; one, two, full = None, steps(2), None; (one, e1), (full, eW) = chosen(1), chosen(W)
res["bf16 experts 1/512"] = experts("bf16 experts 1/512", e1, eW)
res["bf16 1 against 512"], res["bf16 2 against 512"], res["bf16 1 against 2"] = cmp("bf16 1/512", one, full), cmp("bf16 2/512", two, full), cmp("bf16 1/2", one, two)
model.set_dtype(mx.float32); mx.eval(model.parameters()); (one32, f1), (full32, fW) = chosen(1), chosen(W)
res["fp32 experts 1/512"] = experts("fp32 experts 1/512", f1, fW)
res["fp32 1 against 512"], res["bf16 against fp32, 512"], res["bf16 against fp32, 1"] = cmp("fp32 1/512", one32, full32), cmp("bf16/fp32 512", full, full32), cmp("bf16/fp32 1", one, one32)
json.dump(res, open(out, "w"), indent=1)
