"""agree.py NAME DIR OUT.json [TOKENS=4096]
Teacher-forced on public text in windows of 512, ONE TOKEN PER STEP with a cache: longer steps would send small mode through the
2-bit path and would not test the packed kernels. Control = stock against itself in one 512-token step (what a change of step size does alone).
Fast mode uses the same kernels as stock, so it runs on the first 1,024 tokens only. Zeros are counted over all packed weights."""
import json, os, sys
import mlx.core as mx, numpy as np
import common as C
from mlx_lm.models.cache import make_prompt_cache
from mlx_ternary_pack import TritLinear, TritSwitchLinear, pack

name, path, out = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 4096; W = 512
model, tok = C.source(path); T = os.environ["TEXT"] + "/"
half = N // 2 // W * W; ids = []
for f in ("wiki", "code"):
    t = tok.encode(open(T + f + ".txt").read(), add_special_tokens=False)[:half]; assert len(t) == half, f"{f}: text too short"; ids += t
wins = [ids[i:i + W] for i in range(0, len(ids), W)]


def steps(win, step):
    c = make_prompt_cache(model); o = []
    for i in range(0, len(win), step):
        l = model(mx.array([win[i:i + step]]), cache=c)[0].astype(mx.float32); mx.eval(l); o.append(np.array(l))
    return np.concatenate(o)


def compare(ref, get, wins):
    n = same = 0; top = 0.0; tot = 0.0; gaps = []
    for r, w in zip(ref, wins):
        x = get(w); d = np.abs(x - r); a, b = r.argmax(-1), x.argmax(-1); top = max(top, float(d.max())); tot += float(d.mean()) * len(w)
        n += len(w); same += int((a == b).sum())
        for i in np.nonzero(a != b)[0]: gaps.append(float(r[i, a[i]] - r[i, b[i]]))
    return dict(tokens=n, same_top1=same, top1_pct=round(100 * same / n, 3), max_logit_diff=round(top, 4), mean_logit_diff=round(tot / n, 5),
                largest_source_gap_where_different=round(max(gaps, default=0), 4))


ref = [steps(w, 1) for w in wins]; res = dict(name=name, mlx=mx.__version__)
res["control_stock_512"] = compare(ref, lambda w: steps(w, W), wins); print("control", res["control_stock_512"], flush=True)
res["packed_layers"] = C.pack(model)
zero_of = (pack.decode_bytes(np.arange(256, dtype=np.uint8)) == 1).sum(-1); weights = zeros = 0
for _, m in model.named_modules():
    if not isinstance(m, (TritLinear, TritSwitchLinear)): continue
    b = np.array(m.trits); w = int(np.prod(b.shape[:-1])) * m.input_dims
    z = int((np.bincount(b.reshape(-1), minlength=256) * zero_of).sum()) - (5 * b.size - w)  # padding digits are always zero
    weights += w; zeros += z
res["zeros"] = dict(weights=weights, zeros=zeros, fraction=round(zeros / weights, 6), bitcos_code_bits=round(2 - zeros / weights, 4))
print("zeros", res["zeros"], flush=True)
res["small"] = compare(ref, lambda w: steps(w, 1), wins); print("small", res["small"], flush=True)
C.fast(model); k = max(1, 1024 // W); res["fast"] = compare(ref[:k], lambda w: steps(w, 1), wins[:k]); print("fast", res["fast"])
res["peak_gb"] = round(mx.get_peak_memory() / 1e9, 2); json.dump(res, open(out, "w"), indent=1); print("RESULT", json.dumps(res))
