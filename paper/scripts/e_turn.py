"""e_turn.py NAME DIR OUT.json REPS   Fair 2-bit and packed "small" in turn in one process; both models stay in memory.
Fair 2-bit = scales and biases cast once to the activation type (types measured as in d_types.py; FP32 for Nemotron, which is lossless). Prompt and settings of speed.py."""
import collections, json, statistics, sys
import mlx.core as mx, mlx.nn as nn, mlx_lm
import common as C
from mlx_lm import stream_generate

name, path, out, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
fair, tok = C.source(path)
mods = [m for _, m in fair.named_modules() if isinstance(m, nn.Module) and m.get("scales") is not None and "Embedding" not in type(m).__name__]
seen, orig = collections.defaultdict(set), {c: c.__call__ for c in {type(m) for m in mods}}


def spy(c):
    f = orig[c]
    def call(self, x, *a, **k): seen[id(self)].add(x.dtype); return f(self, x, *a, **k)
    return call


para = ("The harbour was quiet in the early morning, and the fishermen were mending their nets while the "
        "first ferry of the day came in from the islands with mail, oranges and three sleepy travellers. ")
prompt = tok.encode(para * 80)[:2048]


def run(model, p, n):
    ids = []
    for r in stream_generate(model, tok, p, max_tokens=n): ids.append(r.token)
    return r, ids


for c in orig: c.__call__ = spy(c)
run(fair, prompt[:64], 4)
for c, f in orig.items(): c.__call__ = f
casts, exact = collections.Counter(), True
for m in mods:
    d = seen[id(m)]; s = m.scales.dtype
    if len(d) != 1 or next(iter(d)) == s: continue
    a = next(iter(d)); to = a if a == mx.float32 else mx.float32 if (s, a) == (mx.float16, mx.bfloat16) else a
    new = m.scales.astype(to); exact = exact and mx.all(new.astype(mx.float32) == m.scales.astype(mx.float32)).item(); m.scales = new
    if m.get("biases") is not None: m.biases = m.biases.astype(to)
    casts[f"{s} to {to}, activations {a}".replace("mlx.core.", "")] += 1
mx.eval(fair.parameters())
small, _ = C.source(path); layers = C.pack(small); mx.clear_cache()
print("[types]", name, dict(casts) or "no cast needed", f"exact {exact}, {layers} packed layers, {mx.get_active_memory() / 1e9:.1f} GB held", flush=True)
forms, runs, ids = {"fair2": fair, "small": small}, {"fair2": [], "small": []}, {}
for rep in range(-1, reps):
    for k in (list(forms) if rep % 2 else list(forms)[::-1]):
        r, t = run(forms[k], prompt[:64] if rep < 0 else prompt, 16 if rep < 0 else 200)
        if rep >= 0: runs[k].append((r.prompt_tps, r.generation_tps)); ids[k] = t
same = next((i for i, (a, b) in enumerate(zip(ids["fair2"], ids["small"])) if a != b), len(ids["small"]))
for k, v in runs.items():
    p, d = [a for a, _ in v], [b for _, b in v]
    print(f"[decode] {name} {k:6s} {statistics.median(d):.1f} tok/s [{min(d):.1f}, {max(d):.1f}], prompt {statistics.median(p):.0f} [{min(p):.0f}, {max(p):.0f}], first {same} tokens the same", flush=True)
json.dump(dict(name=name, mlx=mx.__version__, mlx_lm=mlx_lm.__version__, casts=dict(casts), exact=exact, reps=reps, runs=runs, tokens=ids, first_same=same), open(out, "w"))
