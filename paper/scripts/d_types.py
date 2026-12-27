"""d_types.py NAME DIR OUT.json REPS   Stock 2-bit model in two forms, in turn, in one process: as published, and with the scales and biases of
every quantized layer cast once to the type of the activations that reach it. Prompt and settings of speed.py. Embeddings stay as they are."""
import collections, json, statistics, sys
import mlx.core as mx, mlx.nn as nn
from mlx_lm import load, stream_generate

name, path, out, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
model, tok = load(path, trust_remote_code=True); mx.eval(model.parameters())
mods = [m for _, m in model.named_modules() if isinstance(m, nn.Module) and m.get("scales") is not None and "Embedding" not in type(m).__name__]
seen, orig = collections.defaultdict(set), {c: c.__call__ for c in {type(m) for m in mods}}


def spy(c):
    f = orig[c]
    def call(self, x, *a, **k): seen[id(self)].add(x.dtype); return f(self, x, *a, **k)
    return call


para = ("The harbour was quiet in the early morning, and the fishermen were mending their nets while the "
        "first ferry of the day came in from the islands with mail, oranges and three sleepy travellers. ")
prompt = tok.encode(para * 80)[:2048]


def run(p, n):
    ids = []
    for r in stream_generate(model, tok, p, max_tokens=n): ids.append(r.token)
    return r, ids


for c in orig: c.__call__ = spy(c)
run(prompt[:64], 4)
for c, f in orig.items(): c.__call__ = f
short = lambda d: str(d).split(".")[-1]
types = collections.Counter(f"scales {short(m.scales.dtype)}, activations {'/'.join(sorted(map(short, seen[id(m)]))) or 'not seen'}" for m in mods)
todo = [(m, next(iter(seen[id(m)]))) for m in mods if len(seen[id(m)]) == 1 and next(iter(seen[id(m)])) != m.scales.dtype]
print("[types]", name, dict(types), f"{len(todo)} layers to cast", flush=True)
res = dict(name=name, mlx=mx.__version__, types=dict(types), cast=len(todo), reps=reps)
if todo:
    forms = {"published": [(m, m.scales, m.get("biases")) for m, _ in todo]}
    forms["cast"] = [(m, m.scales.astype(d), None if m.get("biases") is None else m.biases.astype(d)) for m, d in todo]
    mx.eval([[s, b] for _, s, b in forms["cast"] if b is not None], [s for _, s, _ in forms["cast"]])
    res["exact"] = all(mx.all(a[1].astype(mx.float32) == b[1].astype(mx.float32)).item() for a, b in zip(forms["published"], forms["cast"]))
    res["extra_gb"] = round(sum(b[1].nbytes - a[1].nbytes + (0 if a[2] is None else b[2].nbytes - a[2].nbytes) for a, b in zip(forms["published"], forms["cast"])) / 1e9, 3)
    def use(k):
        for m, s, b in forms[k]:
            m.scales = s
            if b is not None: m.biases = b
    runs, ids = {k: [] for k in forms}, {}
    for rep in range(-1, reps):
        for k in (list(forms) if rep % 2 else list(forms)[::-1]):
            use(k); r, t = run(prompt[:64] if rep < 0 else prompt, 16 if rep < 0 else 200)
            if rep >= 0: runs[k].append((r.prompt_tps, r.generation_tps)); ids[k] = t
    same = next((i for i, (a, b) in enumerate(zip(ids["published"], ids["cast"])) if a != b), len(ids["cast"]))
    res.update(runs=runs, tokens=ids, first_same=same, generated=len(ids["cast"]))
    for k, v in runs.items():
        p, d = [a for a, _ in v], [b for _, b in v]
        print(f"[decode] {name} {k:9s} {statistics.median(d):.1f} tok/s [{min(d):.1f}, {max(d):.1f}], prompt {statistics.median(p):.0f} [{min(p):.0f}, {max(p):.0f}]", flush=True)
    print(f"[model] {name}: first {same} of {len(ids['cast'])} tokens the same, scales exact after the cast: {res['exact']}, {res['extra_gb']} GB more", flush=True)
json.dump(res, open(out, "w"))
