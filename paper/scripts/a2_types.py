"""a2_types.py OUT.json KNOBS.json   Single products again, with a second stock 2-bit set whose scales and biases have the type of the inputs (BF16).
Same layers, chain and timer as bench_formats.py, knobs taken from its result, 1 and 2 tokens, every set in the same random rounds."""
import json, random, statistics, sys
import mlx.core as mx, mlx.nn as nn
import bench_formats as B
from formats import Fmt
from mlx_ternary_pack.layers import TritLinear

out, kn = sys.argv[1], json.load(open(sys.argv[2]))["knobs"]; G = B.G; copy = lambda v: v + mx.zeros_like(v)
base = {s: (B.trits(s, 0.375), B.scales(s)) for s in (B.UP, B.DOWN)}
p5 = {s: TritLinear.from_trits(t, mx.array(sc), layout="p5") for s, (t, sc) in base.items()}; q2 = {s: l.to_quantized_linear() for s, l in p5.items()}


def stock(s, dtype=None):
    q = q2[s]; c = nn.QuantizedLinear(s[1], s[0], bias=False, group_size=G, bits=2)
    c.update({k: copy(v if dtype is None or k == "weight" else v.astype(dtype)) for k, v in q.parameters().items()}); return c


def packed(s):
    c = TritLinear(s[1], s[0], layout="p5"); c.update({k: copy(v) for k, v in p5[s].parameters().items()}); return c


def fmt(kind, z=None):
    pro = {s: Fmt(kind, base[s][0] if z is None else B.trits(s, z), base[s][1], G) for s in (B.UP, B.DOWN)}
    def make(s):
        f = object.__new__(Fmt); f.__dict__.update(pro[s].__dict__); f.a = [copy(v) for v in f.a]; f.knobs = kn[kind]["1"]; return f
    return B.pair(make)


sets = {"mlx2": B.pair(stock), "mlx2 bf16": B.pair(lambda s: stock(s, mx.bfloat16)), "p5": B.pair(packed), "fp5": fmt("fp5"), "bp2": fmt("bp2")}
for z in B.ZEROS: sets[f"bitcos z={z}"] = fmt("bitcos", z)
for b in B.READ_BITS: sets[f"read {b}"] = B.pair(lambda s, b=b: B.Read(s, b))
print("[types]", {n: str(sets[n][0][0].scales.dtype) for n in ("mlx2", "mlx2 bf16")}, "inputs bfloat16", flush=True)
jobs = [(n, m) for n in sets for m in ((1,) if n.startswith("read") else (1, 2))]; fns = {}
for n, m in jobs:
    kind, layers = n.split()[0], sets[n]
    if kind in ("fp5", "bp2", "bitcos") and m == 2:
        layers = []
        for pr in sets[n]:
            two = []
            for f in pr: c = object.__new__(Fmt); c.__dict__.update(f.__dict__); c.knobs = kn[kind]["2"]; two.append(c)
            layers.append(tuple(two))
    fns[n, m] = B.chain(layers, m); B.us(fns[n, m], 4)
times = {j: [] for j in jobs}; order = random.Random(2)
for _ in range(B.ROUNDS):
    order.shuffle(jobs)
    for j in jobs: times[j].append(B.us(fns[j], B.ITERS))
med = {j: statistics.median(v) for j, v in times.items()}
for (n, m), v in sorted(times.items(), key=lambda t: (t[0][1], t[0][0])):
    print(f"[time] m={m} {n:16s} {med[n, m]:.1f} us [{min(v):.1f}, {max(v):.1f}]  {med[n, m] / med['mlx2', m]:.2f}x mlx2  {med[n, m] / med['mlx2 bf16', m]:.2f}x mlx2 bf16", flush=True)
json.dump(dict(mlx=mx.__version__, rounds=B.ROUNDS, iters=B.ITERS, timing=[dict(name=n, m=m, us=v, median=med[n, m]) for (n, m), v in times.items()]), open(out, "w"), indent=1)
