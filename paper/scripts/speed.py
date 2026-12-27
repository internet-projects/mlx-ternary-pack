"""speed.py NAME DIR MODE OUT.json    MODE = stock | small | fast | stock-fp32 | stock-bf16 (scales cast once) | ternel (its own packed model file, unchanged)
2,048-token prompt, 200 tokens, greedy, three runs, median. One process per mode."""
import json, statistics, sys
import mlx.core as mx
import common as C
from mlx_lm import stream_generate

name, path, mode, out = sys.argv[1:5]
model, tok = C.source(path); layers = 0
if mode in ("small", "fast"): layers = C.pack(model)
if mode == "fast": C.fast(model)
if mode.startswith("stock-"): layers = C.cast_scales(model, {"fp32": mx.float32, "bf16": mx.bfloat16}[mode[6:]])
para = ("The harbour was quiet in the early morning, and the fishermen were mending their nets while the "
        "first ferry of the day came in from the islands with mail, oranges and three sleepy travellers. ")
prompt = tok.encode(para * 80)[:2048]


last_ids = []


def run(p, n):
    ids = []
    for last in stream_generate(model, tok, p, max_tokens=n): ids.append(last.token)
    last_ids[:] = ids
    return last


run(prompt[:64], 16); mx.reset_peak_memory(); runs = []
for _ in range(3):
    r = run(prompt, 200); runs.append((r.prompt_tps, r.generation_tps, r.generation_tokens))
p, d = [r[0] for r in runs], [r[1] for r in runs]
res = dict(name=name, mode=mode, mlx=mx.__version__, layers_changed=layers, weights_gb=C.weight_gb(model), prompt_tokens=len(prompt),
           generated=[r[2] for r in runs], prefill=round(statistics.median(p), 1), decode=round(statistics.median(d), 1),
           decode_min=round(min(d), 1), decode_max=round(max(d), 1), peak_gb=round(mx.get_peak_memory() / 1e9, 2))
res["tokens"] = list(last_ids)
json.dump(res, open(out, "w"), indent=1); res.pop("tokens"); print("RESULT", json.dumps(res))
