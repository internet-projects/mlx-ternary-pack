"""Greedy decoding of a whole dense ternary model, with one format for its ternary layers.

Usage: python bench_model_formats.py MODEL_DIR OUT.json [KNOBS.json]   (KNOBS = output of bench_formats.py)
Prompts always run on the stock 2-bit layers, so only decoding is compared and the
2-bit copy stays in memory: do not read memory use from this test.
"""
import gc
import json
import os
import statistics
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load, stream_generate

from formats import Fmt
from mlx_ternary_pack import convert_model, planar
from mlx_ternary_pack.layers import TritLinear

GEN, REPS = int(os.environ.get("GEN", 128)), int(os.environ.get("REPS", 5))
PARA = ("The harbour town woke slowly. Fishing boats came in with the tide, gulls "
        "followed them, and the market stalls opened one by one along the quay. ")
MODE = "mlx2"


class Switch(nn.Module):
    """Holds every format of one layer; MODE selects the one for up to 4 tokens."""

    def __init__(self, layer, knobs):
        super().__init__()
        if "tbiases" in layer:
            raise ValueError("layer has biases")
        t = planar.unpack_trits(np.array(layer.trits), layer.input_dims, layer.group_size)
        self._zeros, self._size = int((t == 0).sum()), t.size
        s = layer.tscales
        self._f = {k: Fmt(k, t, s, layer.group_size, **knobs.get(k, {})) for k in ("bp2", "bitcos")}
        self._f["fp5"] = Fmt.__new__(Fmt)
        bb, bt = planar.body_tail(layer.group_size)
        self._f["fp5"].__dict__.update(kind="fp5", n=layer.output_dims, k=layer.input_dims, g=layer.group_size, knobs=knobs.get("fp5", {}),
                                       a=[layer.trits, s],
                                       extra=(("G", layer.group_size), ("BB", bb), ("BT", bt), ("RBW", layer.trits.shape[1] // 4)))
        self._p5, self._q2 = layer, layer.to_quantized_linear()
        self._bias = layer.get("bias")
        mx.eval([self._f[k].a for k in self._f], self._q2.parameters())

    def __call__(self, x):
        k = self._p5.input_dims
        if MODE == "mlx2" or x.size // k > 4:
            return self._q2(x)
        if MODE == "p5":
            return self._p5(x)
        y = self._f[MODE](x.reshape(-1, k)).reshape(*x.shape[:-1], -1)
        return y if self._bias is None else y + self._bias


def main():
    global MODE
    path, out = sys.argv[1], sys.argv[2]
    knobs = {}
    if len(sys.argv) > 3:
        kn = json.load(open(sys.argv[3]))["knobs"]
        knobs = {k: kn[k]["1"] for k in ("bp2", "bitcos", "fp5")}
    model, tok = load(path)
    msgs = [{"role": "user", "content": PARA * 6 + "\nWrite a short story that continues this scene."}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
    convert_model(model, verbose=False)
    sw = []
    for _, mod in list(model.named_modules()):
        for key, v in list(mod.items()):
            if type(v) is TritLinear:
                mod[key] = Switch(v, knobs)
                sw.append(mod[key])
            elif isinstance(v, list):
                for i, e in enumerate(v):
                    if type(e) is TritLinear:
                        v[i] = Switch(e, knobs)
                        sw.append(v[i])
    gc.collect()
    mx.clear_cache()
    n = sum(s._size for s in sw)
    res = dict(model=os.path.basename(path.rstrip("/")), mlx=mx.__version__, layers=len(sw), ternary_weights=n, gen=GEN,
               zeros=sum(s._zeros for s in sw) / n, runs={}, tokens={},
               bits={k: 8 * sum(s._f[k].nbytes for s in sw) / n for k in ("bp2", "bitcos", "fp5")})
    if not sw:
        sys.exit("no ternary layer found")
    print("[model]", {k: v for k, v in res.items() if k not in ("runs", "tokens")}, flush=True)
    modes = ["mlx2", "p5", "fp5", "bp2", "bitcos"]
    for rep in range(REPS + 1):  # the first round is a warm-up and not counted
        for MODE in (modes if rep % 2 else modes[::-1]):
            toks = []
            for r in stream_generate(model, tok, prompt, max_tokens=GEN):
                toks.append(r.token)
            if rep:
                res["runs"].setdefault(MODE, []).append(r.generation_tps)
            res["tokens"][MODE] = toks
        json.dump(res, open(out, "w"))
    ref = statistics.median(res["runs"]["mlx2"])
    for m in modes:
        v = res["runs"][m]
        same = next((i for i, (a, b) in enumerate(zip(res["tokens"]["mlx2"], res["tokens"][m])) if a != b), GEN)
        print(f"[decode] {m:7s} {statistics.median(v):.1f} tok/s [{min(v):.1f}, {max(v):.1f}] {statistics.median(v) / ref:.2f}x, first {same} tokens as mlx2")
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
