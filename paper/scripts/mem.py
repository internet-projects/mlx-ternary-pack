"""mem.py DIR PROMPT_TOKENS PREFILL_STEP OUT.json   One model, one process, loaded as a user would load it (plain mlx-lm with the shipped model file), with the memory limits of common.py.
Prompt text of speed.py, 200 tokens, greedy. MLX's own numbers plus this process's physical footprint; the lifetime peak also comes from /usr/bin/time -l outside."""
import ctypes, json, os, sys
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate
mx.set_cache_limit(2 << 30); mx.set_memory_limit(40 << 30)
path, n, step, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
lib = ctypes.CDLL("/usr/lib/libproc.dylib")


def foot():  # rusage_info_v4: 16 bytes uuid, then uint64 fields; phys_footprint is field 7, lifetime_max_phys_footprint field 28
    b = (ctypes.c_uint64 * 64)(); assert lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(b)) == 0
    return round(b[2 + 7] / 1e9, 2), round(b[2 + 28] / 1e9, 2)


g = lambda x: round(x / 1e9, 2)
model, tok = load(path, trust_remote_code=True); mx.eval(model.parameters())
r = dict(path=os.path.basename(path), mode=os.environ.get("MLX_TERNARY_MODE", ""), step=step, weights=g(sum(v.nbytes for _, v in tree_flatten(model.parameters()))), load_active=g(mx.get_active_memory()), load_peak=g(mx.get_peak_memory()), load_foot=foot())
para = ("The harbour was quiet in the early morning, and the fishermen were mending their nets while the "
        "first ferry of the day came in from the islands with mail, oranges and three sleepy travellers. ")
prompt = tok.encode(para * 400)[:n]; assert len(prompt) == n
mx.clear_cache(); mx.reset_peak_memory(); k = 0
for last in stream_generate(model, tok, prompt, max_tokens=200, prefill_step_size=step): k += 1
r.update(prompt=n, generated=k, active=g(mx.get_active_memory()), peak=g(mx.get_peak_memory()), cache=g(mx.get_cache_memory()), foot=foot(), prompt_tps=round(last.prompt_tps, 1), decode_tps=round(last.generation_tps, 1))
json.dump(r, open(out, "w")); print("RESULT", json.dumps(r))
