"""rested.py SCRIPT ARGS...   limits.py plus a pause of REST seconds (default 15) before every generation, so that no run starts on a chip still warm from the last one."""
import os, runpy, sys, time, mlx.core as mx, mlx_lm
mx.set_cache_limit(2 << 30); mx.set_memory_limit(40 << 30); gen = mlx_lm.stream_generate


def rested(*a, **k):
    mx.synchronize(); time.sleep(float(os.environ.get("REST", 15))); yield from gen(*a, **k)


mlx_lm.stream_generate = rested; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
