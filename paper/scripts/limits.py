"""Memory limits (2 GB buffer cache, 40 GB memory), then the script: python limits.py SCRIPT ARGS..."""
import runpy, sys, mlx.core as mx
mx.set_cache_limit(2 << 30); mx.set_memory_limit(40 << 30)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
