"""maple_split.py OUT_DIR MODEL   bench_moe_formats.py on one model with two more modes: zero-aware in the dense layers only, and in the expert layers only (the kit's kernel in the rest)."""
import importlib.util
src = open(importlib.util.find_spec("bench_moe_formats").origin).read()
a = 'modes = ["mlx2", "mlx2 f32", "p5", "bitcos"]'; assert src.count(a) == 1
src = src.replace(a, 'modes = ["mlx2", "mlx2 f32", "p5", "bitcos", "z-dense", "z-experts"]').replace("{k:8s}", "{k:9s}").replace('if __name__ == "__main__":', '''def only(cls, mine):
    f = cls.__call__
    def call(self, *a, **k):
        m = bmf.MODE
        if not m.startswith("z-"): return f(self, *a, **k)
        bmf.MODE = "bitcos" if m == mine else "p5"
        try: return f(self, *a, **k)
        finally: bmf.MODE = m
    cls.__call__ = call


only(Dense, "z-dense"); only(Experts, "z-experts")
if __name__ == "__main__":''')
exec(compile(src, "bench_moe_formats.py", "exec"))
