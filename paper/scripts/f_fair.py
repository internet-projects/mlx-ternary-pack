"""f_fair.py MODEL OUT.json KNOBS.json   bench_model_formats.py for models with FP16 scales and FP32 activations: its row "mlx2" is stock 2-bit with the scales cast to FP32 (exact).
First checks every kernel with FP32 inputs against dense FP32 products."""
import sys, numpy as np, mlx.core as mx
import bench_model_formats as bmf
from formats import Fmt

rng, bad, n = np.random.default_rng(3), 0, 0
for shape in ((70, 2560), (33, 4096)):
    for z in (0.0, 0.33, 0.5):
        t = np.where(rng.random(shape) < z, 0, rng.integers(0, 2, shape) * 2 - 1).astype(np.int8); s = (rng.random((shape[0], shape[1] // 128)) * .02 + .005).astype(np.float16)
        w = mx.array(t.astype(np.float32) * np.repeat(s.astype(np.float32), 128, axis=1))
        for m in (1, 2):
            x = mx.random.normal((m, shape[1])); ref = x @ w.T
            for k in ("fp5", "bp2", "bitcos"):
                y = Fmt(k, t, s, 128)(x); e = (mx.abs(y - ref).max() / mx.abs(ref).max()).item(); n += 1
                if y.dtype != mx.float32 or not e < 1e-4: bad += 1; print("[wrong]", k, shape, z, m, y.dtype, e)
print(f"[check] FP32 inputs {n - bad}/{n} pass", flush=True)
if bad: sys.exit(3)


class Fair(bmf.Switch):
    def __init__(self, layer, knobs):
        super().__init__(layer, knobs); q = self._q2; q.scales, q.biases = q.scales.astype(mx.float32), q.biases.astype(mx.float32); mx.eval(q.parameters())


bmf.Switch = Fair; bmf.main()
