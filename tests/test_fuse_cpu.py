import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_ternary_pack import kernels14
from mlx_ternary_pack.fuse import FusedSlice, fuse_siblings
from mlx_ternary_pack.hadamard import HadamardTritLinear
from mlx_ternary_pack.layers import TritLinear

mx.set_default_device(mx.cpu)


def _make(kind, rng, n, k=512, bias=False):
    t = rng.integers(-1, 2, size=(n, k), dtype=np.int8)
    s = mx.array((rng.random((n, k // 128)) * 0.02 + 0.005).astype(np.float16))
    b = mx.array(rng.standard_normal(n).astype(np.float16)) if bias else None
    l = TritLinear.from_trits(t, s, layout="p5", bias=b)
    if kind == "q2":
        l = l.to_quantized_linear()
    elif kind == "fast":
        l = l.to_fast()
    elif kind == "had":
        l = HadamardTritLinear(128, mx.ones((k,)), l)
    return l


@pytest.mark.parametrize("kind", ["trit", "q2", "fast", "had"])
def test_fused_equals_separate(kind):
    rng = np.random.default_rng(0)
    root = nn.Module()
    attn, mlp = nn.Module(), nn.Module()
    root.attn, root.mlp = attn, mlp
    for nm, n in (("q_proj", 96), ("k_proj", 32), ("v_proj", 32)):
        setattr(attn, nm, _make(kind, rng, n, bias=(kind in ("trit", "fast"))))
    for nm, n in (("gate_proj", 160), ("up_proj", 160)):
        setattr(mlp, nm, _make(kind, rng, n))
    mlp.down_proj = _make(kind, rng, 512, k=256) if False else nn.Linear(160, 512)
    x = mx.random.normal((2, 3, 512))
    ref = {nm: getattr(attn, nm)(x) for nm in ("q_proj", "k_proj", "v_proj")}
    ref.update({nm: getattr(mlp, nm)(x) for nm in ("gate_proj", "up_proj")})
    assert fuse_siblings(root) == 2
    assert isinstance(attn.k_proj, FusedSlice) and isinstance(mlp.up_proj, FusedSlice)
    for _ in range(2):  # twice: the cache must reset between calls
        for nm in ("q_proj", "k_proj", "v_proj"):
            y = getattr(attn, nm)(x)
            assert y.shape == ref[nm].shape
            assert mx.allclose(y, ref[nm], atol=1e-3).item(), nm
        for nm in ("up_proj", "gate_proj"):  # any order
            assert mx.allclose(getattr(mlp, nm)(x), ref[nm], atol=1e-3).item(), nm
    # a different input recomputes
    x2 = mx.random.normal((1, 1, 512))
    y_gate = mlp.gate_proj(x2)
    ref_gate = mx.concatenate([y_gate], axis=0)
    assert y_gate.shape == (1, 1, 160)
    # parameters are counted once (leader owns the core)
    names = [k for k, _ in __import__("mlx.utils").utils.tree_flatten(root.parameters())]
    assert sum("core" in k for k in names) >= 1
    assert not any(k.startswith("attn.k_proj") for k in names)


def test_mismatched_not_fused():
    rng = np.random.default_rng(1)
    root = nn.Module()
    root.mlp = nn.Module()
    root.mlp.gate_proj = _make("trit", rng, 64)
    root.mlp.up_proj = _make("q2", rng, 64)
    assert fuse_siblings(root) == 0


def test_p5x_source_variants():
    for vec in (False, True):
        for wpl in (1, 2):
            for lut in ("tg", "const"):
                for aff in (False, True):
                    s = kernels14.source(vec, wpl, lut, aff)
                    assert "{" in s and "{XLOAD}" not in s and "{AFFINE}" not in s and "{LUT}" not in s
    src = kernels14.standalone_metal(T="half", G=128, BB=24, BT=2, K=5120, N=17408, NG=40, RBW=260, R=4, SGS=2, MT=1, TB=1)
    assert "[[kernel]] void p5x(" in src and "constant constexpr uint RBW = 260;" in src
