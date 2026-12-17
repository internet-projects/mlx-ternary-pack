import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_ternary_pack import TritLinear, dequantize_ref, pack


def make_ternary_qlinear(n, k, g, rng):
    """An affine 2-bit QuantizedLinear laid out like Bonsai/Loyal MLX packs:
    codes in {0,1,2}, scale s, bias -s, so w = s*(code-1)."""
    t = rng.integers(-1, 2, size=(n, k)).astype(np.int8)
    s = (rng.random((n, k // g)) * 0.05 + 0.01).astype(np.float16)
    codes = (t + 1).astype(np.uint32).reshape(n, k // 16, 16)
    shifts = (np.arange(16, dtype=np.uint32) * 2)
    packed = (codes << shifts).sum(axis=2).astype(np.uint32)
    ql = nn.QuantizedLinear(k, n, bias=False, group_size=g, bits=2)
    ql.weight = mx.array(packed)
    ql.scales = mx.array(s)
    ql.biases = mx.array(-s)
    return ql, t, s


@pytest.mark.parametrize("g", [64, 128])
def test_dequant_ref_matches_numpy(g):
    rng = np.random.default_rng(0)
    t = rng.integers(-1, 2, size=(6, 512)).astype(np.int8)
    s = rng.random((6, 512 // g)).astype(np.float32)
    c = pack.pack_trits(t, g)
    w = dequantize_ref(mx.array(c), mx.array(s), None, 512, g)
    assert np.allclose(np.array(w), pack.dequantize_np(c, s, 512, g))


@pytest.mark.parametrize("g", [64, 128])
def test_from_quantized_linear_lossless(g):
    rng = np.random.default_rng(1)
    ql, t, s = make_ternary_qlinear(32, 512, g, rng)
    wq = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=g, bits=2)
    tl = TritLinear.from_quantized_linear(ql)
    wt = tl.dequantize(mx.float32)
    assert mx.array_equal(wq.astype(mx.float32), wt)
    x = mx.array(rng.standard_normal((3, 512)).astype(np.float32))
    assert mx.allclose(ql(x), tl(x), atol=1e-4)
    # stored size: 1.625 bpw codes + scales (+ biases if not symmetric)
    assert tl.bits_per_weight <= 1.625 + 32 / g + 1e-9


def test_rejects_non_ternary():
    rng = np.random.default_rng(2)
    lin = nn.Linear(256, 16, bias=False)
    lin.weight = mx.array(rng.standard_normal((16, 256)).astype(np.float32))
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=2)
    with pytest.raises(ValueError):
        TritLinear.from_quantized_linear(ql)


def test_from_linear_exact_and_bias():
    rng = np.random.default_rng(3)
    t = rng.integers(-1, 2, size=(8, 256)).astype(np.int8)
    s = (rng.random((8, 2)) + 0.5).astype(np.float16)
    lin = nn.Linear(256, 8, bias=True)
    lin.weight = mx.array(t * np.repeat(s.astype(np.float32), 128, 1))
    tl = TritLinear.from_linear(lin, 128)
    x = mx.array(rng.standard_normal((2, 5, 256)).astype(np.float32))
    assert tl(x).shape == (2, 5, 8)
    assert mx.allclose(lin(x), tl(x), rtol=2e-3, atol=2e-2)


def test_from_bitlinear_lossless():
    from mlx_lm.models.bitlinear_layers import BitLinear

    rng = np.random.default_rng(5)
    n, k = 24, 256
    for inv in (False, True):
        bl = BitLinear(k, n, bias=False, invert_weight_scales=inv)
        t = rng.integers(-1, 2, size=(n, k))
        codes = (t + 1).astype(np.uint8)
        p = n // 4
        packed = np.zeros((p, k), np.uint8)
        for i in range(4):
            packed |= codes[i * p : (i + 1) * p] << (2 * i)
        bl.weight = mx.array(packed)
        bl.weight_scale = mx.array([2.5], dtype=mx.bfloat16)
        tl = TritLinear.from_bitlinear(bl)
        x = mx.array(rng.standard_normal((3, k)).astype(np.float32))
        s = (1 / 2.5) if inv else 2.5
        ref = np.array(x) @ (t * s).T
        assert np.allclose(np.array(tl(x)), ref, rtol=1e-2, atol=1e-2)
