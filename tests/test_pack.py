import numpy as np
import pytest

from mlx_ternary_pack import pack


def test_byte_codec_exhaustive():
    # every digit combination round-trips through the TQ1_0 byte encoding
    d = np.array(np.meshgrid(*[range(3)] * 5, indexing="ij")).reshape(5, -1).T
    b = pack.encode_digits(d)
    assert len(set(b.tolist())) == 243
    assert (pack.decode_bytes(b) == d).all()


def test_zero_byte():
    assert pack.encode_digits(np.ones((1, 5), np.uint8))[0] == pack.ZERO_BYTE


@pytest.mark.parametrize("g", [32, 64, 128, 256])
@pytest.mark.parametrize("k", [256, 512, 5120])
def test_roundtrip(g, k):
    rng = np.random.default_rng(g + k)
    t = rng.integers(-1, 2, size=(7, k)).astype(np.int8)
    c = pack.pack_trits(t, g)
    assert c.shape == (7, pack.row_bytes(k, g))
    assert c.shape[1] % 4 == 0
    assert (pack.unpack_trits(c, k, g) == t).all()


def test_bits_per_weight():
    for g, bpw in [(64, 1.625), (128, 1.625), (256, 1.625)]:
        assert 8 * pack.group_bytes(g) / g == bpw
    # with fp16 scales: g128 -> 1.75 (PTQ1_0), g256 -> 1.6875 (TQ1_0)
    assert 8 * pack.group_bytes(128) / 128 + 16 / 128 == 1.75
    assert 8 * pack.group_bytes(256) / 256 + 16 / 256 == 1.6875


def test_row_padding_is_zero_trits():
    # K=17408 (Qwen3.8 intermediate) at g=128: 136 groups * 26 B = 3536 (mult of 4)
    assert pack.row_bytes(17408, 128) == 3536
    # odd group count -> padded with ZERO_BYTE
    t = np.ones((2, 128 * 3), np.int8)
    c = pack.pack_trits(t, 128)
    assert c.shape[1] == 80 and (c[:, 78:] == pack.ZERO_BYTE).all()


def test_dequant_symmetric_and_affine():
    rng = np.random.default_rng(0)
    t = rng.integers(-1, 2, size=(4, 256)).astype(np.int8)
    s = rng.random((4, 2)).astype(np.float32)
    c = pack.pack_trits(t, 128)
    w = pack.dequantize_np(c, s, 256, 128)
    assert np.allclose(w, t * np.repeat(s, 128, axis=1))
    z = -s * 0.5
    w2 = pack.dequantize_np(c, s, 256, 128, biases=z)
    assert np.allclose(w2, (t + 1) * np.repeat(s, 128, 1) + np.repeat(z, 128, 1))


def test_exact_ternary():
    rng = np.random.default_rng(1)
    t = rng.integers(-1, 2, size=(3, 256)).astype(np.int8)
    s = (rng.random((3, 2)) + 0.1).astype(np.float32)
    w = t * np.repeat(s, 128, 1)
    t2, s2 = pack.exact_ternary(w, 128)
    assert (t2 == t).all() and np.allclose(s2, s)
    with pytest.raises(ValueError):
        pack.exact_ternary(w + 0.01, 128)
