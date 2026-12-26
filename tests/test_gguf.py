import numpy as np
import pytest

from mlx_ternary_pack import gguf_ternary as gt
from mlx_ternary_pack import pack

gguf = pytest.importorskip("gguf")
from gguf import GGMLQuantizationType as QT  # noqa: E402
from gguf import quants  # noqa: E402


@pytest.mark.parametrize("name", ["TQ1_0", "TQ2_0"])
def test_matches_gguf_py(name):
    rng = np.random.default_rng(0)
    t = rng.integers(-1, 2, size=(4, 512)).astype(np.float32)
    s = (rng.random((4, 2)) + 0.5).astype(np.float16).astype(np.float32)
    w = t * np.repeat(s, 256, axis=1)
    raw = quants.quantize(w, getattr(QT, name))
    back = quants.dequantize(raw, getattr(QT, name))
    tr, sc, qk = gt.decode_tensor(raw, 512, name)
    assert qk == 256
    assert (tr == t).all()
    assert np.allclose(tr * np.repeat(sc.astype(np.float32), 256, 1), back)


def test_encode_tq1_0_roundtrip_and_t5():
    rng = np.random.default_rng(1)
    t = rng.integers(-1, 2, size=(3, 768)).astype(np.int8)
    d = (rng.random((3, 3)) + 0.1).astype(np.float16)
    raw = gt.encode_tq1_0(t, d)
    tr, sc, qk = gt.decode_tensor(raw, 768, "TQ1_0")
    assert (tr == t).all() and (sc == d).all()
    back = quants.dequantize(raw.reshape(3, -1), QT.TQ1_0)
    assert np.allclose(back, t * np.repeat(d.astype(np.float32), 256, 1))
    # into T5 at the same group size: same bytes per weight as TQ1_0 (1.6875 bpw)
    c = pack.pack_trits(tr, 256)
    assert (c.nbytes + sc.nbytes) * 8 / t.size == 1.6875
    assert (pack.unpack_trits(c, 768, 256) == t).all()


def test_ptq1_0_layout():
    # PTQ1_0 = TQ1_0 packing with 128-weight blocks and 32/16/8 staging
    rng = np.random.default_rng(2)
    t = rng.integers(-1, 2, size=(5, 128)).astype(np.int16) + 1
    blocks = np.zeros((5, 28), np.uint8)

    def enc(cols, four=False):
        q = np.zeros_like(cols[0], dtype=np.uint16)
        for c in cols:
            q = q * 3 + c
        if four:
            q = q * 3
        return ((q * 256 + 242) // 243).astype(np.uint8)

    blocks[:, 0:16] = enc([t[:, n * 16 : n * 16 + 16] for n in range(5)])
    blocks[:, 16:24] = enc([t[:, 80 + n * 8 : 80 + n * 8 + 8] for n in range(5)])
    blocks[:, 24:26] = enc([t[:, 120 + n * 2 : 120 + n * 2 + 2] for n in range(4)], True)
    blocks[:, 26:28] = np.full((5, 1), 0.25, np.float16).view(np.uint8)
    tr, sc, qk = gt.decode_tensor(blocks, 128, "PTQ1_0")
    assert qk == 128 and (tr == t - 1).all() and (sc == 0.25).all()


def test_pq2_0():
    # block_pq2_0 = fp16 scale, then 128 codes of 2 bits (code = trit + 1), lowest bits first
    rng = np.random.default_rng(7)
    t = rng.integers(-1, 2, size=(6, 128), dtype=np.int8)
    d = (rng.random(6) + 0.1).astype(np.float16)
    q = (t + 1).astype(np.uint8).reshape(6, 32, 4)
    qs = (q << np.arange(0, 8, 2, dtype=np.uint8)).sum(-1).astype(np.uint8)
    blocks = np.concatenate([d.reshape(-1, 1).view(np.uint8), qs], axis=1)
    tr, sc, qk = gt.decode_tensor(blocks, 256, "PQ2_0")
    assert qk == 128 and np.array_equal(tr, t.reshape(3, 256)) and np.array_equal(sc, d.reshape(3, 2))
    blocks[2, 5] |= 3
    with pytest.raises(ValueError):
        gt.decode_tensor(blocks, 256, "PQ2_0")
