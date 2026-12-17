import numpy as np

from mlx_ternary_pack import pack, planar


def test_layout_sizes_match_t5():
    for g in (32, 64, 128, 256):
        bb, bt = planar.body_tail(g)
        assert bb % 4 == 0 and bb + bt == pack.group_bytes(g)
        pos = planar._positions(g)
        p = pos[pos >= 0]
        assert sorted(p.tolist()) == list(range(g))


def test_roundtrip_and_plane_alignment():
    rng = np.random.default_rng(0)
    for g in (32, 64, 128, 256):
        t = rng.integers(-1, 2, size=(5, 4 * g), dtype=np.int8)
        c = planar.pack_trits(t, g)
        assert c.shape[1] == planar.row_bytes(4 * g, g) and c.shape[1] % 4 == 0
        assert np.array_equal(planar.unpack_trits(c, 4 * g, g), t)
    bb, _ = planar.body_tail(128)
    assert bb == 24 and all((n * bb) % 4 == 0 for n in range(5))


def test_p5_kernel_math_emulation():
    """Numpy emulation of kernels7.p5_qmv's word loop + tail loop."""
    rng = np.random.default_rng(1)
    for g in (32, 64, 128, 256):
        n, k, m = 3, 4 * g, 2
        t = rng.integers(-1, 2, size=(n, k), dtype=np.int8)
        s = rng.random((n, k // g)).astype(np.float32)
        x = rng.standard_normal((m, k)).astype(np.float32)
        c = planar.pack_trits(t, g)
        bb, bt = planar.body_tail(g)
        ng = k // g
        dig = pack.decode_bytes(np.arange(256, dtype=np.uint8)).astype(np.float32) - 1
        words = c.view(np.uint32) if c.flags["C_CONTIGUOUS"] else None
        y = np.zeros((m, n), np.float32)
        for r in range(n):
            for wi in range(ng * bb // 4):
                gi, j0 = wi // (bb // 4), (wi % (bb // 4)) * 4
                w = int(words[r, wi])
                for b in range(4):
                    d = dig[(w >> (8 * b)) & 255]
                    for nn in range(5):
                        y[:, r] += s[r, gi] * d[nn] * x[:, gi * g + j0 + b + nn * bb]
            for ti in range(ng * bt):
                gi, i = ti // bt, ti % bt
                d = dig[c[r, ng * bb + ti]]
                for nn in range(5):
                    p = 5 * bb + 5 * i + nn
                    if p < g:
                        y[:, r] += s[r, gi] * d[nn] * x[:, gi * g + p]
        w = (t.reshape(n, ng, g) * s[:, :, None]).reshape(n, k)
        assert np.allclose(y, x @ w.T, atol=1e-4)
