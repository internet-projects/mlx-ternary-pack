"""Emulates, in numpy, the exact integer/float steps each Metal decode
variant uses, so the kernel arithmetic is checked off the Mac."""
import numpy as np

from mlx_ternary_pack import pack


def alu_dot5(q, x5):
    # mirrors t5_dot5_alu in kernels.py
    a = 0.0
    t = int(q)
    for n in range(5):
        u = t * 3
        a += float(u >> 8) * x5[n]
        t = u & 255
    return a


def lut_table():
    # mirrors _LUT_INIT in kernels.py (built for all 256 byte values)
    tab = np.zeros((256, 5), np.float32)
    for i in range(256):
        t = i
        for n in range(5):
            u = t * 3
            tab[i, n] = u >> 8
            t = u & 255
    return tab


def test_alu_and_lut_match_reference():
    rng = np.random.default_rng(0)
    tab = lut_table()
    d = np.array(np.meshgrid(*[range(3)] * 5, indexing="ij")).reshape(5, -1).T
    bytes_ = pack.encode_digits(d)
    for q, dd in zip(bytes_, d):
        x5 = rng.standard_normal(5)
        ref = float((dd * x5).sum())
        assert abs(alu_dot5(q, x5) - ref) < 1e-9
        assert np.allclose(tab[q], dd)


def emulate_qmv(x, codes, scales, biases, k, g, rows=None):
    """Word/byte loop exactly as in the qmv kernel (one output row at a time)."""
    n = codes.shape[0]
    ng = k // g
    b_ = pack.group_bytes(g)
    nb = ng * b_
    nw = (nb + 3) // 4
    cw = codes.view(np.uint32)
    y = np.zeros(n)
    for row in rows if rows is not None else range(n):
        acc = 0.0
        for w in range(nw):
            xv = np.zeros(20)
            sx = np.zeros(4)
            gi = [0] * 4
            for b in range(4):
                bi = 4 * w + b
                gg = min(bi // b_, ng - 1)
                j = bi - gg * b_
                gi[b] = gg
                for nn in range(5):
                    slot = 5 * j + nn
                    ok = bi < nb and slot < g
                    v = x[gg * g + slot] if ok else 0.0
                    xv[5 * b + nn] = v
                    sx[b] += v
            word = int(cw[row, w])
            for b in range(4):
                q = (word >> (8 * b)) & 255
                dsum = alu_dot5(q, xv[5 * b : 5 * b + 5])
                s = float(scales[row, gi[b]])
                if biases is None:
                    acc += s * (dsum - sx[b])
                else:
                    acc += s * dsum + float(biases[row, gi[b]]) * sx[b]
        y[row] = acc
    return y


def test_emulated_qmv_symmetric_and_affine():
    rng = np.random.default_rng(3)
    for k, g in [(384, 128), (512, 64), (512, 256), (17408 // 34, 128)]:
        n = 5
        t = rng.integers(-1, 2, size=(n, k)).astype(np.int8)
        s = rng.random((n, k // g)).astype(np.float32)
        z = -rng.random((n, k // g)).astype(np.float32)
        c = pack.pack_trits(t, g)
        x = rng.standard_normal(k)
        ref = pack.dequantize_np(c, s, k, g) @ x
        assert np.allclose(emulate_qmv(x, c, s, None, k, g), ref, atol=1e-6)
        ref2 = pack.dequantize_np(c, s, k, g, biases=z) @ x
        assert np.allclose(emulate_qmv(x, c, s, z, k, g), ref2, atol=1e-6)


def emulate_to_q2(codes, k, g):
    """Mirrors _TO_Q2: T5 codes -> MLX 2-bit uint32 words."""
    n = codes.shape[0]
    b_ = pack.group_bytes(g)
    out = np.zeros((n, k // 16), np.uint32)
    p3 = [1, 3, 9, 27, 81]
    for row in range(n):
        for w in range(k // 16):
            t0 = w * 16
            gg = t0 // g
            tg = t0 - gg * g
            v = 0
            for i in range(16):
                slot = tg + i
                q = int(codes[row, gg * b_ + slot // 5])
                d = (((q * p3[slot % 5]) & 255) * 3) >> 8
                v |= d << (2 * i)
            out[row, w] = v
    return out


def test_to_q2_matches_mlx_layout():
    rng = np.random.default_rng(5)
    for k, g in [(256, 128), (256, 64), (192, 32)]:
        t = rng.integers(-1, 2, size=(3, k)).astype(np.int8)
        c = pack.pack_trits(t, g)
        got = emulate_to_q2(c, k, g)
        codes = (t + 1).astype(np.uint32).reshape(3, k // 16, 16)
        want = (codes << (np.arange(16, dtype=np.uint32) * 2)).sum(2).astype(np.uint32)
        assert (got == want).all()


def test_emulated_qmv2_group_loop():
    """Mirrors _QMV2: per lane one group, all tokens, table digits."""
    rng = np.random.default_rng(6)
    tab = lut_table()
    for k, g, m in [(384, 128, 3), (512, 64, 1), (512, 256, 8)]:
        n = 4
        t = rng.integers(-1, 2, size=(n, k)).astype(np.int8)
        s = rng.random((n, k // g)).astype(np.float32)
        c = pack.pack_trits(t, g)
        x = rng.standard_normal((m, k))
        b_ = pack.group_bytes(g)
        y = np.zeros((m, n))
        for r in range(n):
            for gg in range(k // g):
                a = np.zeros(m)
                sx = np.zeros(m)
                for j in range(b_):
                    q = c[r, gg * b_ + j]
                    for n5 in range(5):
                        slot = 5 * j + n5
                        if slot < g:
                            a += tab[q, n5] * x[:, gg * g + slot]
                            sx += x[:, gg * g + slot]
                y[:, r] += s[r, gg] * a - s[r, gg] * sx
        ref = x @ pack.dequantize_np(c, s, k, g).T
        assert np.allclose(y, ref, atol=1e-6)


def test_xt_table_decode():
    """Mirrors _XT: v=(q*243)>>8, hi=(v*57)>>9, lo=v-9*hi; A/B tables."""
    d = np.array(np.meshgrid(*[range(3)] * 5, indexing="ij")).reshape(5, -1).T
    rng = np.random.default_rng(7)
    for q, dd in zip(pack.encode_digits(d), d):
        v = (int(q) * 243) >> 8
        hi = (v * 57) >> 9
        lo = v - 9 * hi
        assert v == int((dd * np.array([81, 27, 9, 3, 1])).sum())
        xs = rng.standard_normal(5)
        a = (hi // 9 - 1) * xs[0] + ((hi // 3) % 3 - 1) * xs[1] + (hi % 3 - 1) * xs[2]
        b = (lo // 3 - 1) * xs[3] + (lo % 3 - 1) * xs[4]
        assert abs(a + b - ((dd.astype(float) - 1) * xs).sum()) < 1e-9


def test_v7_byte_table_transcode_emulation():
    """Numpy emulation of kernels7.to_q2_tab (T5_D10 table + 64-bit shift buffer)."""
    from mlx_ternary_pack import kernels7

    d = kernels7._digits()
    t10 = np.zeros(256, np.uint64)
    for n in range(5):
        t10 |= d[:, n].astype(np.uint64) << np.uint64(2 * n)
    rng = np.random.default_rng(7)
    for n_rows, k, g in [(3, 256, 128), (2, 192, 64), (2, 512, 256), (2, 96, 32)]:
        t = rng.integers(-1, 2, size=(n_rows, k), dtype=np.int8)
        codes = pack.pack_trits(t, g)
        b = pack.group_bytes(g)
        out = np.zeros((n_rows, k // 16), np.uint32)
        for row in range(n_rows):
            for gi in range(k // g):
                acc, filled, wo = 0, 0, 0
                for j in range(b):
                    v = int(t10[codes[row, gi * b + j]])
                    nd = 5 if 5 * j + 5 <= g else g - 5 * j
                    if nd < 5:
                        v &= (1 << (2 * nd)) - 1
                    acc |= v << filled
                    filled += 2 * nd
                    if filled >= 32:
                        out[row, gi * (g // 16) + wo] = acc & 0xFFFFFFFF
                        wo += 1
                        acc >>= 32
                        filled -= 32
        ref = ((t + 1).astype(np.uint32).reshape(n_rows, -1, 16) << (np.arange(16, dtype=np.uint32) * 2)).sum(2)
        assert np.array_equal(out, ref.astype(np.uint32))


def test_v7_header_tables():
    from mlx_ternary_pack import kernels7

    h = kernels7._const_header()
    assert h.count("float4(") == 256
    d = kernels7._digits() - 1
    assert d.min() == -1 and d.max() == 1
