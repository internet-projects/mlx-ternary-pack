"""v7 experimental kernels (tr-07), from an outside review of the speed gap.

The review's model: stock 2-bit is bandwidth-bound, our kernels were
arithmetic-bound (about 18 ops per code byte against a budget of about 10).

  floor_read     read-only floor: same lane layout, XOR the code words.
  gt_table       pass 1: global activation table tab[p][q][m] indexed by the
                 raw stored byte q (no decode in the hot loop).
  gt_qmv         pass 2: lane = (row, k_lane), lanes own whole scale groups
                 (like stock qmv_wide), one table read + add per byte.
  gt27_*         same with a split table (27 + 9 entries per byte position).
  qg_qmv         v4-style byte kernel with a signed constant table and
                 group-aligned lanes (scale once per group).
  to_q2_tab      T5 -> MLX 2-bit transcode through a 256-entry byte table.

All kernels use the T5 layout from pack.py unchanged.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import pack

_cache: dict = {}
KL = 8  # lanes per row (stock qmv_wide uses 8)


def _digits():
    q = np.arange(256, dtype=np.uint8)
    return pack.decode_bytes(q).astype(np.int32)  # [256, 5] digits 0..2


def _const_header():
    d = _digits() - 1
    f4 = ", ".join(f"float4({a}.0f, {b}.0f, {c}.0f, {e}.0f)" for a, b, c, e, _ in d)
    f1 = ", ".join(f"{v[4]}.0f" for v in d)
    dd = _digits()
    t10 = []
    for row in dd:
        v = 0
        for n in range(5):
            v |= int(row[n]) << (2 * n)
        t10.append(str(v))
    return (
        "constant float4 T5_S4[256] = {" + f4 + "};\n"
        "constant float T5_S1[256] = {" + f1 + "};\n"
        "constant ushort T5_D10[256] = {" + ", ".join(t10) + "};\n"
    )


_HDR = None


def _hdr():
    global _HDR
    if _HDR is None:
        _HDR = _const_header()
    return _HDR


def _B(g):
    return (g + 4) // 5


# ---------------------------------------------------------------- floor
_FLOOR = """
  const uint lane = thread_index_in_simdgroup;
  const uint kl = lane % KLN, sr = lane / KLN;
  const uint out_row = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * (32 / KLN) + sr;
  const uint row = min(out_row, uint(N - 1));
  const device uchar* cr = codes + row * RB;
  uint acc = 0;
  for (uint g = kl; g < NG; g += KLN) {
    if (B % 2 == 0) {
      const device ushort* c2 = (const device ushort*)(cr + g * B);
      #pragma unroll
      for (int i = 0; i < B / 2; i++) acc ^= uint(c2[i]) * uint(i + 1);
    } else {
      #pragma unroll
      for (int i = 0; i < B; i++) acc ^= uint(cr[g * B + i]) * uint(i + 1);
    }
  }
  acc ^= simd_shuffle_down(acc, 4);
  acc ^= simd_shuffle_down(acc, 2);
  acc ^= simd_shuffle_down(acc, 1);
  if (kl == 0 && out_row < N) y[out_row] = float(acc);
"""


def _grid_rows(n, sgs):
    rows_per_tg = sgs * (32 // KL)
    return (((n + rows_per_tg - 1) // rows_per_tg) * 32 * sgs, 1, 1), (32 * sgs, 1, 1)


def floor_read(codes, k, group_size, simdgroups=2):
    key = ("floor",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_floor", input_names=["codes"], output_names=["y"], source=_FLOOR
        )
    n = codes.shape[0]
    grid, tg = _grid_rows(n, simdgroups)
    (y,) = _cache[key](
        inputs=[codes],
        template=[
            ("B", _B(group_size)),
            ("N", n),
            ("NG", k // group_size),
            ("RB", codes.shape[1]),
            ("KLN", KL),
            ("SGS", simdgroups),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
    )
    return y


# ------------------------------------------------------- global table (gt)
_GT_TABLE = """
  // one thread per (byte position p, stored byte q)
  const uint gid = thread_position_in_grid.x;
  if (gid >= NB * 256) return;
  const uint p = gid >> 8;
  const uint q = gid & 255u;
  const uint g = p / B;
  const uint j = p - g * B;
  float d[5];
  uint t = q;
  #pragma unroll
  for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = float(u >> 8) - 1.0f; t = u & 255u; }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < 5; n++) {
      uint slot = 5 * j + n;
      if (slot < G) acc += d[n] * float(x[m * K + g * G + slot]);
    }
    tab[gid * MT + m] = static_cast<TT>(acc);
  }
"""


def gt_table(x, k, group_size, table_dtype=mx.float16):
    """tab[(p*256 + q)*M + m] = sum_n (digit_n(q) - 1) * x[m, g*G + 5j + n]."""
    m = x.shape[0]
    b = _B(group_size)
    nb = (k // group_size) * b
    key = ("gtt",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_gt_table", input_names=["x"], output_names=["tab"], source=_GT_TABLE
        )
    total = nb * 256
    (tab,) = _cache[key](
        inputs=[x],
        template=[("TT", table_dtype), ("G", group_size), ("B", b), ("K", k), ("NB", nb), ("MT", m)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(total * m,)],
        output_dtypes=[table_dtype],
    )
    return tab


_GT_QMV = """
  const uint lane = thread_index_in_simdgroup;
  const uint kl = lane % KLN, sr = lane / KLN;
  const uint out_row = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * (32 / KLN) + sr;
  const uint row = min(out_row, uint(N - 1));
  const device uchar* cr = codes + row * RB;
  float res[MT];
  #pragma unroll
  for (int m = 0; m < MT; m++) res[m] = 0.0f;
  for (uint g = kl; g < NG; g += KLN) {
    float a[MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) a[m] = 0.0f;
    const device TT* tp = tab + g * (B * 256 * MT);
    if (B % 2 == 0) {
      const device ushort* c2 = (const device ushort*)(cr + g * B);
      #pragma unroll
      for (int i = 0; i < B / 2; i++) {
        const uint w = c2[i];
        const device TT* t0 = tp + ((2 * i) * 256 + (w & 255u)) * MT;
        const device TT* t1 = tp + ((2 * i + 1) * 256 + (w >> 8)) * MT;
        #pragma unroll
        for (int m = 0; m < MT; m++) a[m] += float(t0[m]) + float(t1[m]);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < B; i++) {
        const device TT* t0 = tp + (i * 256 + uint(cr[g * B + i])) * MT;
        #pragma unroll
        for (int m = 0; m < MT; m++) a[m] += float(t0[m]);
      }
    }
    const float s = float(scales[row * NG + g]);
    #pragma unroll
    for (int m = 0; m < MT; m++) res[m] += s * a[m];
    {AFFINE}
  }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float v = res[m];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (kl == 0 && out_row < N) y[m * N + out_row] = static_cast<T>(v);
  }
"""
_AFF = """
    #pragma unroll
    for (int m = 0; m < MT; m++) res[m] += (s + float(biases[row * NG + g])) * sx[m * NG + g];
"""


def _group_sums(x, group_size):
    m, k = x.shape
    return x.astype(mx.float32).reshape(m, k // group_size, group_size).sum(-1).reshape(-1)


def gt_qmv(x, codes, scales, biases, k, group_size, tab=None, table_dtype=mx.float16, simdgroups=2):
    m = x.shape[0]
    n = codes.shape[0]
    if tab is None:
        tab = gt_table(x, k, group_size, table_dtype)
    aff = biases is not None
    key = ("gtq", aff)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_gt_qmv{'_b' if aff else ''}",
            input_names=["tab", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            source=_GT_QMV.replace("{AFFINE}", _AFF if aff else ""),
        )
    inputs = [tab, codes, scales] + ([biases, _group_sums(x, group_size)] if aff else [])
    grid, tg = _grid_rows(n, simdgroups)
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("TT", tab.dtype),
            ("B", _B(group_size)),
            ("N", n),
            ("NG", k // group_size),
            ("RB", codes.shape[1]),
            ("MT", m),
            ("KLN", KL),
            ("SGS", simdgroups),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ------------------------------------------------- split table 27 + 9 (gt27)
_GT27_TABLE = """
  // one thread per (byte position p, entry e in 0..35): e<27 -> A[hi], else B[lo]
  const uint gid = thread_position_in_grid.x;
  if (gid >= NB * 36) return;
  const uint p = gid / 36;
  const uint e = gid - p * 36;
  const uint g = p / B;
  const uint j = p - g * B;
  float d[3];
  int n0, cnt;
  if (e < 27) { d[0] = float(e / 9) - 1.0f; d[1] = float((e / 3) % 3) - 1.0f; d[2] = float(e % 3) - 1.0f; n0 = 0; cnt = 3; }
  else { uint l = e - 27; d[0] = float(l / 3) - 1.0f; d[1] = float(l % 3) - 1.0f; d[2] = 0.0f; n0 = 3; cnt = 2; }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float acc = 0.0f;
    for (int i = 0; i < cnt; i++) {
      uint slot = 5 * j + n0 + i;
      if (slot < G) acc += d[i] * float(x[m * K + g * G + slot]);
    }
    if (e < 27) ta[(p * 27 + e) * MT + m] = static_cast<TT>(acc);
    else tb[(p * 9 + (e - 27)) * MT + m] = static_cast<TT>(acc);
  }
"""

_GT27_QMV = """
  const uint lane = thread_index_in_simdgroup;
  const uint kl = lane % KLN, sr = lane / KLN;
  const uint out_row = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * (32 / KLN) + sr;
  const uint row = min(out_row, uint(N - 1));
  const device uchar* cr = codes + row * RB;
  float res[MT];
  #pragma unroll
  for (int m = 0; m < MT; m++) res[m] = 0.0f;
  for (uint g = kl; g < NG; g += KLN) {
    float a[MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) a[m] = 0.0f;
    const uint p0 = g * B;
    #pragma unroll
    for (int i = 0; i < B; i++) {
      const uint q = cr[p0 + i];
      const uint v = (q * 243u) >> 8;
      const uint hi = (v * 57u) >> 9;
      const uint lo = v - 9u * hi;
      const device TT* pa = ta + ((p0 + i) * 27 + hi) * MT;
      const device TT* pb = tb + ((p0 + i) * 9 + lo) * MT;
      #pragma unroll
      for (int m = 0; m < MT; m++) a[m] += float(pa[m]) + float(pb[m]);
    }
    const float s = float(scales[row * NG + g]);
    #pragma unroll
    for (int m = 0; m < MT; m++) res[m] += s * a[m];
    {AFFINE}
  }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float v = res[m];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (kl == 0 && out_row < N) y[m * N + out_row] = static_cast<T>(v);
  }
"""


def gt27_tables(x, k, group_size, table_dtype=mx.float16):
    m = x.shape[0]
    b = _B(group_size)
    nb = (k // group_size) * b
    key = ("gt27t",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_gt27_table", input_names=["x"], output_names=["ta", "tb"], source=_GT27_TABLE
        )
    total = nb * 36
    ta, tb = _cache[key](
        inputs=[x],
        template=[("TT", table_dtype), ("G", group_size), ("B", b), ("K", k), ("NB", nb), ("MT", m)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * 27 * m,), (nb * 9 * m,)],
        output_dtypes=[table_dtype, table_dtype],
    )
    return ta, tb


def gt27_qmv(x, codes, scales, biases, k, group_size, tabs=None, table_dtype=mx.float16, simdgroups=2):
    m = x.shape[0]
    n = codes.shape[0]
    ta, tb = tabs if tabs is not None else gt27_tables(x, k, group_size, table_dtype)
    aff = biases is not None
    key = ("gt27q", aff)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_gt27_qmv{'_b' if aff else ''}",
            input_names=["ta", "tb", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            source=_GT27_QMV.replace("{AFFINE}", _AFF if aff else ""),
        )
    inputs = [ta, tb, codes, scales] + ([biases, _group_sums(x, group_size)] if aff else [])
    grid, tg = _grid_rows(n, simdgroups)
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("TT", ta.dtype),
            ("B", _B(group_size)),
            ("N", n),
            ("NG", k // group_size),
            ("RB", codes.shape[1]),
            ("MT", m),
            ("KLN", KL),
            ("SGS", simdgroups),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ------------------------- signed constant table, group-aligned lanes (qg)
_QG = """
  // lane = (row set, k_lane); each lane owns R rows and walks whole groups.
  const uint lane = thread_index_in_simdgroup;
  const uint kl = lane % KLN, sr = lane / KLN;
  const uint set = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * (32 / KLN) + sr;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(set * R + r, uint(N - 1));
  float res[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) res[r][m] = 0.0f;
  for (uint g = kl; g < NG; g += KLN) {
    float a[R][MT];
    #pragma unroll
    for (int r = 0; r < R; r++)
      #pragma unroll
      for (int m = 0; m < MT; m++) a[r][m] = 0.0f;
    for (int j = 0; j < B; j++) {
      float4 x4[MT];
      float x1[MT];
      #pragma unroll
      for (int m = 0; m < MT; m++) {
        const device T* xp = x + m * K + g * G + 5 * j;
        if (5 * j + 5 <= G) {
          x4[m] = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
          x1[m] = float(xp[4]);
        } else {
          float v[5];
          #pragma unroll
          for (int n = 0; n < 5; n++) v[n] = (5 * j + n < G) ? float(xp[n]) : 0.0f;
          x4[m] = float4(v[0], v[1], v[2], v[3]);
          x1[m] = v[4];
        }
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint q = codes[rows[r] * RB + g * B + j];
        const float4 w4 = T5_S4[q];
        const float w1 = T5_S1[q];
        #pragma unroll
        for (int m = 0; m < MT; m++) a[r][m] += dot(w4, x4[m]) + w1 * x1[m];
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float s = float(scales[rows[r] * NG + g]);
      #pragma unroll
      for (int m = 0; m < MT; m++) res[r][m] += s * a[r][m];
      {AFFINE}
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = res[r][m];
      v += simd_shuffle_down(v, 4);
      v += simd_shuffle_down(v, 2);
      v += simd_shuffle_down(v, 1);
      if (kl == 0 && set * R + r < N) y[m * N + set * R + r] = static_cast<T>(v);
    }
"""
_QG_AFF = """
      #pragma unroll
      for (int m = 0; m < MT; m++) res[r][m] += (s + float(biases[rows[r] * NG + g])) * sx[m * NG + g];
"""


def qg_qmv(x, codes, scales, biases, k, group_size, rows=2, simdgroups=2):
    m = x.shape[0]
    n = codes.shape[0]
    aff = biases is not None
    key = ("qg", aff)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_qg{'_b' if aff else ''}",
            input_names=["x", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            header=_hdr(),
            source=_QG.replace("{AFFINE}", _QG_AFF if aff else ""),
        )
    inputs = [x, codes, scales] + ([biases, _group_sums(x, group_size)] if aff else [])
    sets = (n + rows - 1) // rows
    grid, tg = _grid_rows(sets, simdgroups)
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("B", _B(group_size)),
            ("K", k),
            ("N", n),
            ("NG", k // group_size),
            ("RB", codes.shape[1]),
            ("R", rows),
            ("MT", m),
            ("KLN", KL),
            ("SGS", simdgroups),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ------------------------------------------------ transcode via byte table
_TO_Q2T = """
  const uint gid = thread_position_in_grid.x;
  const uint row = gid / NG;
  if (row >= N) return;
  const uint g = gid - row * NG;
  const device uchar* cr = codes + row * RB + g * B;
  device uint* out = wq + row * (K / 16) + g * (G / 16);
  ulong acc = 0;
  uint filled = 0;
  uint wo = 0;
  #pragma unroll
  for (int j = 0; j < B; j++) {
    uint v = T5_D10[cr[j]];
    const uint nd = (5 * j + 5 <= G) ? 5u : uint(G - 5 * j);
    if (nd < 5) v &= (1u << (2 * nd)) - 1u;
    acc |= ulong(v) << filled;
    filled += 2 * nd;
    if (filled >= 32) { out[wo++] = uint(acc); acc >>= 32; filled -= 32; }
  }
"""


def to_q2_tab(codes, k, group_size):
    if group_size % 16:
        raise ValueError("group_size must be a multiple of 16")
    key = ("toq2t",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_to_q2_tab",
            input_names=["codes"],
            output_names=["wq"],
            header=_hdr(),
            source=_TO_Q2T,
        )
    n = codes.shape[0]
    ng = k // group_size
    total = n * ng
    (wq,) = _cache[key](
        inputs=[codes],
        template=[("G", group_size), ("B", _B(group_size)), ("K", k), ("N", n), ("NG", ng), ("RB", codes.shape[1])],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k // 16)],
        output_dtypes=[mx.uint32],
    )
    return wq


def qmm_via_q2_tab(x, codes, scales, biases, k, group_size):
    wq = to_q2_tab(codes, k, group_size)
    s = scales.astype(x.dtype)
    z = biases.astype(x.dtype) if biases is not None else -s
    return mx.quantized_matmul(x, wq, s, z, transpose=True, group_size=group_size, bits=2)


# ------------------------- v8: merged split table [p][36][m], ushort loads
_GT27M_TABLE = """
  const uint gid = thread_position_in_grid.x;
  if (gid >= NB * 36) return;
  const uint p = gid / 36;
  const uint e = gid - p * 36;
  const uint g = p / B;
  const uint j = p - g * B;
  float d[3];
  int n0, cnt;
  if (e < 27) { d[0] = float(e / 9) - 1.0f; d[1] = float((e / 3) % 3) - 1.0f; d[2] = float(e % 3) - 1.0f; n0 = 0; cnt = 3; }
  else { uint l = e - 27; d[0] = float(l / 3) - 1.0f; d[1] = float(l % 3) - 1.0f; d[2] = 0.0f; n0 = 3; cnt = 2; }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float acc = 0.0f;
    for (int i = 0; i < cnt; i++) {
      uint slot = 5 * j + n0 + i;
      if (slot < G) acc += d[i] * float(x[m * K + g * G + slot]);
    }
    tab[gid * MT + m] = static_cast<TT>(acc);
  }
"""

_GT27M_QMV = """
  const uint lane = thread_index_in_simdgroup;
  const uint kl = lane % KLN, sr = lane / KLN;
  const uint out_row = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * (32 / KLN) + sr;
  const uint row = min(out_row, uint(N - 1));
  const device uchar* cr = codes + row * RB;
  float res[MT];
  #pragma unroll
  for (int m = 0; m < MT; m++) res[m] = 0.0f;
  for (uint g = kl; g < NG; g += KLN) {
    float a[MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) a[m] = 0.0f;
    const device TT* tp = tab + g * (B * 36 * MT);
    if (B % 2 == 0) {
      const device ushort* c2 = (const device ushort*)(cr + g * B);
      #pragma unroll
      for (int i = 0; i < B / 2; i++) {
        const uint w = c2[i];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint q = (w >> (8 * h)) & 255u;
          const uint v = (q * 243u) >> 8;
          const uint hi = (v * 57u) >> 9;
          const uint lo = v - 9u * hi;
          const device TT* pp = tp + (2 * i + h) * (36 * MT);
          #pragma unroll
          for (int m = 0; m < MT; m++) a[m] += float(pp[hi * MT + m]) + float(pp[(27 + lo) * MT + m]);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < B; i++) {
        const uint q = cr[g * B + i];
        const uint v = (q * 243u) >> 8;
        const uint hi = (v * 57u) >> 9;
        const uint lo = v - 9u * hi;
        const device TT* pp = tp + i * (36 * MT);
        #pragma unroll
        for (int m = 0; m < MT; m++) a[m] += float(pp[hi * MT + m]) + float(pp[(27 + lo) * MT + m]);
      }
    }
    const float s = float(scales[row * NG + g]);
    #pragma unroll
    for (int m = 0; m < MT; m++) res[m] += s * a[m];
    {AFFINE}
  }
  #pragma unroll
  for (int m = 0; m < MT; m++) {
    float v = res[m];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (kl == 0 && out_row < N) y[m * N + out_row] = static_cast<T>(v);
  }
"""


def gt27m_table(x, k, group_size, table_dtype=mx.float16):
    m = x.shape[0]
    b = _B(group_size)
    nb = (k // group_size) * b
    key = ("gt27mt",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_gt27m_table", input_names=["x"], output_names=["tab"], source=_GT27M_TABLE
        )
    total = nb * 36
    (tab,) = _cache[key](
        inputs=[x],
        template=[("TT", table_dtype), ("G", group_size), ("B", b), ("K", k), ("NB", nb), ("MT", m)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(total * m,)],
        output_dtypes=[table_dtype],
    )
    return tab


def gt27m_qmv(x, codes, scales, biases, k, group_size, tab=None, table_dtype=mx.float16, simdgroups=2):
    m = x.shape[0]
    n = codes.shape[0]
    if tab is None:
        tab = gt27m_table(x, k, group_size, table_dtype)
    aff = biases is not None
    key = ("gt27mq", aff, simdgroups)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_gt27m_qmv{'_b' if aff else ''}",
            input_names=["tab", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            source=_GT27M_QMV.replace("{AFFINE}", _AFF if aff else ""),
        )
    inputs = [tab, codes, scales] + ([biases, _group_sums(x, group_size)] if aff else [])
    grid, tg = _grid_rows(n, simdgroups)
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("TT", tab.dtype),
            ("B", _B(group_size)),
            ("N", n),
            ("NG", k // group_size),
            ("RB", codes.shape[1]),
            ("MT", m),
            ("KLN", KL),
            ("SGS", simdgroups),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ------------------------------------------ planar layout ("p5") qmv, 1..4 tokens
_P5 = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + sg) * R;
  threadgroup float4 lut4[256];
  threadgroup float lut1[256];
  {
    uint tid = thread_position_in_threadgroup.x;
    for (uint i = tid; i < 256; i += SGS * 32) {
      uint t = i;
      float d[5];
      for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = float(u >> 8) - 1.0f; t = u & 255u; }
      lut4[i] = float4(d[0], d[1], d[2], d[3]);
      lut1[i] = d[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row0 >= N) return;
  constexpr uint WB = BB / 4;
  constexpr uint NWB = NG * WB;
  const device uint* cw = (const device uint*)codes;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(row0 + r, uint(N - 1));
  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;

  for (uint wi = lane; wi < NWB; wi += 32) {
    const uint g = wi / WB;
    const uint j0 = (wi - g * WB) * 4;
    float4 xp[MT][5];
    #pragma unroll
    for (int m = 0; m < MT; m++)
      #pragma unroll
      for (int n = 0; n < 5; n++) {
        const device T* xs = x + m * K + g * G + j0 + n * BB;
        xp[m][n] = float4(float(xs[0]), float(xs[1]), float(xs[2]), float(xs[3]));
      }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const uint word = cw[rows[r] * RBW + wi];
      const float s = float(scales[rows[r] * NG + g]);
      #pragma unroll
      for (int m = 0; m < MT; m++) {
        float a = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
          const uint q = (word >> (8 * b)) & 255u;
          const float4 w4 = lut4[q];
          const float w1 = lut1[q];
          a += w4.x * xp[m][0][b] + w4.y * xp[m][1][b] + w4.z * xp[m][2][b] + w4.w * xp[m][3][b] + w1 * xp[m][4][b];
        }
        acc[r][m] += s * a;
      }
    }
  }
  const device uchar* cb = codes;
  for (uint ti = lane; ti < NG * BT; ti += 32) {
    const uint g = ti / BT;
    const uint i = ti - g * BT;
    const uint base = 5 * BB + 5 * i;
    float xv[MT][5];
    #pragma unroll
    for (int m = 0; m < MT; m++)
      #pragma unroll
      for (int n = 0; n < 5; n++) xv[m][n] = (base + n < G) ? float(x[m * K + g * G + base + n]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const uint q = cb[rows[r] * (RBW * 4) + NG * BB + ti];
      const float4 w4 = lut4[q];
      const float w1 = lut1[q];
      const float s = float(scales[rows[r] * NG + g]);
      #pragma unroll
      for (int m = 0; m < MT; m++) {
        acc[r][m] += s * (w4.x * xv[m][0] + w4.y * xv[m][1] + w4.z * xv[m][2] + w4.w * xv[m][3] + w1 * xv[m][4]);
        {AFFINE}
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = simd_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N) y[m * N + row0 + r] = static_cast<T>(v);
    }
"""
_P5_AFF = "if (i == 0) acc[r][m] += (s + float(biases[rows[r] * NG + g])) * sx[m * NG + g];"


def p5_qmv(x, codes, scales, biases, k, group_size, rows=8, simdgroups=2):
    """Planar-layout (planar.pack_trits) product for 1..4 tokens."""
    from .planar import body_tail

    m = x.shape[0]
    n = codes.shape[0]
    bb, bt = body_tail(group_size)
    aff = biases is not None
    key = ("p5", aff)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_p5{'_b' if aff else ''}",
            input_names=["x", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            source=_P5.replace("{AFFINE}", _P5_AFF if aff else ""),
        )
    inputs = [x, codes, scales] + ([biases, _group_sums(x, group_size)] if aff else [])
    per_tg = simdgroups * rows
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("BB", bb),
            ("BT", bt),
            ("K", k),
            ("N", n),
            ("NG", k // group_size),
            ("RBW", codes.shape[1] // 4),
            ("R", rows),
            ("SGS", simdgroups),
            ("MT", m),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ----------------- v4 qmv_bytes with a signed table and no zero-point term (symmetric)
def _qbs_source():
    from .kernels import _QMVB

    src = _QMVB
    reps = [
        ("d[n] = float(u >> 8); t = u & 255u; }", "d[n] = float(u >> 8) - 1.0f; t = u & 255u; }"),
        ("      float sx[MT];\n", ""),
        ("        sx[m] = v[0] + v[1] + v[2] + v[3] + v[4];\n", ""),
        ("        float z = {ZERO};\n", ""),
        ("acc[r][m] += s * (dot(w4, x4[m]) + w1 * x1[m]) + z * sx[m];", "acc[r][m] += s * (dot(w4, x4[m]) + w1 * x1[m]);"),
    ]
    for a, b in reps:
        if a not in src:
            raise RuntimeError(f"qbs: pattern not found: {a!r}")
        src = src.replace(a, b)
    return src


def qbs_qmv(x, codes, scales, k, group_size, rows=8, simdgroups=2):
    """Symmetric-only A/B of kernels.qmv_bytes: digits stored as -1/0/+1."""
    n = codes.shape[0]
    m = x.shape[0]
    key = ("qbs",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_qbs", input_names=["x", "codes", "scales"], output_names=["y"], source=_qbs_source()
        )
    per_tg = simdgroups * rows
    (y,) = _cache[key](
        inputs=[x, codes, scales],
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("B", (group_size + 4) // 5),
            ("K", k),
            ("N", n),
            ("NG", k // group_size),
            ("RBW", codes.shape[1] // 4),
            ("R", rows),
            ("SGS", simdgroups),
            ("MT", m),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# ------------------------------------------ planar layout -> MLX 2-bit transcode
_P5_TO_Q2 = """
  const uint gid = thread_position_in_grid.x;
  const uint row = gid / NG;
  if (row >= N) return;
  const uint g = gid - row * NG;
  const device uchar* body = codes + row * RB + g * BB;
  const device uchar* tail = codes + row * RB + NG * BB + g * BT;
  device uint* out = wq + row * (K / 16) + g * (G / 16);
  uchar dg[G];
  #pragma unroll
  for (int j = 0; j < BB; j++) {
    const uint v = T5_D10[body[j]];
    #pragma unroll
    for (int n = 0; n < 5; n++) dg[j + n * BB] = uchar((v >> (2 * n)) & 3u);
  }
  #pragma unroll
  for (int i = 0; i < BT; i++) {
    const uint v = T5_D10[tail[i]];
    #pragma unroll
    for (int n = 0; n < 5; n++) {
      const int p = 5 * BB + 5 * i + n;
      if (p < G) dg[p] = uchar((v >> (2 * n)) & 3u);
    }
  }
  #pragma unroll
  for (int w = 0; w < G / 16; w++) {
    uint acc = 0;
    #pragma unroll
    for (int b = 0; b < 16; b++) acc |= uint(dg[16 * w + b]) << (2 * b);
    out[w] = acc;
  }
"""


def p5_to_q2(codes, k, group_size):
    from .planar import body_tail

    if group_size % 16:
        raise ValueError("group_size must be a multiple of 16")
    bb, bt = body_tail(group_size)
    key = ("p5toq2",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_p5_to_q2", input_names=["codes"], output_names=["wq"], header=_hdr(), source=_P5_TO_Q2
        )
    n = codes.shape[0]
    ng = k // group_size
    total = n * ng
    (wq,) = _cache[key](
        inputs=[codes],
        template=[("G", group_size), ("BB", bb), ("BT", bt), ("K", k), ("N", n), ("NG", ng), ("RB", codes.shape[1])],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k // 16)],
        output_dtypes=[mx.uint32],
    )
    return wq


def p5_qmm_via_q2(x, codes, scales, biases, k, group_size):
    wq = p5_to_q2(codes, k, group_size)
    s = scales.astype(x.dtype)
    z = biases.astype(x.dtype) if biases is not None else -s
    return mx.quantized_matmul(x, wq, s, z, transpose=True, group_size=group_size, bits=2)
