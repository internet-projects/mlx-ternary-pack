"""Gather kernel for packed mixture-of-experts layers (planar "p5" layout).

One dispatch runs P matrix-vector products, one per (token, expert) pair:
y[p] = W[rhs[p]] @ x[lhs[p]]. The arithmetic is that of kernels14.p5x_qmv for
one token. Knobs:

  rows (R)      output rows per simdgroup and pass
  simdgroups    simdgroups per threadgroup
  blocks (BL)   passes per simdgroup, so that the threadgroup's 256-entry digit
                table is built once for R * BL * simdgroups rows. Experts are
                narrow, so with one pass the table costs a visible share.
  lut           "tg" (table in threadgroup memory) or "const" (constant memory)

Scales are [experts, out, groups] or, for models with one scale per output
row, [experts, out, 1]; the row form multiplies once per row.
"""

from __future__ import annotations

import mlx.core as mx

from .kernels14 import _LUT_CONST, _LUT_TG
from .kernels7 import _hdr

_cache: dict = {}

_SRC = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint slot = threadgroup_position_in_grid.y;
  const uint first = (threadgroup_position_in_grid.x * SGS + sg) * R * BL;
{LUT}
  if (first >= N) return;
  constexpr uint WB = BB / 4;
  constexpr uint NWB = NG * WB;
  const size_t expert = pairs[2 * slot + 1];
  const device uint* cw = (const device uint*)codes + expert * (size_t(N) * RBW);
  const device uchar* cb = (const device uchar*)cw;
  const size_t sbase = expert * (size_t(N) * NS);
  const device T* xs0 = x + size_t(pairs[2 * slot]) * K;
  for (uint row0 = first; row0 < min(first + uint(R * BL), uint(N)); row0 += R) {
    uint rows[R];
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) { rows[r] = min(row0 + r, uint(N - 1)); acc[r] = 0.0f; }
    for (uint wi = lane; wi < NWB; wi += 32) {
      const uint g = wi / WB;
      const device T* xg = xs0 + g * G + (wi - g * WB) * 4;
      float4 xp[5];
      #pragma unroll
      for (int n = 0; n < 5; n++) {
        const device T* xs = xg + n * BB;
        xp[n] = float4(float(xs[0]), float(xs[1]), float(xs[2]), float(xs[3]));
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint word = cw[rows[r] * RBW + wi];
        float a = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
          const uint q = (word >> (8 * b)) & 255u;
          const float4 w4 = lut4[q];
          const float w1 = lut1[q];
          a += w4.x * xp[0][b] + w4.y * xp[1][b] + w4.z * xp[2][b] + w4.w * xp[3][b] + w1 * xp[4][b];
        }
        acc[r] += {GSCALE}a;
      }
    }
    for (uint ti = lane; ti < NG * BT; ti += 32) {
      const uint g = ti / BT;
      const uint base = 5 * BB + 5 * (ti - g * BT);
      float xv[5];
      #pragma unroll
      for (int n = 0; n < 5; n++) xv[n] = (base + n < G) ? float(xs0[g * G + base + n]) : 0.0f;
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint q = cb[rows[r] * (RBW * 4) + NG * BB + ti];
        const float4 w4 = lut4[q];
        const float w1 = lut1[q];
        acc[r] += {GSCALE}(w4.x * xv[0] + w4.y * xv[1] + w4.z * xv[2] + w4.w * xv[3] + w1 * xv[4]);
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float v = simd_sum(acc[r]){RSCALE};
      if (lane == 0 && row0 + r < N) y[size_t(slot) * N + row0 + r] = static_cast<T>(v);
    }
  }
"""


def source(lut="tg", row_scale=False):
    return (
        _SRC.replace("{LUT}", _LUT_CONST if lut == "const" else _LUT_TG)
        .replace("{GSCALE}", "" if row_scale else "float(scales[sbase + rows[r] * NG + g]) * ")
        .replace("{RSCALE}", " * float(scales[sbase + rows[r]])" if row_scale else "")
    )


def p5_gather_qmv(x, codes, scales, lhs, rhs, k, group_size, rows=4, simdgroups=2, blocks=4, lut="tg"):
    """x [M, K]; codes [E, N, row_bytes]; lhs, rhs uint32 [P] -> y [P, N]."""
    from .planar import body_tail

    _, n, rb = codes.shape
    ng = k // group_size
    ns = scales.shape[-1]
    if ns not in (1, ng):
        raise ValueError("scales must hold one value per group or per row")
    bb, bt = body_tail(group_size)
    row_scale = ns == 1 and ng > 1
    key = (lut, row_scale)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_p5_gather_{lut}{'_rs' if row_scale else ''}",
            input_names=["x", "codes", "scales", "pairs"],
            output_names=["y"],
            header=_hdr() if lut == "const" else "",
            source=source(lut, row_scale),
        )
    p = rhs.shape[0]
    pairs = mx.stack([lhs, rhs], axis=1).reshape(-1)
    if p < 4:
        # MLX puts inputs of fewer than 8 values in another address space, which
        # means another compile every time the size crosses that line.
        pairs = mx.pad(pairs, (0, 8 - 2 * p))
    per_tg = simdgroups * rows * blocks
    (y,) = _cache[key](
        inputs=[x, codes, scales, pairs],
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("BB", bb),
            ("BT", bt),
            ("K", k),
            ("N", n),
            ("NG", ng),
            ("NS", ns),
            ("RBW", rb // 4),
            ("R", rows),
            ("BL", blocks),
            ("SGS", simdgroups),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, p, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(p, n)],
        output_dtypes=[x.dtype],
    )
    return y
