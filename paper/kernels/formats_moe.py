"""Zero-aware (presence bitmap + compacted signs) expert layers for MLX, and a GPU converter.

y[p] = W[rhs[p]] @ x[lhs[p]] for P (token, expert) pairs in one dispatch. The layout
is that of formats.py with the rows of all experts numbered through: row = expert * N + n.
UB weights go to one SIMD lane: 32 for wide matrices, 16 when a row has fewer than 1,024.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from formats import _TGLUT

_GATHER = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint slot = threadgroup_position_in_grid.y;
  const uint first = (threadgroup_position_in_grid.x * SGS + sg) * R * BL;
{TGLUT}
  if (first >= N) return;
  constexpr uint NU = K / UB;
  constexpr uint NQ = UB / 4;
  const uint e0 = pairs[2 * slot + 1] * N;
  const device T* xs = x + size_t(pairs[2 * slot]) * K;
  for (uint row0 = first; row0 < min(first + uint(R * BL), uint(N)); row0 += R) {
    uint rows[R], base[R];
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
      rows[r] = e0 + min(row0 + r, uint(N - 1));
      base[r] = start[rows[r]];
      acc[r] = 0.0f;
    }
    for (uint u0 = 0; u0 < NU; u0 += 32) {
      const uint ui = u0 + lane;
      const bool on = ui < NU;
      uint p[R], rank[R];
      #pragma unroll
      for (int r = 0; r < R; r++) {
        uint w = on ? pres[size_t(rows[r]) * (K / 32) + ui * UB / 32] : 0u;
        if (UB == 16) w = (w >> (16u * (ui & 1u))) & 0xffffu;
        p[r] = w;
        const uint c = popcount(w);
        rank[r] = simd_prefix_exclusive_sum(c);
        if (u0 > 0) rank[r] += uint(done[r]);
        done[r] = ushort((u0 > 0 ? uint(done[r]) : 0u) + simd_sum(c));
      }
      if (!on) continue;
      float4 xv[NQ];
      #pragma unroll
      for (uint q = 0; q < NQ; q++) xv[q] = float4(*((const device vec<T, 4>*)(xs + ui * UB + 4 * q)));
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint a = base[r] + (rank[r] >> 5), sh = rank[r] & 31u;
        uint s = (signs[a] >> sh) | (sh ? signs[a + 1] << (32u - sh) : 0u);
        uint pw = p[r];
        float t = 0.0f;
        #pragma unroll
        for (uint q = 0; q < NQ; q++) {
          const uint nib = pw & 15u;
          t += dot(lut[nib | ((s & 15u) << 4)], xv[q]);
          s >>= popcount(nib);
          pw >>= 4;
        }
        acc[r] += {GSCALE}t;
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float v = simd_sum(acc[r]){RSCALE};
      if (lane == 0 && row0 + r < N) y[size_t(slot) * N + row0 + r] = static_cast<T>(v);
    }
  }
"""
# one thread per row: packs the signs of the non-zero weights, first weight in the lowest bit
_COMPACT = """
  const uint row = thread_position_in_grid.x;
  const device uint* p = pres + size_t(row) * NW;
  const device uint* n = neg + size_t(row) * NW;
  device uint* out = signs + start[row];
  ulong buf = 0;
  uint have = 0;
  for (uint w = 0; w < NW; w++) {
    uint pw = p[w], nw = n[w];
    while (pw) {
      const uint i = ctz(pw);
      buf |= ulong((nw >> i) & 1u) << have;
      have++;
      pw &= pw - 1;
    }
    if (have >= 32) { *out++ = uint(buf); buf >>= 32; have -= 32; }
  }
  if (have) *out = uint(buf);
"""
_cache = {}


def source(row_scale):
    return (_GATHER.replace("{TGLUT}", _TGLUT)
            .replace("    float acc[R];\n", "    float acc[R];\n    ushort done[R];\n")
            .replace("{GSCALE}", "" if row_scale else "float(scales[size_t(rows[r]) * NS + ui * UB / G]) * ")
            .replace("{RSCALE}", " * float(scales[rows[r]])" if row_scale else ""))


def _even_bits(v):
    """uint32 with bits only at even places -> those 16 bits, packed."""
    v = (v | (v >> 1)) & 0x33333333
    v = (v | (v >> 2)) & 0x0F0F0F0F
    v = (v | (v >> 4)) & 0x00FF00FF
    return (v | (v >> 8)) & 0x0000FFFF


def _popcount(v):
    v = v - ((v >> 1) & 0x55555555)
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
    return (((v + (v >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


def from_q2_words(w):
    """MLX 2-bit words [rows, K/16] with codes 0, 1, 2 -> presence [rows, K/32], signs, start."""
    r, nw = w.shape[0], w.shape[1] // 2
    zero = _even_bits(w & 0x55555555)  # code 1
    neg = _even_bits(~(w | (w >> 1)) & 0x55555555)  # code 0
    pres = zero ^ 0xFFFF
    join = lambda v: v[:, 0::2] | (v[:, 1::2] << 16)
    pres, neg = mx.contiguous(join(pres)), mx.contiguous(join(neg))
    words = (_popcount(pres).sum(axis=1).astype(mx.int64) + 31) // 32
    end = mx.cumsum(words)
    total = int(end[-1].item())
    start = (end - words).astype(mx.uint32)
    if "compact" not in _cache:
        _cache["compact"] = mx.fast.metal_kernel(name="tf_compact", input_names=["pres", "neg", "start"],
                                                 output_names=["signs"], source=_COMPACT)
    (signs,) = _cache["compact"](inputs=[pres, neg, start], template=[("NW", nw)], grid=(r, 1, 1), threadgroup=(min(r, 256), 1, 1),
                                 output_shapes=[(total + 1,)], output_dtypes=[mx.uint32], init_value=0)
    mx.eval(pres, signs, start)
    return pres, signs, start


def gather(x, pres, signs, start, scales, lhs, rhs, n, k, g, rows=4, simdgroups=2, blocks=1):
    """x [M, K]; scales [E, N, K/G] or [E, N, 1]; lhs, rhs uint32 [P] -> y [P, N]."""
    ns = scales.shape[-1]
    row_scale = ns == 1 and k > g
    if row_scale not in _cache:
        _cache[row_scale] = mx.fast.metal_kernel(name=f"tf_bitcos_gather{'_rs' if row_scale else ''}",
                                                 input_names=["x", "pres", "signs", "start", "scales", "pairs"],
                                                 output_names=["y"], source=source(row_scale))
    p = rhs.shape[0]
    pairs = mx.stack([lhs, rhs], axis=1).reshape(-1)
    if p < 4:
        pairs = mx.pad(pairs, (0, 8 - 2 * p))  # keeps the input in the same address space
    per = rows * simdgroups * blocks
    (y,) = _cache[row_scale](
        inputs=[x, pres, signs, start, scales, pairs],
        template=[("T", x.dtype), ("K", k), ("N", n), ("G", g), ("NS", ns), ("R", rows), ("BL", blocks), ("SGS", simdgroups),
                  ("UB", 32 if k >= 1024 else 16)],
        grid=(((n + per - 1) // per) * 32 * simdgroups, p, 1), threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(p, n)], output_dtypes=[x.dtype])
    return y


class BitcosSwitch(nn.Module):
    """Wraps a TritSwitchLinear: few pairs run zero-aware, many pairs run on the wrapped layer."""

    knobs = dict(rows=4, simdgroups=2, blocks=1)
    active = True

    def __init__(self, t):
        super().__init__()
        self._t = t
        w = t._q2_words()
        self._a = from_q2_words(w.reshape(-1, w.shape[-1]))

    def __call__(self, x, indices, sorted_indices=False):
        from mlx_ternary_pack import moe

        t = self._t
        batch = mx.broadcast_shapes(x.shape[:-2], indices.shape)
        if not self.active or x.shape[-2] != 1 or math.prod(batch) > moe.MOE_MAX_PAIRS:
            return t(x, indices, sorted_indices)
        xb = x.shape[:-2]
        lhs = mx.arange(math.prod(xb), dtype=mx.uint32).reshape(xb)
        y = gather(x.reshape(-1, t.input_dims), *self._a, t.tscales, mx.broadcast_to(lhs, batch).reshape(-1),
                   mx.broadcast_to(indices.astype(mx.uint32), batch).reshape(-1), t.output_dims, t.input_dims,
                   t.group_size, **self.knobs).reshape(*batch, 1, t.output_dims)
        return y + mx.expand_dims(t.bias[indices], -2) if "bias" in t else y

    @property
    def bits_per_weight(self):
        t = self._t
        return 8 * (sum(v.nbytes for v in self._a) + t.tscales.nbytes) / (t.input_dims * t.output_dims * t.num_experts)
