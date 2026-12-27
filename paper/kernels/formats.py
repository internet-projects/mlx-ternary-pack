"""Ternary weight formats on one Apple GPU: kernels that share one loop structure.

fp5     five trits per byte, planar layout of mlx-ternary-pack, digits computed in
        floating point (the method of PrismML's llama.cpp pull request 157)
bp2     presence bit + sign bit for every weight (2 bits, nothing to locate)
bitcos  presence bit for every weight + sign bit only for non-zero weights
        (2 - z bits; layout of arXiv:2609.16338, output-major here). The place of
        a word's signs is found with a SIMD-group prefix sum of population counts,
        so nothing is stored for it except one start offset per output row.
read    only reads the bytes of a format, almost no arithmetic: the memory floor

All product kernels: x [M, K], weights [N, K] in {-1, 0, 1}, one scale per group.
"""
from __future__ import annotations

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # encoding and source generation work without MLX
    mx = None

# ----------------------------------------------------------------- encoding


def bit_words(b):
    """bool [..., 32*w] -> uint32 [..., w], bit i = position i."""
    b = np.ascontiguousarray(b)
    by = np.packbits(b, axis=-1, bitorder="little")
    return by.view("<u4").reshape(*b.shape[:-1], b.shape[-1] // 32)


def encode_bitplanes(t):
    t = np.asarray(t)
    if t.shape[1] % 32:
        raise ValueError("inputs must be a multiple of 32")
    return bit_words(t != 0), bit_words(t < 0)


def encode_bitcos(t):
    """presence [N, K/32], signs [total words + 1], start [N] (word offset of each row)."""
    t = np.asarray(t)
    if t.shape[1] % 32:
        raise ValueError("inputs must be a multiple of 32")
    n = t.shape[0]
    pres = bit_words(t != 0)
    nnz = (t != 0).sum(1)
    words = (nnz + 31) // 32
    start = np.concatenate([[0], np.cumsum(words)])
    signs = np.zeros(int(start[-1]) + 1, np.uint32)  # one word of padding for the last window
    for r in range(n):
        s = t[r][t[r] != 0] < 0
        pad = np.zeros(int(words[r]) * 32, bool)
        pad[: s.size] = s
        if pad.size:
            signs[start[r] : start[r + 1]] = bit_words(pad)
    return pres, signs, start[:-1].astype(np.uint32)


def lut_table():
    """[256, 4] codes. Key = presence nibble | sign window << 4; signs are compacted."""
    out = np.zeros((256, 4), np.float32)
    for key in range(256):
        p, s, j = key & 15, key >> 4, 0
        for i in range(4):
            if p >> i & 1:
                out[key, i] = -1.0 if s >> j & 1 else 1.0
                j += 1
    return out


def _const(name, tab):
    rows = ",".join("float4(" + ",".join(f"{v:.1f}f" for v in r) + ")" for r in tab)
    return f"constant float4 {name}[256] = {{{rows}}};\n"


# ------------------------------------------------------------------ kernels

_HEAD = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + sg) * R;
{TGLUT}
  if (row0 >= N) return;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(row0 + r, uint(N - 1));
  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;
"""
_FOOT = """
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      const float v = simd_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N) y[m * N + row0 + r] = static_cast<T>(v);
    }
"""
_TGLUT = """
  threadgroup float4 lut[256];
  for (uint i = thread_position_in_threadgroup.x; i < 256; i += SGS * 32) {
    float4 c = float4(0.0f);
    uint s = i >> 4;
    for (int b = 0; b < 4; b++)
      if ((i >> b) & 1u) { c[b] = (s & 1u) ? -1.0f : 1.0f; s >>= 1; }
    lut[i] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
"""

# 32 consecutive weights per lane: one presence word per row, activations shared by R rows
_XV = """
    float4 xv[MT][8];
    #pragma unroll
    for (int m = 0; m < MT; m++)
      #pragma unroll
      for (int q = 0; q < 8; q++)
        xv[m][q] = float4(*((const device vec<T, 4>*)(x + m * K + wi * 32 + 4 * q)));
"""
_BITCOS = """
  uint base[R];
  #pragma unroll
  for (int r = 0; r < R; r++) base[r] = start[rows[r]] * 32;
  for (uint w0 = 0; w0 < NW; w0 += 32) {
    const uint wi = w0 + lane;
    const bool on = wi < NW;
    uint p[R], rank[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
      p[r] = on ? pres[rows[r] * NW + wi] : 0u;
      const uint c = popcount(p[r]);
      rank[r] = base[r] + simd_prefix_exclusive_sum(c);
      base[r] += simd_sum(c);
    }
    if (!on) continue;
{XV}
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const uint a = rank[r] >> 5, sh = rank[r] & 31u;
      const uint2 sw = uint2(signs[a], signs[a + 1]);
      uint s = (sw.x >> sh) | (sh ? sw.y << (32u - sh) : 0u);
      const float sc = float(scales[rows[r] * NG + wi / WG]);
      float t[MT];
      #pragma unroll
      for (int m = 0; m < MT; m++) t[m] = 0.0f;
      uint pw = p[r];
      #pragma unroll
      for (int q = 0; q < 8; q++) {
        const uint nib = pw & 15u;
        const float4 c = lut[nib | ((s & 15u) << 4)];
        #pragma unroll
        for (int m = 0; m < MT; m++) t[m] += dot(c, xv[m][q]);
        s >>= popcount(nib);
        pw >>= 4;
      }
      #pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] += sc * t[m];
    }
  }
"""
_BP2 = """
  for (uint wi = lane; wi < NW; wi += 32) {
{XV}
    #pragma unroll
    for (int r = 0; r < R; r++) {
      uint pw = pres[rows[r] * NW + wi];
      uint s = signs[rows[r] * NW + wi];
      const float sc = float(scales[rows[r] * NG + wi / WG]);
      float t[MT];
      #pragma unroll
      for (int m = 0; m < MT; m++) t[m] = 0.0f;
      #pragma unroll
      for (int q = 0; q < 8; q++) {
        const float4 c = select(float4(0.0f), select(float4(1.0f), float4(-1.0f), (uint4(s) & uint4(1, 2, 4, 8)) != 0u),
                                (uint4(pw) & uint4(1, 2, 4, 8)) != 0u);
        #pragma unroll
        for (int m = 0; m < MT; m++) t[m] += dot(c, xv[m][q]);
        s >>= 4;
        pw >>= 4;
      }
      #pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] += sc * t[m];
    }
  }
"""
# sum_n (digit_n - 1) x_n = sum_{k=1..4} g_k (x_{k-1} - 3 x_k) + g_5 x_4 - sum_n x_n,  g_k = floor(3^k q / 256)
_FP5 = """
  const device uint* cw = (const device uint*)codes;
  constexpr uint WB = BB / 4;
  for (uint wi = lane; wi < NG * WB; wi += 32) {
    const uint g = wi / WB;
    const uint jb = (wi - g * WB) * 4;
    float4 c[MT][5];
    float sx[MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      float4 v[5];
      #pragma unroll
      for (int n = 0; n < 5; n++) v[n] = float4(*((const device vec<T, 4>*)(x + m * K + g * G + jb + n * BB)));
      #pragma unroll
      for (int n = 0; n < 4; n++) c[m][n] = v[n] - 3.0f * v[n + 1];
      c[m][4] = v[4];
      sx[m] = dot(v[0] + v[1] + v[2] + v[3] + v[4], float4(1.0f));
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float4 u = float4(as_type<uchar4>(cw[rows[r] * RBW + wi])) * (1.0f / 256.0f);
      const float4 g1 = floor(3.0f * u), g2 = floor(9.0f * u), g3 = floor(27.0f * u), g4 = floor(81.0f * u), g5 = floor(243.0f * u);
      const float sc = float(scales[rows[r] * NG + g]);
      #pragma unroll
      for (int m = 0; m < MT; m++)
        acc[r][m] += sc * (dot(g1, c[m][0]) + dot(g2, c[m][1]) + dot(g3, c[m][2]) + dot(g4, c[m][3]) + dot(g5, c[m][4]) - sx[m]);
    }
  }
  for (uint ti = lane; ti < NG * BT; ti += 32) {
    const uint g = ti / BT;
    const uint p0 = 5 * BB + 5 * (ti - g * BT);
    float c[MT][5];
    float sx[MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      float v[5];
      #pragma unroll
      for (int n = 0; n < 5; n++) v[n] = (p0 + n < G) ? float(x[m * K + g * G + p0 + n]) : 0.0f;
      #pragma unroll
      for (int n = 0; n < 4; n++) c[m][n] = v[n] - 3.0f * v[n + 1];
      c[m][4] = v[4];
      sx[m] = v[0] + v[1] + v[2] + v[3] + v[4];
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float u = float(codes[rows[r] * (RBW * 4) + NG * BB + ti]) * (1.0f / 256.0f);
      const float sc = float(scales[rows[r] * NG + g]);
      #pragma unroll
      for (int m = 0; m < MT; m++)
        acc[r][m] += sc * (floor(3.0f * u) * c[m][0] + floor(9.0f * u) * c[m][1] + floor(27.0f * u) * c[m][2]
                           + floor(81.0f * u) * c[m][3] + floor(243.0f * u) * c[m][4] - sx[m]);
    }
  }
"""
# reads RBW words per row; the result depends on every word and on x, so nothing can be dropped
_READ = """
  for (uint wi = lane; wi < RBW; wi += 32) {
    const float xv = float(x[wi % K]);
    #pragma unroll
    for (int r = 0; r < R; r++) acc[r][0] += xv + float(codes[rows[r] * RBW + wi] & 1u);
  }
"""


def source(kind, lut="tg"):
    if kind == "bitcos":
        head = _HEAD.replace("{TGLUT}", _TGLUT if lut == "tg" else "#define lut BITCOS_LUT")
        return head + _BITCOS.replace("{XV}", _XV) + _FOOT
    body = {"bp2": _BP2.replace("{XV}", _XV), "fp5": _FP5, "read": _READ}[kind]
    return _HEAD.replace("{TGLUT}", "") + body + _FOOT


def header(kind, lut="tg"):
    return _const("BITCOS_LUT", lut_table()) if kind == "bitcos" and lut == "const" else ""


INPUTS = {
    "bitcos": ["x", "pres", "signs", "start", "scales"],
    "bp2": ["x", "pres", "signs", "scales"],
    "fp5": ["x", "codes", "scales"],
    "read": ["x", "codes"],
}
_cache = {}


def run(kind, x, arrays, n, k, g, rows=4, simdgroups=2, lut="tg", extra=()):
    """arrays: the inputs after x, in the order of INPUTS[kind]."""
    key = (kind, lut)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"tf_{kind}_{lut}", input_names=INPUTS[kind], output_names=["y"],
            header=header(kind, lut), source=source(kind, lut))
    per = rows * simdgroups
    tpl = [("T", x.dtype), ("K", k), ("N", n), ("NG", max(1, k // g)), ("R", rows), ("SGS", simdgroups), ("MT", x.shape[0])]
    tpl += [("NW", k // 32), ("WG", g // 32)] if kind in ("bitcos", "bp2") else []
    tpl += list(extra)
    (y,) = _cache[key](
        inputs=[x, *arrays], template=tpl,
        grid=(((n + per - 1) // per) * 32 * simdgroups, 1, 1), threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(x.shape[0], n)], output_dtypes=[x.dtype])
    return y


class Fmt:
    """One [n, k] ternary matrix in one format; __call__ is the product (up to a few tokens)."""

    def __init__(self, kind, t, scales, g=128, **knobs):
        self.kind, (self.n, self.k), self.g, self.knobs, self.extra = kind, t.shape, g, knobs, ()
        sc = scales if isinstance(scales, mx.array) else mx.array(scales)
        if kind == "bitcos":
            self.a = [mx.array(v) for v in encode_bitcos(t)] + [sc]
        elif kind == "bp2":
            self.a = [mx.array(v) for v in encode_bitplanes(t)] + [sc]
        elif kind == "fp5":
            from mlx_ternary_pack import planar

            c = planar.pack_trits(t, g)
            bb, bt = planar.body_tail(g)
            self.a = [mx.array(c), sc]
            self.extra = (("G", g), ("BB", bb), ("BT", bt), ("RBW", c.shape[1] // 4))
        else:
            raise ValueError(kind)

    def __call__(self, x):
        return run(self.kind, x, self.a, self.n, self.k, self.g, extra=self.extra, **self.knobs)

    @property
    def nbytes(self):
        return sum(v.nbytes for v in self.a)
