"""Kernels of version 0.3: matrix-vector products for decoding.

Two weight layouts, one frame:

  q2    MLX's own 2-bit words (16 weights per uint32, codes 0, 1, 2 for -1, 0,
        +1) with one scale per group and no offsets. In a ternary layer the
        offset is always -scale, so reading it, as MLX's affine kernel must,
        only costs memory bandwidth. The words are those of
        mx.quantized_matmul, so prompts use MLX's kernels on the same array.
  fp5   the packed "p5" layout (5 weights per byte), with the digits computed
        in floating point instead of looked up in a table. The method is the
        one of PrismML's llama.cpp fork (pull request 157): with
        u = byte / 256 and g_k = floor(3^k u), digit k is g_k - 3 g_(k-1).

Each layout has a dense form, x [M, K] and one matrix, and a gather form for
mixture-of-experts layers: products of M rows of x with P experts, where
product p takes row p // (P / M). That covers both cases of an expert layer, a
token that goes to several experts and a row that goes to one.

Knobs: rows (R) output rows per simdgroup, simdgroups per threadgroup and, for
q2, chunk: weights one lane handles per step (8, 16 or 32). The chunk decides
how many activations are held at once, chunk * M values, so more tokens need a
smaller one: beyond about 64 values the GPU runs out of registers and the
kernel becomes many times slower.
"""

from __future__ import annotations

import mlx.core as mx

_cache: dict = {}

_FRAME = """
  const uint lane = thread_index_in_simdgroup;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * R;
  if (row0 >= N) return;
{BASE}
  uint rows[R];
  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++) {
    rows[r] = min(row0 + r, uint(N - 1));
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;
  }
{BODY}
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      const float v = simd_sum(acc[r][m]){RSCALE};
      if (lane == 0 && row0 + r < N) y[ybase + m * N + row0 + r] = static_cast<T>(v);
    }
"""
_BASE_DENSE = """
  const device T* xs = x;
  const device W* wt = weight;
  const device S* sc = scales;
  const size_t ybase = 0;
"""
_BASE_GATHER = """
  const uint slot = threadgroup_position_in_grid.y;
  const size_t expert = experts[slot];
  const device T* xs = x + size_t(slot / REP) * K;
  const device W* wt = weight + expert * (size_t(N) * WPR);
  const device S* sc = scales + expert * (size_t(N) * NS);
  const size_t ybase = size_t(slot) * N;
"""

# U: ushort, uint or uint2, the codes of CH = 8, 16 or 32 weights
_Q2 = """
  typedef {UTYPE} U;
  const device U* cw = (const device U*)wt;
  constexpr uint NU = K / CH;
  for (uint ui = lane; ui < NU; ui += 32) {
    const device T* xu = xs + ui * CH;
    float4 xv[MT][CH / 4];
    #pragma unroll
    for (int m = 0; m < MT; m++)
      #pragma unroll
      for (int q = 0; q < CH / 4; q++) xv[m][q] = float4(*((const device vec<T, 4>*)(xu + m * K + 4 * q)));
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const U code = cw[rows[r] * NU + ui];
      float t[MT];
      #pragma unroll
      for (int m = 0; m < MT; m++) t[m] = 0.0f;
      #pragma unroll
      for (int q = 0; q < CH / 4; q++) {
        const uint4 b = uint4({PICK});
        const float4 c = select(select(float4(-1.0f), float4(0.0f), (b & uint4(1, 4, 16, 64)) != 0u), float4(1.0f),
                                (b & uint4(2, 8, 32, 128)) != 0u);
        #pragma unroll
        for (int m = 0; m < MT; m++) t[m] += dot(c, xv[m][q]);
      }
      const float s = {GSCALE_Q2};
      #pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] += s * t[m];
    }
  }
"""
_PICK = {8: "uint(code) >> (8 * q)", 16: "code >> (8 * q)", 32: "(q < 4 ? code.x : code.y) >> (8 * (q & 3))"}
_UTYPE = {8: "ushort", 16: "uint", 32: "uint2"}

# sum_n (d_n - 1) x_n = sum_{k=1..4} g_k (x_{k-1} - 3 x_k) + g_5 x_4 - sum_n x_n
_FP5 = """
  const device uint* cw = (const device uint*)wt;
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
      for (int n = 0; n < 5; n++) v[n] = float4(*((const device vec<T, 4>*)(xs + m * K + g * G + jb + n * BB)));
      #pragma unroll
      for (int n = 0; n < 4; n++) c[m][n] = v[n] - 3.0f * v[n + 1];
      c[m][4] = v[4];
      sx[m] = dot(v[0] + v[1] + v[2] + v[3] + v[4], float4(1.0f));
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float4 u = float4(as_type<uchar4>(cw[rows[r] * (WPR / 4) + wi])) * (1.0f / 256.0f);
      const float4 g1 = floor(3.0f * u), g2 = floor(9.0f * u), g3 = floor(27.0f * u), g4 = floor(81.0f * u),
                   g5 = floor(243.0f * u);
      const float s = {GSCALE};
      #pragma unroll
      for (int m = 0; m < MT; m++)
        acc[r][m] += s * (dot(g1, c[m][0]) + dot(g2, c[m][1]) + dot(g3, c[m][2]) + dot(g4, c[m][3])
                          + dot(g5, c[m][4]) - sx[m]);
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
      for (int n = 0; n < 5; n++) v[n] = (p0 + n < G) ? float(xs[m * K + g * G + p0 + n]) : 0.0f;
      #pragma unroll
      for (int n = 0; n < 4; n++) c[m][n] = v[n] - 3.0f * v[n + 1];
      c[m][4] = v[4];
      sx[m] = v[0] + v[1] + v[2] + v[3] + v[4];
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const float u = float(wt[rows[r] * WPR + NG * BB + ti]) * (1.0f / 256.0f);
      const float s = {GSCALE};
      #pragma unroll
      for (int m = 0; m < MT; m++)
        acc[r][m] += s * (floor(3.0f * u) * c[m][0] + floor(9.0f * u) * c[m][1] + floor(27.0f * u) * c[m][2]
                          + floor(81.0f * u) * c[m][3] + floor(243.0f * u) * c[m][4] - sx[m]);
    }
  }
"""


def source(kind, gather=False, row_scale=False, chunk=16):
    if kind == "q2":
        body = _Q2.replace("{PICK}", _PICK[chunk]).replace("{UTYPE}", _UTYPE[chunk])
        body = body.replace("{GSCALE_Q2}", "1.0f" if row_scale else "float(sc[rows[r] * NG + ui / (G / CH)])")
    else:
        body = _FP5.replace("{GSCALE}", "1.0f" if row_scale else "float(sc[rows[r] * NG + g])")
    return (
        _FRAME.replace("{BASE}", _BASE_GATHER if gather else _BASE_DENSE)
        .replace("{BODY}", body)
        .replace("{RSCALE}", " * float(sc[rows[r]])" if row_scale else "")
    )


def template(kind, dtype, scale_dtype, k, n, group_size, tokens, scales_per_row, words_per_row, rows, simdgroups, chunk, repeat=1):
    """Template values shared by the kernels and their tests off the Mac."""
    t = [("T", dtype), ("S", scale_dtype), ("W", mx.uint32 if kind == "q2" else mx.uint8), ("K", k), ("N", n),
         ("G", group_size), ("NG", k // group_size), ("NS", scales_per_row), ("WPR", words_per_row), ("R", rows),
         ("SGS", simdgroups), ("MT", tokens), ("REP", repeat)]
    if kind == "q2":
        return t + [("CH", chunk)]
    from .planar import body_tail

    bb, bt = body_tail(group_size)
    return t + [("BB", bb), ("BT", bt)]


def _run(kind, x, weight, scales, k, n, group_size, experts, rows, simdgroups, chunk):
    gather = experts is not None
    ns = scales.shape[-1]
    ng = k // group_size
    if ns not in (1, ng):
        raise ValueError("scales must hold one value per group or per row")
    row_scale = ns == 1 and ng > 1
    chunk = min(chunk, group_size) if kind == "q2" else 0
    # MLX writes the types of the inputs, and the address space of those with
    # fewer than 8 values, into the kernel's signature. So every combination
    # gets its own kernel object: one that alternates between them would be
    # compiled again at each change.
    key = (kind, gather, row_scale, chunk, str(x.dtype), str(scales.dtype))
    if gather:
        experts = experts.reshape(-1)
        key += (str(experts.dtype), "few" if experts.size < 8 else "many")
    if key not in _cache:
        types = "_".join(s.split(".")[-1] for s in key[4:])
        _cache[key] = mx.fast.metal_kernel(
            name=f"tern_{kind}{chunk or ''}{'_g' if gather else ''}{'_rs' if row_scale else ''}_{types}",
            input_names=["x", "weight", "scales"] + (["experts"] if gather else []),
            output_names=["y"],
            source=source(kind, gather, row_scale, chunk),
        )
    tokens = 1 if gather else x.shape[0]
    jobs = experts.size if gather else 1
    if gather and jobs % x.shape[0]:
        raise ValueError("the number of experts must be a multiple of the rows of x")
    inputs = [x, weight, scales]
    if gather:
        inputs.append(experts)
    per_tg = rows * simdgroups
    (y,) = _cache[key](
        inputs=inputs,
        template=template(kind, x.dtype, scales.dtype, k, n, group_size, tokens, ns, weight.shape[-1], rows, simdgroups, chunk,
                          jobs // x.shape[0] if gather else 1),
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, jobs, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(jobs if gather else tokens, n)],
        output_dtypes=[x.dtype],
    )
    return y


def q2_qmv(x, weight, scales, k, group_size, rows=4, simdgroups=2, chunk=16):
    """x [M, K]; weight uint32 [N, K/16]; scales [N, K/G] or [N, 1] -> y [M, N]."""
    return _run("q2", x, weight, scales, k, weight.shape[0], group_size, None, rows, simdgroups, chunk)


def q2_gather_qmv(x, weight, scales, experts, k, group_size, rows=4, simdgroups=2, chunk=32):
    """x [M, K]; weight [E, N, K/16]; experts [P], P a multiple of M -> y [P, N]."""
    return _run("q2", x, weight, scales, k, weight.shape[1], group_size, experts, rows, simdgroups, chunk)


def fp5_qmv(x, codes, scales, k, group_size, rows=4, simdgroups=2):
    """x [M, K]; codes uint8 [N, row_bytes] in the p5 layout -> y [M, N]."""
    return _run("fp5", x, codes, scales, k, codes.shape[0], group_size, None, rows, simdgroups, 0)


def fp5_gather_qmv(x, codes, scales, experts, k, group_size, rows=4, simdgroups=2):
    """x [M, K]; codes uint8 [E, N, row_bytes]; experts [P], P a multiple of M -> y [P, N]."""
    return _run("fp5", x, codes, scales, k, codes.shape[1], group_size, experts, rows, simdgroups, 0)
