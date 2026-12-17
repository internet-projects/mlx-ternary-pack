"""Metal kernels for the T5 ternary format (see pack.py for the layout).

All kernels are built with mx.fast.metal_kernel, so they compile at run time
with stock MLX and need no toolchain.

Decode variants for matrix-vector products (decode / small batch):
  "alu"     multiply-shift digit extraction, no tables
  "luth"    256-entry threadgroup table of half digits (half4 + half)
  "lutf"    256-entry threadgroup table of float digits (float4 + float)
The speed test on the Mac picks the default.
"""

from __future__ import annotations

import mlx.core as mx

SIMDGROUPS = 2  # simdgroups per threadgroup
ROWS = 4  # output rows per simdgroup

_HEADER = """
inline float t5_dot5_alu(uint q, thread const float* xv) {
  float a = 0.0f;
  uint t = q;
  #pragma unroll
  for (int n = 0; n < 5; n++) {
    uint u = t * 3u;
    a += float(u >> 8) * xv[n];
    t = u & 255u;
  }
  return a;
}
"""

_LUT_DECL = {
    "luth": (
        "threadgroup half4 lut4[256];\n  threadgroup half lut1[256];",
        "half",
        "half4",
    ),
    "lutf": (
        "threadgroup float4 lut4[256];\n  threadgroup float lut1[256];",
        "float",
        "float4",
    ),
}

_QMV = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint m = threadgroup_position_in_grid.y;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + sg) * R;
  {LUT_INIT}
  if (row0 >= N) return;

  constexpr uint NB = NG * B;          // used bytes per row
  constexpr uint NW = (NB + 3) / 4;    // words per row to visit
  const device uint* cw = (const device uint*)codes;
  const device T* xr = x + m * K;

  float acc[R];
  #pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.0f;

  for (uint w = lane; w < NW; w += 32) {
    float xv[20];
    float sx[4];
    uint gi[4];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      uint bi = 4 * w + b;
      uint g = min(bi / uint(B), uint(NG - 1));
      uint j = bi - g * B;
      gi[b] = g;
      float s = 0.0f;
      #pragma unroll
      for (int n = 0; n < 5; n++) {
        uint slot = 5 * j + n;
        bool ok = (bi < NB) && (slot < G);
        uint k = ok ? (g * G + slot) : 0;
        float v = ok ? float(xr[k]) : 0.0f;
        xv[5 * b + n] = v;
        s += v;
      }
      sx[b] = s;
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      uint row = row0 + r;
      if (row < N) {
        uint word = cw[row * RBW + w];
        float a = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
          uint q = (word >> (8 * b)) & 255u;
          float dsum = {DOT5};
          float s = float(scales[row * NG + gi[b]]);
          {ACCUM}
        }
        acc[r] += a;
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++) {
    float v = simd_sum(acc[r]);
    if (lane == 0 && row0 + r < N) {
      y[m * N + row0 + r] = static_cast<T>(v);
    }
  }
"""

_LUT_INIT = """
  {DECL}
  {
    uint tid = thread_position_in_threadgroup.x;
    for (uint i = tid; i < 256; i += SGS * 32) {
      uint t = i;
      {ST} d[5];
      for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = {ST}(int(u >> 8)); t = u & 255u; }
      lut4[i] = {VT}(d[0], d[1], d[2], d[3]);
      lut1[i] = d[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_DOT5 = {
    "alu": "t5_dot5_alu(q, xv + 5 * b)",
    "luth": "dot(float4(lut4[q]), float4(xv[5*b], xv[5*b+1], xv[5*b+2], xv[5*b+3])) + float(lut1[q]) * xv[5*b+4]",
    "lutf": "dot(lut4[q], float4(xv[5*b], xv[5*b+1], xv[5*b+2], xv[5*b+3])) + lut1[q] * xv[5*b+4]",
}

_DEQ = """
  const uint gid = thread_position_in_grid.x;
  constexpr uint NB = NG * B;
  const uint row = gid / NB;
  if (row >= N) return;
  const uint bi = gid - row * NB;
  const uint g = bi / B;
  const uint j = bi - g * B;
  uint t = codes[row * (RBW * 4) + bi];
  float s = float(scales[row * NG + g]);
  float z = {ZERO};
  #pragma unroll
  for (int n = 0; n < 5; n++) {
    uint u = t * 3u;
    uint slot = 5 * j + n;
    if (slot < G) {
      w[row * K + g * G + slot] = static_cast<T>(s * float(u >> 8) + z);
    }
    t = u & 255u;
  }
"""

_cache: dict = {}


def _qmv_kernel(variant: str, has_bias: bool):
    key = ("qmv", variant, has_bias)
    if key in _cache:
        return _cache[key]
    if variant == "alu":
        lut_init = ""
    else:
        decl, st, vt = _LUT_DECL[variant]
        lut_init = _LUT_INIT.replace("{DECL}", decl).replace("{ST}", st).replace("{VT}", vt)
    accum = (
        "a += s * dsum + float(biases[row * NG + gi[b]]) * sx[b];"
        if has_bias
        else "a += s * (dsum - sx[b]);"
    )
    src = (
        _QMV.replace("{LUT_INIT}", lut_init)
        .replace("{DOT5}", _DOT5[variant])
        .replace("{ACCUM}", accum)
    )
    inputs = ["x", "codes", "scales"] + (["biases"] if has_bias else [])
    k = mx.fast.metal_kernel(
        name=f"t5_qmv_{variant}{'_b' if has_bias else ''}",
        input_names=inputs,
        output_names=["y"],
        source=src,
        header=_HEADER,
    )
    _cache[key] = k
    return k


def _deq_kernel(has_bias: bool):
    key = ("deq", has_bias)
    if key in _cache:
        return _cache[key]
    zero = "float(biases[row * NG + g])" if has_bias else "-s"
    inputs = ["codes", "scales"] + (["biases"] if has_bias else [])
    k = mx.fast.metal_kernel(
        name=f"t5_dequant{'_b' if has_bias else ''}",
        input_names=inputs,
        output_names=["w"],
        source=_DEQ.replace("{ZERO}", zero),
    )
    _cache[key] = k
    return k


def qmv(x, codes, scales, biases, k, group_size, variant="alu"):
    """y = x @ W.T for x [M, K] (M small) with W stored as T5 codes."""
    n = codes.shape[0]
    m = x.shape[0]
    ng = k // group_size
    b = (group_size + 4) // 5
    rbw = codes.shape[1] // 4
    kern = _qmv_kernel(variant, biases is not None)
    rows_per_tg = SIMDGROUPS * ROWS
    inputs = [x, codes, scales] + ([biases] if biases is not None else [])
    (y,) = kern(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("B", b),
            ("K", k),
            ("N", n),
            ("NG", ng),
            ("RBW", rbw),
            ("R", ROWS),
            ("SGS", SIMDGROUPS),
        ],
        grid=(((n + rows_per_tg - 1) // rows_per_tg) * 32 * SIMDGROUPS, m, 1),
        threadgroup=(32 * SIMDGROUPS, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


def dequantize(codes, scales, biases, k, group_size, dtype=mx.float16):
    """T5 codes -> dense [N, K] weights on the GPU."""
    n = codes.shape[0]
    ng = k // group_size
    b = (group_size + 4) // 5
    rbw = codes.shape[1] // 4
    kern = _deq_kernel(biases is not None)
    inputs = [codes, scales] + ([biases] if biases is not None else [])
    total = n * ng * b
    (w,) = kern(
        inputs=inputs,
        template=[
            ("T", dtype),
            ("G", group_size),
            ("B", b),
            ("K", k),
            ("N", n),
            ("NG", ng),
            ("RBW", rbw),
        ],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k)],
        output_dtypes=[dtype],
    )
    return w


# =====================================================================
# v2 kernels (after tr-01): one lane per scale group, all tokens in one
# pass, threadgroup float table; prefill via transcode to MLX 2-bit.
# =====================================================================

_QMV2 = """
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
      for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = float(u >> 8); t = u & 255u; }
      lut4[i] = float4(d[0], d[1], d[2], d[3]);
      lut1[i] = d[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row0 >= N) return;

  constexpr uint RB = RBW * 4;
  const device uchar* cb = (const device uchar*)codes;
  uint roff[R];
  #pragma unroll
  for (int r = 0; r < R; r++) roff[r] = min(row0 + r, uint(N - 1)) * RB;

  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;

  for (uint g = lane; g < NG; g += 32) {
    const uint xb = g * G;
    const uint cg = g * B;
    float sx[MT];
    float a[R][MT];
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      sx[m] = 0.0f;
      #pragma unroll
      for (int r = 0; r < R; r++) a[r][m] = 0.0f;
    }
    #pragma unroll
    for (int jj = 0; jj < (B + 1) / 2; jj++) {
      uint q2[R];
      #pragma unroll
      for (int r = 0; r < R; r++) {
        {LOAD2}
      }
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const int j = 2 * jj + h;
        if (j < B) {
          float xv[MT][5];
          #pragma unroll
          for (int m = 0; m < MT; m++) {
            #pragma unroll
            for (int n = 0; n < 5; n++) {
              const int slot = 5 * j + n;
              float v = (slot < G) ? float(x[m * K + xb + slot]) : 0.0f;
              xv[m][n] = v;
              sx[m] += v;
            }
          }
          #pragma unroll
          for (int r = 0; r < R; r++) {
            uint q = (q2[r] >> (8 * h)) & 255u;
            float4 w4 = lut4[q];
            float w1 = lut1[q];
            #pragma unroll
            for (int m = 0; m < MT; m++) {
              a[r][m] += dot(w4, float4(xv[m][0], xv[m][1], xv[m][2], xv[m][3])) + w1 * xv[m][4];
            }
          }
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      uint row = min(row0 + r, uint(N - 1));
      float s = float(scales[row * NG + g]);
      float z = {ZERO};
      #pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] += s * a[r][m] + z * sx[m];
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++) {
    #pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = simd_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N) y[m * N + row0 + r] = static_cast<T>(v);
    }
  }
"""

# B even: one 16-bit load gives two code bytes (offsets stay even).
_LOAD2_PAIR = "q2[r] = uint(*((const device ushort*)(cb + roff[r] + cg + 2 * jj)));"
_LOAD2_BYTE = (
    "q2[r] = uint(cb[roff[r] + cg + 2 * jj]) | "
    "((2 * jj + 1 < B) ? (uint(cb[roff[r] + cg + 2 * jj + 1]) << 8) : 0u);"
)

_TO_Q2 = """
  constexpr uint WPR = K / 16;
  const uint gid = thread_position_in_grid.x;
  const uint row = gid / WPR;
  if (row >= N) return;
  const uint w = gid - row * WPR;
  const uint t0 = w * 16;
  const uint g = t0 / G;
  const uint tg = t0 - g * G;
  const device uchar* cr = codes + row * (RBW * 4) + g * B;
  uint out = 0;
  #pragma unroll
  for (int i = 0; i < 16; i++) {
    uint slot = tg + i;
    uint q = cr[slot / 5];
    uint n = slot % 5;
    uint p = (n == 0) ? 1u : (n == 1) ? 3u : (n == 2) ? 9u : (n == 3) ? 27u : 81u;
    uint d = (((q * p) & 255u) * 3u) >> 8;
    out |= d << (2 * i);
  }
  wq[gid] = out;
"""


def _qmv2_kernel(pair: bool, has_bias: bool):
    key = ("qmv2", pair, has_bias)
    if key in _cache:
        return _cache[key]
    zero = "float(biases[row * NG + g])" if has_bias else "-s"
    src = (
        _QMV2.replace("{LOAD2}", _LOAD2_PAIR if pair else _LOAD2_BYTE)
        .replace("{ZERO}", zero)
    )
    inputs = ["x", "codes", "scales"] + (["biases"] if has_bias else [])
    k = mx.fast.metal_kernel(
        name=f"t5_qmv2{'_p' if pair else ''}{'_b' if has_bias else ''}",
        input_names=inputs,
        output_names=["y"],
        source=src,
    )
    _cache[key] = k
    return k


def qmv2(x, codes, scales, biases, k, group_size, rows=None, simdgroups=2):
    """y = x @ W.T for x [M, K], M <= 8: one pass over the weights for all M."""
    n = codes.shape[0]
    m = x.shape[0]
    if m > 8:
        raise ValueError("qmv2 handles at most 8 rows")
    ng = k // group_size
    b = (group_size + 4) // 5
    rbw = codes.shape[1] // 4
    r = rows or (4 if m <= 2 else 2)
    pair = b % 2 == 0
    kern = _qmv2_kernel(pair, biases is not None)
    per_tg = simdgroups * r
    inputs = [x, codes, scales] + ([biases] if biases is not None else [])
    (y,) = kern(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("B", b),
            ("K", k),
            ("N", n),
            ("NG", ng),
            ("RBW", rbw),
            ("R", r),
            ("SGS", simdgroups),
            ("MT", m),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


def to_mlx_q2(codes, k, group_size):
    """Transcode T5 codes to MLX affine 2-bit codes (uint32 [N, K/16]).

    The 2-bit digits are d = t + 1, so with scales s and biases -s (or the
    stored affine biases) mx.quantized_matmul computes the same product.
    """
    key = ("toq2",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_to_q2", input_names=["codes"], output_names=["wq"], source=_TO_Q2
        )
    n = codes.shape[0]
    (wq,) = _cache[key](
        inputs=[codes],
        template=[
            ("G", group_size),
            ("B", (group_size + 4) // 5),
            ("K", k),
            ("N", n),
            ("RBW", codes.shape[1] // 4),
        ],
        grid=(n * (k // 16), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k // 16)],
        output_dtypes=[mx.uint32],
    )
    return wq


def qmm_via_q2(x, codes, scales, biases, k, group_size):
    """Prefill path: transcode to 2-bit (reads 1.75 bpw, writes 2 bpw), then
    the stock quantized matmul (uses the M5 matrix units)."""
    wq = to_mlx_q2(codes, k, group_size)
    s = scales.astype(x.dtype)
    z = biases.astype(x.dtype) if biases is not None else -s
    return mx.quantized_matmul(x, wq, s, z, transpose=True, group_size=group_size, bits=2)


# =====================================================================
# v3 kernels (after tr-02).
#  xt  : decode (1 token). Activation tables: for each code byte position
#        in a 128-byte chunk, the threadgroup builds A[27] (first 3 trits)
#        and B[9] (last 2 trits) partial dot products once; every row then
#        needs 2 table reads + 2 adds per byte instead of unpacking 5 trits.
#  v1m : 2..8 tokens. The v1 word loop, but each byte is unpacked once and
#        used for all tokens.
# =====================================================================

_XT = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = sg * 32 + lane;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + sg) * R;
  constexpr uint NB = NG * B;
  constexpr uint CB = SGS * 32;            // byte positions per chunk (one per thread)
  constexpr uint NCH = (NB + CB - 1) / CB;
  constexpr uint WPC = CB / 4;             // words per chunk per row
  threadgroup TT tA[CB * 27];
  threadgroup TT tB[CB * 9];
  {TC_DECL}
  const device uint* cw = (const device uint*)codes;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(row0 + r, uint(N - 1));
  float acc[R];
  #pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.0f;

  for (uint ch = 0; ch < NCH; ch++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint bi = ch * CB + tid;
      const uint g = min(bi / uint(B), uint(NG - 1));
      const uint j = bi - g * B;
      float xs[5];
      #pragma unroll
      for (int n = 0; n < 5; n++) {
        uint slot = 5 * j + n;
        bool ok = (bi < NB) && (slot < uint(G));
        xs[n] = ok ? float(x[g * G + slot]) : 0.0f;
      }
      #pragma unroll
      for (int i = 0; i < 27; i++) {
        tA[tid * 27 + i] = static_cast<TT>(float(i / 9 - 1) * xs[0] + float((i / 3) % 3 - 1) * xs[1] + float(i % 3 - 1) * xs[2]);
      }
      #pragma unroll
      for (int i = 0; i < 9; i++) {
        tB[tid * 9 + i] = static_cast<TT>(float(i / 3 - 1) * xs[3] + float(i % 3 - 1) * xs[4]);
      }
      {TC_BUILD}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // each simdgroup: its R rows; lanes cover the chunk's words
    #pragma unroll
    for (uint wl = lane; wl < WPC; wl += 32) {
      const uint w = ch * WPC + wl;
      if (w * 4 < NB) {
        const uint b0 = 4 * w;
        const uint g0 = min(b0 / uint(B), uint(NG - 1));
        const uint g1 = min((b0 + 3) / uint(B), uint(NG - 1));
        bool sec[4];
        #pragma unroll
        for (int b = 0; b < 4; b++) sec[b] = ((b0 + b) / uint(B)) > g0;
        {SX_INIT}
        #pragma unroll
        for (int r = 0; r < R; r++) {
          uint word = cw[rows[r] * RBW + w];
          float p0 = 0.0f, p1 = 0.0f;
          #pragma unroll
          for (int b = 0; b < 4; b++) {
            uint q = (word >> (8 * b)) & 255u;
            uint v = (q * 243u) >> 8;
            uint hi = (v * 57u) >> 9;
            uint lo = v - 9u * hi;
            uint pp = 4 * wl + b;
            float t = float(tA[pp * 27 + hi]) + float(tB[pp * 9 + lo]);
            p0 += sec[b] ? 0.0f : t;
            p1 += sec[b] ? t : 0.0f;
          }
          float s0 = float(scales[rows[r] * NG + g0]);
          float s1 = float(scales[rows[r] * NG + g1]);
          acc[r] += s0 * p0 + s1 * p1 {AFF};
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++) {
    float v = simd_sum(acc[r]);
    if (lane == 0 && row0 + r < N) y[row0 + r] = static_cast<T>(v);
  }
"""

_XT_AFF = dict(
    TC_DECL="threadgroup float tC[CB];",
    TC_BUILD="tC[tid] = xs[0] + xs[1] + xs[2] + xs[3] + xs[4];",
    SX_INIT=(
        "float x0 = 0.0f, x1 = 0.0f;\n"
        "        for (int b = 0; b < 4; b++) { float c = tC[4 * wl + b]; x0 += sec[b] ? 0.0f : c; x1 += sec[b] ? c : 0.0f; }"
    ),
    AFF=(
        "+ (float(biases[rows[r] * NG + g0]) + s0) * x0"
        " + (float(biases[rows[r] * NG + g1]) + s1) * x1"
    ),
)
_XT_SYM = dict(TC_DECL="", TC_BUILD="", SX_INIT="", AFF="")


def _xt_kernel(has_bias: bool):
    key = ("xt", has_bias)
    if key in _cache:
        return _cache[key]
    src = _XT
    for k_, v_ in (_XT_AFF if has_bias else _XT_SYM).items():
        src = src.replace("{" + k_ + "}", v_)
    inputs = ["x", "codes", "scales"] + (["biases"] if has_bias else [])
    kern = mx.fast.metal_kernel(
        name=f"t5_xt{'_b' if has_bias else ''}", input_names=inputs, output_names=["y"], source=src
    )
    _cache[key] = kern
    return kern


def qmv_xt(x, codes, scales, biases, k, group_size, rows=8, simdgroups=4, table_dtype=mx.float32):
    """1-token matrix-vector product with activation tables. x: [1, K]."""
    if x.shape[0] != 1:
        raise ValueError("qmv_xt handles one row")
    if group_size < 32:
        raise ValueError("group_size must be >= 32")
    n = codes.shape[0]
    per_tg = simdgroups * rows
    inputs = [x, codes, scales] + ([biases] if biases is not None else [])
    (y,) = _xt_kernel(biases is not None)(
        inputs=inputs,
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
            ("TT", table_dtype),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(1, n)],
        output_dtypes=[x.dtype],
    )
    return y


_QMVM = """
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
      for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = float(u >> 8); t = u & 255u; }
      lut4[i] = float4(d[0], d[1], d[2], d[3]);
      lut1[i] = d[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row0 >= N) return;
  constexpr uint NB = NG * B;
  constexpr uint NW = (NB + 3) / 4;
  const device uint* cw = (const device uint*)codes;
  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;

  for (uint w = lane; w < NW; w += 32) {
    float xv[MT][20];
    float sx[MT][4];
    uint gi[4];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      uint bi = 4 * w + b;
      uint g = min(bi / uint(B), uint(NG - 1));
      uint j = bi - g * B;
      gi[b] = g;
      #pragma unroll
      for (int m = 0; m < MT; m++) sx[m][b] = 0.0f;
      #pragma unroll
      for (int n = 0; n < 5; n++) {
        uint slot = 5 * j + n;
        bool ok = (bi < NB) && (slot < uint(G));
        uint k = ok ? (g * G + slot) : 0;
        #pragma unroll
        for (int m = 0; m < MT; m++) {
          float v = ok ? float(x[m * K + k]) : 0.0f;
          xv[m][5 * b + n] = v;
          sx[m][b] += v;
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
      uint row = min(row0 + r, uint(N - 1));
      uint word = cw[row * RBW + w];
      #pragma unroll
      for (int b = 0; b < 4; b++) {
        uint q = (word >> (8 * b)) & 255u;
        float4 w4 = lut4[q];
        float w1 = lut1[q];
        float s = float(scales[row * NG + gi[b]]);
        float z = {ZERO};
        #pragma unroll
        for (int m = 0; m < MT; m++) {
          float d = dot(w4, float4(xv[m][5*b], xv[m][5*b+1], xv[m][5*b+2], xv[m][5*b+3])) + w1 * xv[m][5*b+4];
          acc[r][m] += s * d + z * sx[m][b];
        }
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


def qmv_multi(x, codes, scales, biases, k, group_size, rows=None, simdgroups=2):
    """2..8 tokens: each code byte unpacked once for all tokens."""
    n = codes.shape[0]
    m = x.shape[0]
    if m > 8:
        raise ValueError("at most 8 rows")
    r = rows or (4 if m <= 2 else 2)
    key = ("qmvm", biases is not None)
    if key not in _cache:
        zero = "float(biases[row * NG + gi[b]])" if biases is not None else "-s"
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_qmvm{'_b' if biases is not None else ''}",
            input_names=["x", "codes", "scales"] + (["biases"] if biases is not None else []),
            output_names=["y"],
            source=_QMVM.replace("{ZERO}", zero),
        )
    per_tg = simdgroups * r
    inputs = [x, codes, scales] + ([biases] if biases is not None else [])
    (y,) = _cache[key](
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("B", (group_size + 4) // 5),
            ("K", k),
            ("N", n),
            ("NG", k // group_size),
            ("RBW", codes.shape[1] // 4),
            ("R", r),
            ("SGS", simdgroups),
            ("MT", m),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


# =====================================================================
# v4 (after tr-03): multi-token kernel that keeps only 5 x values per token
# in registers (v1m spilled at 4+ tokens), and a group-per-thread
# transcode to MLX 2-bit for prefill.
# =====================================================================

_QMVB = """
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
      for (int n = 0; n < 5; n++) { uint u = t * 3u; d[n] = float(u >> 8); t = u & 255u; }
      lut4[i] = float4(d[0], d[1], d[2], d[3]);
      lut1[i] = d[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row0 >= N) return;
  constexpr uint NB = NG * B;
  constexpr uint NW = (NB + 3) / 4;
  const device uint* cw = (const device uint*)codes;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(row0 + r, uint(N - 1));
  float acc[R][MT];
  #pragma unroll
  for (int r = 0; r < R; r++)
    #pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;

  for (uint w = lane; w < NW; w += 32) {
    uint words[R];
    #pragma unroll
    for (int r = 0; r < R; r++) words[r] = cw[rows[r] * RBW + w];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      const uint bi = 4 * w + b;
      const uint g = min(bi / uint(B), uint(NG - 1));
      const uint j = bi - g * B;
      float4 x4[MT];
      float x1[MT];
      float sx[MT];
      #pragma unroll
      for (int m = 0; m < MT; m++) {
        float v[5];
        #pragma unroll
        for (int n = 0; n < 5; n++) {
          uint slot = 5 * j + n;
          bool ok = (bi < NB) && (slot < uint(G));
          v[n] = ok ? float(x[m * K + g * G + slot]) : 0.0f;
        }
        x4[m] = float4(v[0], v[1], v[2], v[3]);
        x1[m] = v[4];
        sx[m] = v[0] + v[1] + v[2] + v[3] + v[4];
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        uint q = (words[r] >> (8 * b)) & 255u;
        float4 w4 = lut4[q];
        float w1 = lut1[q];
        float s = float(scales[rows[r] * NG + g]);
        float z = {ZERO};
        #pragma unroll
        for (int m = 0; m < MT; m++) acc[r][m] += s * (dot(w4, x4[m]) + w1 * x1[m]) + z * sx[m];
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


def qmv_bytes(x, codes, scales, biases, k, group_size, rows=4, simdgroups=2):
    """1..8 tokens; each byte unpacked once (table), 5 x values per token live."""
    n = codes.shape[0]
    m = x.shape[0]
    if m > 8:
        raise ValueError("at most 8 rows")
    key = ("qmvb", biases is not None)
    if key not in _cache:
        zero = "float(biases[rows[r] * NG + g])" if biases is not None else "-s"
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_qmvb{'_b' if biases is not None else ''}",
            input_names=["x", "codes", "scales"] + (["biases"] if biases is not None else []),
            output_names=["y"],
            source=_QMVB.replace("{ZERO}", zero),
        )
    per_tg = simdgroups * rows
    inputs = [x, codes, scales] + ([biases] if biases is not None else [])
    (y,) = _cache[key](
        inputs=inputs,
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


_TO_Q2G = """
  // one thread per (row, group): unpack G trits, write G/16 words
  const uint gid = thread_position_in_grid.x;
  const uint row = gid / NG;
  if (row >= N) return;
  const uint g = gid - row * NG;
  const device uchar* cr = codes + row * (RBW * 4) + g * B;
  device uint* out = wq + row * (K / 16) + g * (G / 16);
  uint acc = 0;
  int filled = 0;
  int wo = 0;
  #pragma unroll
  for (int j = 0; j < B; j++) {
    uint t = cr[j];
    #pragma unroll
    for (int n = 0; n < 5; n++) {
      uint u = t * 3u;
      if (5 * j + n < G) {
        acc |= (u >> 8) << (2 * filled);
        filled++;
        if (filled == 16) { out[wo] = acc; wo++; acc = 0; filled = 0; }
      }
      t = u & 255u;
    }
  }
"""


def to_mlx_q2_fast(codes, k, group_size):
    """Group-per-thread transcode T5 -> MLX 2-bit uint32 [N, K/16]."""
    if group_size % 16:
        raise ValueError("group_size must be a multiple of 16")
    key = ("toq2g",)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name="t5_to_q2g", input_names=["codes"], output_names=["wq"], source=_TO_Q2G
        )
    n = codes.shape[0]
    ng = k // group_size
    (wq,) = _cache[key](
        inputs=[codes],
        template=[
            ("G", group_size),
            ("B", (group_size + 4) // 5),
            ("K", k),
            ("N", n),
            ("NG", ng),
            ("RBW", codes.shape[1] // 4),
        ],
        grid=(n * ng, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n, k // 16)],
        output_dtypes=[mx.uint32],
    )
    return wq


def qmm_via_q2_fast(x, codes, scales, biases, k, group_size):
    wq = to_mlx_q2_fast(codes, k, group_size)
    s = scales.astype(x.dtype)
    z = biases.astype(x.dtype) if biases is not None else -s
    return mx.quantized_matmul(x, wq, s, z, transpose=True, group_size=group_size, bits=2)
