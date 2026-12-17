"""Round 14: tunable planar ("p5") matrix-vector kernel.

Same math as kernels7.p5_qmv, with knobs:
  rows (R)        output rows per simdgroup
  simdgroups      simdgroups per threadgroup
  tb              tokens handled per pass; more tokens loop over passes inside
                  the kernel, so 5-8 tokens run without the 2-bit transcode
  vec             load x as 4-wide vectors instead of 4 scalar loads
  wpl             body words per lane step (2 = one 8-byte code load per row
                  and one scale load per 2 words; needs an even number of body
                  words per group and an even row stride)
  lut             "tg" (threadgroup table, built per threadgroup) or "const"
                  (constant-memory table, no build step)
"""

from __future__ import annotations

import mlx.core as mx

from .kernels7 import _group_sums, _hdr

_cache: dict = {}

_LUT_TG = """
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
"""
_LUT_CONST = """
  #define lut4 T5_S4
  #define lut1 T5_S1
"""

_XLOAD_SCALAR = """
          const device T* xs = x + tm * K + g * G + jb + n * BB;
          xp[m][n] = float4(float(xs[0]), float(xs[1]), float(xs[2]), float(xs[3]));
"""
_XLOAD_VEC = """
          xp[m][n] = float4(*((const device vec<T, 4>*)(x + tm * K + g * G + jb + n * BB)));
"""

_BODY_W1 = """
    for (uint wi = lane; wi < NWB; wi += 32) {
      const uint g = wi / WB;
      const uint jb = (wi - g * WB) * 4;
      float4 xp[TB][5];
      #pragma unroll
      for (int m = 0; m < TB; m++) {
        const uint tm = min(t0 + m, uint(MT - 1));
        #pragma unroll
        for (int n = 0; n < 5; n++) {
{XLOAD}
        }
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint word = cw[rows[r] * RBW + wi];
        const float s = float(scales[rows[r] * NG + g]);
        #pragma unroll
        for (int m = 0; m < TB; m++) {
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
"""

# Two consecutive body words per lane step (same group: WB is even, wi is even).
_BODY_W2 = """
    for (uint wi = 2 * lane; wi < NWB; wi += 64) {
      const uint g = wi / WB;
      const uint j0 = (wi - g * WB) * 4;
      float4 xp2[2][TB][5];
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const uint jb = j0 + 4 * h;
        #pragma unroll
        for (int m = 0; m < TB; m++) {
          const uint tm = min(t0 + m, uint(MT - 1));
          #pragma unroll
          for (int n = 0; n < 5; n++) {
            #define xp xp2[h]
{XLOAD}
            #undef xp
          }
        }
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint2 wd = *((const device uint2*)(cw + rows[r] * RBW + wi));
        const float s = float(scales[rows[r] * NG + g]);
        #pragma unroll
        for (int m = 0; m < TB; m++) {
          float a = 0.0f;
          #pragma unroll
          for (int h = 0; h < 2; h++) {
            const uint word = h ? wd.y : wd.x;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
              const uint q = (word >> (8 * b)) & 255u;
              const float4 w4 = lut4[q];
              const float w1 = lut1[q];
              a += w4.x * xp2[h][m][0][b] + w4.y * xp2[h][m][1][b] + w4.z * xp2[h][m][2][b] + w4.w * xp2[h][m][3][b] + w1 * xp2[h][m][4][b];
            }
          }
          acc[r][m] += s * a;
        }
      }
    }
"""

_MAIN = """
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint row0 = (threadgroup_position_in_grid.x * SGS + sg) * R;
{LUT}
  if (row0 >= N) return;
  constexpr uint WB = BB / 4;
  constexpr uint NWB = NG * WB;
  const device uint* cw = (const device uint*)codes;
  const device uchar* cb = codes;
  uint rows[R];
  #pragma unroll
  for (int r = 0; r < R; r++) rows[r] = min(row0 + r, uint(N - 1));
  for (uint t0 = 0; t0 < MT; t0 += TB) {
    float acc[R][TB];
    #pragma unroll
    for (int r = 0; r < R; r++)
      #pragma unroll
      for (int m = 0; m < TB; m++) acc[r][m] = 0.0f;
{BODY}
    for (uint ti = lane; ti < NG * BT; ti += 32) {
      const uint g = ti / BT;
      const uint i = ti - g * BT;
      const uint base = 5 * BB + 5 * i;
      float xv[TB][5];
      #pragma unroll
      for (int m = 0; m < TB; m++) {
        const uint tm = min(t0 + m, uint(MT - 1));
        #pragma unroll
        for (int n = 0; n < 5; n++) xv[m][n] = (base + n < G) ? float(x[tm * K + g * G + base + n]) : 0.0f;
      }
      #pragma unroll
      for (int r = 0; r < R; r++) {
        const uint q = cb[rows[r] * (RBW * 4) + NG * BB + ti];
        const float4 w4 = lut4[q];
        const float w1 = lut1[q];
        const float s = float(scales[rows[r] * NG + g]);
        #pragma unroll
        for (int m = 0; m < TB; m++) {
          acc[r][m] += s * (w4.x * xv[m][0] + w4.y * xv[m][1] + w4.z * xv[m][2] + w4.w * xv[m][3] + w1 * xv[m][4]);
{AFFINE}
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
      #pragma unroll
      for (int m = 0; m < TB; m++) {
        float v = simd_sum(acc[r][m]);
        if (lane == 0 && row0 + r < N && t0 + m < MT) y[(t0 + m) * N + row0 + r] = static_cast<T>(v);
      }
  }
"""
_AFF = "          if (i == 0) acc[r][m] += (s + float(biases[rows[r] * NG + g])) * sx[min(t0 + m, uint(MT - 1)) * NG + g];"


def source(vec=False, wpl=1, lut="tg", affine=False):
    xload = _XLOAD_VEC if vec else _XLOAD_SCALAR
    body = (_BODY_W2 if wpl == 2 else _BODY_W1).replace("{XLOAD}", xload)
    return (
        _MAIN.replace("{LUT}", _LUT_CONST if lut == "const" else _LUT_TG)
        .replace("{BODY}", body)
        .replace("{AFFINE}", _AFF if affine else "")
    )


def wpl2_ok(codes, group_size):
    from .planar import body_tail

    bb, _ = body_tail(group_size)
    return (bb // 4) % 2 == 0 and (codes.shape[1] // 4) % 2 == 0


def p5x_qmv(x, codes, scales, biases, k, group_size, rows=4, simdgroups=2, tb=4, vec=False, wpl=1, lut="tg"):
    """Planar-layout product for any small number of tokens (tb per pass)."""
    from .planar import body_tail

    m = x.shape[0]
    n = codes.shape[0]
    bb, bt = body_tail(group_size)
    if bt < 1:
        raise ValueError("p5x needs at least one tail byte per group")
    if wpl == 2 and not wpl2_ok(codes, group_size):
        wpl = 1
    tb = max(1, min(tb, m))
    aff = biases is not None
    key = (aff, vec, wpl, lut)
    if key not in _cache:
        _cache[key] = mx.fast.metal_kernel(
            name=f"t5_p5x_v{int(vec)}w{wpl}{lut}{'_b' if aff else ''}",
            input_names=["x", "codes", "scales"] + (["biases", "sx"] if aff else []),
            output_names=["y"],
            header=_hdr() if lut == "const" else "",
            source=source(vec, wpl, lut, aff),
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
            ("TB", tb),
        ],
        grid=(((n + per_tg - 1) // per_tg) * 32 * simdgroups, 1, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y


def standalone_metal(vec=False, wpl=1, lut="tg", affine=False, **t):
    """A complete .metal file of one p5x instance (for static analysis tools).

    t: template values (T as a Metal type name, G, BB, BT, K, N, NG, RBW, R, SGS, MT, TB)."""
    consts = "\n".join(f"constant constexpr uint {k_} = {v};" for k_, v in t.items() if k_ != "T")
    args = ["const device T* x [[buffer(0)]]", "const device uchar* codes [[buffer(1)]]", "const device half* scales [[buffer(2)]]"]
    if affine:
        args += ["const device half* biases [[buffer(3)]]", "const device float* sx [[buffer(4)]]"]
    args += [f"device T* y [[buffer({len(args)})]]"]
    args += [
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
    ]
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"typedef {t.get('T', 'half')} T;\n{consts}\n"
        + (_hdr() if lut == "const" else "")
        + "[[kernel]] void p5x(\n  "
        + ",\n  ".join(args)
        + ") {\n"
        + source(vec, wpl, lut, affine)
        + "}\n"
    )
