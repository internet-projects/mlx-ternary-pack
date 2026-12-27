"""Runs the Metal source of kernels_v3 on the CPU, through metal_shim.h, and
compares it with a plain matrix product. Needs a C++20 compiler."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_ternary_pack import kernels_v3 as kv
from mlx_ternary_pack import planar

HERE = Path(__file__).parent
CXX = shutil.which("clang++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler")
CT = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat", mx.uint32: "uint", mx.uint8: "uchar"}


def run_cpu(tmp, kind, x, weight, scales, k, n, g, experts=None, rows=4, simdgroups=2, chunk=16):
    ns, gather = scales.shape[-1], experts is not None
    tokens = 1 if gather else x.shape[0]
    jobs = len(experts) if gather else 1
    tpl = kv.template(kind, x.dtype, scales.dtype, k, n, g, tokens, ns, weight.shape[-1], rows, simdgroups, chunk, jobs // x.shape[0] if gather else 1)
    # typed constants first, as in the kernel's template parameter list
    defs = "\n".join(f"typedef {CT[v]} {a};" if isinstance(v, mx.Dtype) else f"constexpr int {a} = {v};" for a, v in tpl)
    src = kv.source(kind, gather, ns == 1 and k > g, chunk)
    per = rows * simdgroups
    code = f"""#include "{HERE}/metal_shim.h"
{defs}
static void body(const T* x, const W* weight, const S* scales, const uint* experts, T* y, Simd& simd_,
                 uint3 threadgroup_position_in_grid, uint simdgroup_index_in_threadgroup, uint thread_index_in_simdgroup) {{
{src}
}}
extern "C" void run(const T* x, const W* w, const S* s, const uint* p, T* y) {{
  for (uint job = 0; job < {jobs}; job++)
    for (uint tg = 0; tg < {(n + per - 1) // per}; tg++)
      for (uint sg = 0; sg < SGS; sg++) {{
        Simd simd;
        std::vector<std::thread> t;
        for (uint l = 0; l < 32; l++) t.emplace_back([&, l] {{ body(x, w, s, p, y, simd, uint3{{tg, job, 0}}, sg, l); }});
        for (auto& a : t) a.join();
      }}
}}
"""
    (tmp / "k.cpp").write_text(code)
    so = tmp / f"k{len(list(tmp.glob('*.so')))}.so"  # a new name each time: loaded libraries are cached by path
    subprocess.run([CXX, "-std=c++20", "-O1", "-w", "-pthread", "-shared", "-fPIC", str(tmp / "k.cpp"), "-o", str(so)], check=True)
    fn = ctypes.CDLL(str(so)).run
    raw = [np.array(a.view(mx.uint8) if a.dtype != mx.uint8 else a) for a in (x, weight, scales)]
    raw.append(np.ascontiguousarray(experts, np.uint32) if gather else np.zeros(2, np.uint32))
    y = np.full((jobs if gather else tokens, n), 7, {4: np.float32, 2: np.uint16}[x.dtype.size])
    fn(*[r.ctypes.data_as(ctypes.c_void_p) for r in raw], y.ctypes.data_as(ctypes.c_void_p))
    y = mx.array(y)
    return np.array((y if x.dtype == mx.float32 else y.view(x.dtype)).astype(mx.float32))


def words(t):
    d = (t + 1).astype(np.uint32).reshape(*t.shape[:-1], -1, 16)
    return mx.array((d << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32))


def make(kind, shape, g, xt, st, row_scale=False, tokens=1, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(-1, 2, size=shape).astype(np.int8)
    k = shape[-1]
    s = mx.array(rng.uniform(0.01, 0.02, size=(*shape[:-1], 1 if row_scale else k // g)).astype(np.float32)).astype(st)
    x = mx.array(rng.standard_normal((tokens, k)).astype(np.float32)).astype(xt)
    w = words(t) if kind == "q2" else mx.array(planar.pack_trits(t.reshape(-1, k), g).reshape(*shape[:-1], -1))
    sf = np.array(s.astype(mx.float32))
    dense = t * np.repeat(sf, k // sf.shape[-1], axis=-1)
    return x, w, s, dense, np.array(x.astype(mx.float32))


TYPES = [(mx.float32, mx.float16), (mx.bfloat16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.float16, mx.float32)]


def close(y, ref, xt):
    tol = {mx.float32: 2e-5, mx.float16: 2e-3, mx.bfloat16: 1e-2}[xt]
    assert np.abs(y - ref).max() < tol * max(1.0, np.abs(ref).max())


@pytest.mark.parametrize("xt,st", TYPES)
@pytest.mark.parametrize("kind,chunk,tokens", [("q2", 8, 4), ("q2", 16, 1), ("q2", 16, 3), ("q2", 32, 1), ("q2", 32, 2),
                                               ("fp5", 0, 1), ("fp5", 0, 2)])
def test_dense(tmp_path, kind, chunk, tokens, xt, st):
    for n, k, g, rows, sgs in [(13, 384, 128, 4, 2), (9, 192, 64, 2, 1), (3, 160, 32, 8, 1)]:
        x, w, s, dense, xf = make(kind, (n, k), g, xt, st, tokens=tokens)
        y = run_cpu(tmp_path, kind, x, w, s, k, n, g, rows=rows, simdgroups=sgs, chunk=chunk)
        close(y, xf @ dense.T, xt)


@pytest.mark.parametrize("row_scale", [False, True])
@pytest.mark.parametrize("kind,chunk", [("q2", 16), ("q2", 32), ("fp5", 0)])
def test_gather(tmp_path, kind, chunk, row_scale):
    e, n, k, g = 5, 11, 256, 64
    x, w, s, dense, xf = make(kind, (e, n, k), g, mx.bfloat16, mx.float16, row_scale, tokens=3)
    experts = np.array([4, 0, 1, 1, 3, 2])  # two for each row of x
    y = run_cpu(tmp_path, kind, x, w, s, k, n, g, experts=experts, rows=2, simdgroups=4, chunk=chunk)
    close(y, np.stack([dense[b] @ xf[i // 2] for i, b in enumerate(experts)]), mx.bfloat16)


def test_floor_digits_are_exact():
    from mlx_ternary_pack.pack import decode_bytes, encode_digits

    d = np.array(np.meshgrid(*[range(3)] * 5, indexing="ij")).reshape(5, -1).T
    b = encode_digits(d)
    u = b.astype(np.float32) / np.float32(256)
    g = [np.floor(np.float32(3**i) * u) for i in range(1, 6)]
    got = np.stack([g[0]] + [g[i] - 3 * g[i - 1] for i in range(1, 5)], axis=1)
    assert (got == d).all() and (decode_bytes(b) == d).all()
