// Just enough of the Metal Shading Language, in C++, to run this package's
// kernels on a CPU: vectors, the few functions used, and SIMD groups as 32
// threads that meet at simd_sum. For correctness tests only.
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#define device
#define threadgroup
#define constant
#define kernel
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;

struct half {
  _Float16 v;
  half() = default;
  template <typename A> explicit half(A a) : v(static_cast<_Float16>(a)) {}
  operator float() const { return static_cast<float>(v); }
};
struct bfloat {
  uint16_t b;
  bfloat() = default;
  explicit bfloat(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    b = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to even
  }
  operator float() const {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
};

template <typename T, int N> struct vec;
template <typename T> struct vec<T, 2> {
  T x, y;
};
template <typename T> struct vec<T, 4> {
  T x, y, z, w;
  vec() = default;
  explicit vec(T a) : x(a), y(a), z(a), w(a) {}
  vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
  template <typename A> explicit vec(const vec<A, 4>& o) : x(T(o.x)), y(T(o.y)), z(T(o.z)), w(T(o.w)) {}
  T& operator[](int i) { return (&x)[i]; }
  const T& operator[](int i) const { return (&x)[i]; }
};
typedef vec<float, 4> float4;
typedef vec<uint, 4> uint4;
typedef vec<uint, 2> uint2;
typedef vec<uchar, 4> uchar4;
typedef vec<bool, 4> bool4;
#define OP(op)                                                                                     \
  template <typename T> vec<T, 4> operator op(vec<T, 4> a, vec<T, 4> b) {                          \
    return {T(a.x op b.x), T(a.y op b.y), T(a.z op b.z), T(a.w op b.w)};                           \
  }
OP(+) OP(-) OP(*) OP(>>) OP(&)
inline bool4 operator!=(uint4 a, uint b) { return {a.x != b, a.y != b, a.z != b, a.w != b}; }
inline float4 select(float4 a, float4 b, bool4 c) {
  return {c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z, c.w ? b.w : a.w};
}
template <typename A, typename B> inline A as_type(B b) {
  static_assert(sizeof(A) == sizeof(B));
  A a;
  std::memcpy(static_cast<void*>(&a), &b, sizeof a);
  return a;
}
inline float4 operator*(float a, float4 b) { return float4(a) * b; }
inline float4 operator*(float4 a, float b) { return a * float4(b); }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float4 floor(float4 a) { return {std::floor(a.x), std::floor(a.y), std::floor(a.z), std::floor(a.w)}; }
#ifndef _LIBCPP_VERSION  // libc++ (macOS) has this one in <math.h>
inline float floor(float a) { return std::floor(a); }
#endif
inline uint min(uint a, uint b) { return a < b ? a : b; }

struct uint3 {
  uint x, y, z;
};
struct Simd {
  float v[32];
  std::barrier<> b{32};
};
inline float simd_sum_(Simd& s, uint lane, float v) {
  s.v[lane] = v;
  s.b.arrive_and_wait();
  float t = 0.0f;
  for (int i = 0; i < 32; i++) t += s.v[i];
  s.b.arrive_and_wait();
  return t;
}
#define simd_sum(v) simd_sum_(simd_, thread_index_in_simdgroup, v)
