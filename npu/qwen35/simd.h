// Float32 arithmetic on 32 lanes, built from bfloat16 products.
#pragma once
#include <aie_api/aie.hpp>
#include "layout.h"
#define ROLLED _Pragma("clang loop unroll(disable)")               // the program memory is almost full
#define INLINE static inline __attribute__((always_inline))
#define INLINE_MEMBER __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
#define SMALL __attribute__((minsize))
using B = aie::vector<bfloat16, 32>;
using B64 = aie::vector<bfloat16, 64>;
using F = aie::vector<float, 32>;
using I = aie::vector<int32, 32>;
using A = aie::accum<accfloat, 32>;
using A64 = aie::accum<accfloat, 64>;
struct D { B hi, lo; };                                            // hi + lo keeps 16 significant bits
INLINE B all(float v) { return aie::broadcast<bfloat16, 32>(bfloat16(v)); }
INLINE A acc(const F &v) {
  A a;
  a.from_vector(v);
  return a;
}
INLINE F at(const float *p) { return aie::load_v<32>(p); }
INLINE A load(const float *p) { return acc(at(p)); }
INLINE D split(const A &a) {
  D d;
  d.hi = a.to_vector<bfloat16>();
  d.lo = A(aie::msc(a, d.hi, all(1.0f))).to_vector<bfloat16>();
  return d;
}
INLINE A mac(A s, const D &a, const D &b) {
  s = aie::mac(s, a.hi, b.hi);
  s = aie::mac(s, a.hi, b.lo);
  return aie::mac(s, a.lo, b.hi);
}
INLINE A mul(const D &a, const D &b) {
  A r = aie::mul(a.hi, b.hi);
  r = aie::mac(r, a.hi, b.lo);
  return aie::mac(r, a.lo, b.hi);
}
INLINE A mul(const D &a, const B &b) { return aie::mac(A(aie::mul(a.hi, b)), a.lo, b); }
INLINE A plus(const A &a, float v) { return aie::add(a, aie::broadcast<float, 32>(v)); }
INLINE F repeat(float v) { return aie::broadcast<float, 32>(v); }
INLINE v64accfloat join(const A &a, const A &b) { return A64(aie::concat(a, b)); }

// Functions that are called and not inlined. Vectors of these types travel in registers.
NOINLINE SMALL void copy(const void *from, void *to, int bytes) {
  const int32 *__restrict a = (const int32 *)from;
  int32 *__restrict b = (int32 *)to;
  for (int i = 0; i < bytes / 64; i++) chess_prepare_for_pipelining {
    aie::store_v(b, aie::load_v<16>(a));
    a += 16;
    b += 16;
  }
}
NOINLINE SMALL void clear(void *to, int bytes) {
  for (int i = 0; i < bytes / 64; i++) aie::store_v((float *)to + i * 16, aie::zeros<float, 16>());
}
NOINLINE SMALL float total_of(v32float v) { return aie::reduce_add(F(v)); }
NOINLINE SMALL v32float times_of(v32float a, v32float b) { return mul(split(acc(F(a))), split(acc(F(b)))).to_vector<float>(); }
INLINE F times(const F &a, const F &b) { return F(times_of(a, b)); }
template <int N> NOINLINE SMALL float dot(const float *a, const float *b) {
  A s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < N; i += 32) s = mac(s, split(load(a + i)), split(load(b + i)));
  return total_of(s.to_vector<float>());
}
// 1 / sqrt(s)
NOINLINE SMALL v32float inverse_root_of(v32float s) {
  const D m = split(acc(F(s)));
  D y = split(acc(aie::sub(aie::broadcast<int32, 32>(0x5f3759df), aie::downshift(F(s).cast_to<int32>(), 1)).cast_to<float>()));
  ROLLED for (int i = 0; i < 3; i++) {
    const D t = split(mul(m, split(mul(y, y))));
    A u = acc(repeat(1.5f));
    u = aie::msc(u, t.hi, all(0.5f));
    u = aie::msc(u, t.lo, all(0.5f));
    y = split(mul(y, split(u)));
  }
  return mul(y, all(1.0f)).to_vector<float>();
}
NOINLINE SMALL v32float inverse_of(v32float v) {                   // 1 / v for v > 0
  const F root = F(inverse_root_of(v));
  return times(root, root);
}
NOINLINE SMALL v32float inverse_rms_of(float squares, float share) { return inverse_root_of(plus(acc(times(repeat(squares), repeat(share))), kEps).to_vector<float>()); }
// 2^x for |x| <= 100. Larger numbers count as 100.
NOINLINE SMALL v32float power_of(v32float x) {
  const I bits = F(x).cast_to<int32>(), sign = aie::bit_and(bits, aie::broadcast<int32, 32>(int32(0x80000000)));
  const I size = aie::min(aie::bit_and(bits, aie::broadcast<int32, 32>(0x7fffffff)), aie::broadcast<int32, 32>(0x42c80000));
  const A a = acc(aie::bit_or(size, sign).cast_to<float>());
  const F shifted = plus(a, 12582912.0f).to_vector<float>();       // 1.5 * 2^23: the last bits are round(a)
  const I n = aie::sub(shifted.cast_to<int32>(), aie::broadcast<int32, 32>(0x4b400000));
  const D f = split(A(aie::sub(a, plus(acc(shifted), -12582912.0f).to_vector<float>())));
  const D y = split(mul(f, D{all(0.69140625f), all(0.0017395019f)}));
  static const float factor[5] = {1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  A p = acc(repeat(1.0f / 120));
  ROLLED for (int i = 0; i < 5; i++) p = plus(mul(split(p), y), factor[i]);
  return aie::add(p.to_vector<float>().cast_to<int32>(), aie::upshift(n, 23)).cast_to<float>();
}
// 1 + exp(-g). The sigmoid is 1 / that.
NOINLINE SMALL v32float below_sigmoid(v32float g) { return plus(acc(F(power_of(times(F(g), repeat(-1.4426950f))))), 1.0f).to_vector<float>(); }
NOINLINE SMALL v32float silu_of(v32float g) { return times(F(g), F(inverse_of(below_sigmoid(g)))); }
// 32 inputs of a product: bfloat16 numbers and -136 * their sum
NOINLINE SMALL void put_x(v32float v, void *x, float *sum) {
  const B y = acc(F(v)).to_vector<bfloat16>();
  aie::store_v((bfloat16 *)x, y);
  *sum = total_of(A(aie::mul(y, all(-136.0f))).to_vector<float>());
}
