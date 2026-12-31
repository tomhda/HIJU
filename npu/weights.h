// The products with the weights, for a core that computes one token. Include simd.h of the program first
#pragma once

// 32 rows x 512 columns. Weights are q + 8 in 4 bits; 0x43qq is exactly 128 + q in bfloat16. `first`: start from 0
static __attribute__((noinline)) void product(const bfloat16 *__restrict x, const float *__restrict sums, const uint8_t *__restrict w, bool first, float *__restrict out) {
  const aie::vector<uint8, 64> top = aie::broadcast<uint8, 64>(0x43);
  const B one = all(1.0f);
  A t = first ? A(aie::zeros<accfloat, 32>()) : load(out);
  for (int b = 0; b < 16; b++) {
    const B scale = aie::load_v<32>((const bfloat16 *)w);
    w += 64;
    A s = acc(aie::broadcast<float, 32>(sums[b]));
    for (int i = 0; i < 8; i++) chess_prepare_for_pipelining {
      const aie::vector<uint4, 128> q = aie::load_v<64>(w).template cast_to<uint4>();
      const auto [a0, a1] = aie::interleave_zip(q.template extract<64>(0).unpack(), top, 1);
      const auto [a2, a3] = aie::interleave_zip(q.template extract<64>(1).unpack(), top, 1);
      s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
      s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
      s = aie::mac(s, a2.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[2]));
      s = aie::mac(s, a3.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[3]));
      x += 4;
      w += 64;
    }
    const B hi = s.to_vector<bfloat16>();
    s = aie::msc(s, hi, one);
    t = aie::mac(t, hi, scale);
    t = aie::mac(t, s.to_vector<bfloat16>(), scale);
  }
  aie::store_v(out, t.to_vector<float>());
}

// 64 rows x 512 columns with 2-bit weights a = 0..3. They become 4 * a + 2 in 4 bits: -6, -2, 2 or 6 plus 8.
static __attribute__((noinline)) void coarse_product(const bfloat16 *__restrict x, const float *__restrict sums, const uint8_t *__restrict w, bool first, float *__restrict out) {
  using Bytes = aie::vector<uint8, 64>;
  const Bytes top = aie::broadcast<uint8, 64>(0x43), keep = aie::broadcast<uint8, 64>(0xcc), middle = aie::broadcast<uint8, 64>(0x22);
  const B one = all(1.0f);
  A t0 = first ? A(aie::zeros<accfloat, 32>()) : load(out), t1 = first ? A(aie::zeros<accfloat, 32>()) : load(out + 32);
  const auto four = [&](A s, const Bytes &bits, const bfloat16 *x) __attribute__((always_inline)) {
    const aie::vector<uint4, 128> q = aie::bit_or(aie::bit_and(bits, keep), middle).template cast_to<uint4>();
    const auto [a0, a1] = aie::interleave_zip(q.template extract<64>(0).unpack(), top, 1);
    const auto [a2, a3] = aie::interleave_zip(q.template extract<64>(1).unpack(), top, 1);
    s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
    s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
    s = aie::mac(s, a2.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[2]));
    return A(aie::mac(s, a3.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[3])));
  };
  const auto add = [&](A t, A s, const uint8_t *scales) __attribute__((always_inline)) {
    const B scale = aie::load_v<32>((const bfloat16 *)scales), hi = s.to_vector<bfloat16>();
    t = aie::mac(t, hi, scale);
    return A(aie::mac(t, A(aie::msc(s, hi, one)).to_vector<bfloat16>(), scale));
  };
  for (int b = 0; b < 8; b++) {
    const uint8_t *scales = w;
    w += 128;
    A s0 = acc(aie::broadcast<float, 32>(sums[2 * b] + sums[2 * b + 1])), s1 = s0;
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      const Bytes bits = aie::load_v<64>(w);
      s0 = four(s0, aie::upshift(bits.cast_to<int32>(), 2).cast_to<uint8>(), x);
      s1 = four(s1, bits, x);
      x += 4;
      w += 64;
    }
    t0 = add(t0, s0, scales);
    t1 = add(t1, s1, scales + 64);
  }
  aie::store_v(out, t0.to_vector<float>());
  aie::store_v(out + 32, t1.to_vector<float>());
}
