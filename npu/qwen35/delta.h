// The delta nets, on cores 0 to 7. Core n has key heads n and n + 8 of the GGUF file with their value heads (n, n + 16) and (n + 8, n + 24). Both sets
// read the states and add the updates of the last run:
//     S = S * decay + k1 d1' + k2 d2',  sk = S' k,  sq = S' q          (one pass)
//     first token:   d = b (v - a sk),                    out = a sq + d (k.q)
//     second token:  sk = a1 sk + d1 (k1.k), sq = a1 sq + d1 (k1.q), then the same
// Set 0 returns the state of the first value head of a unit, set 1 that of the second one.
#pragma once
struct Pair { bfloat16 hi[32], lo[32]; };                          // 32 numbers
struct Mine {
  float take[2][6][128];                                           // [unit]: products for q, k, v, v, z, z. Later the unit vectors q, k and the values
  float past[4][512];                                              // products of the tokens before, for the convolution: a ring
  Pair d[2][2][4], row[4][4];                                      // d: [value head][token], row: k1, k2, k, q
  float sums[2][2][128];                                           // [value head][sk, sq], later [d, out]
  float ready_sum[16];
  bfloat16 ready[512];                                             // inputs of the output projection
  float norm[128], a[2], b[2], ab[2], decay[2], pad[8];            // ab: -a * b, decay: minus 1
};
INLINE Mine &mine(Core &c) { return *(Mine *)c.special; }
INLINE float *past(Core &c, int i) { return mine(c).past[(c.init.tokens + i) & 3]; }

INLINE A64 mac(A64 s, const Pair *a, const B64 &hi, const B64 &lo) {
  const B64 h = aie::concat(aie::load_v<32>(a[0].hi), aie::load_v<32>(a[1].hi));
  s = aie::mac(s, h, hi);
  s = aie::mac(s, h, lo);
  return aie::mac(s, B64(aie::concat(aie::load_v<32>(a[0].lo), aie::load_v<32>(a[1].lo))), hi);
}
// a * b + c
NOINLINE SMALL float product_of(float a, float b, float c) { return aie::add(acc(times(repeat(a), repeat(b))), repeat(c)).template to_vector<float>()[0]; }
// to = to * a + v * w
NOINLINE SMALL void blend(float *to, float a, const float *v, float w) {
  const D s = split(acc(repeat(a))), t = split(acc(repeat(w)));
  for (int i = 0; i < 128; i += 32) aie::store_v(to + i, mac(mul(split(load(to + i)), s), split(load(v + i)), t).to_vector<float>());
}
NOINLINE SMALL void parts(const float *v, Pair *to) {
  for (int i = 0; i < 4; i++) {
    const D d = split(load(v + i * 32));
    aie::store_v(to[i].hi, d.hi), aie::store_v(to[i].lo, d.lo);
  }
}
// v = v * scale / |v|
NOINLINE SMALL void unit(float *v, float scale, Pair *to) {
  blend(v, product_of(F(inverse_rms_of(dot<128>(v, v), 1.0f))[0], scale, 0.0f), v, 0.0f);
  parts(v, to);
}
NOINLINE SMALL void take_products(Core &c, const Block *b) {
  if ((c.round & 1) != c.core >> 2) return;
  const int u = c.round >> 1;
  b += (c.core & 3) * 4;
  ROLLED for (int i = 0; i < 4; i++) copy(b[i].wide, mine(c).take[u & 1][u >> 1] + i * 32, 128);
}
NOINLINE SMALL void keep_products(Core &c) { copy(mine(c).take[c.arg], past(c, 2 + c.set), 2048); }
// The first chunk of a unit: what the last run left, and most of the products of the tokens before
NOINLINE SMALL void start_unit(Core &c, int32 *chunk) {
  Mine &m = mine(c);
  Tail *const first = (Tail *)chunk, *const second = (Tail *)(chunk + 512);
  const bool two = c.init.tokens > 1;
  parts(first->k, m.row[0]);
  parts(second->k, m.row[1]);
  ROLLED for (int h = 0; h < 2; h++) {
    const float a = two ? second->a[h] : 1.0f;
    blend(first->d[h], a, first->d[h], 0.0f);
    blend(second->d[h], two ? 1.0f : 0.0f, second->d[h], 0.0f);
    parts(first->d[h], m.d[h][0]);
    parts(second->d[h], m.d[h][1]);
    m.decay[h] = product_of(first->a[h], a, -1.0f);
  }
  copy(chunk + 1024, m.past[2], 4096);
  copy(chunk + 2048, m.past[0], 1024);
  keep_products(c);
  c.linked = past(c, 2);                                           // the second token needs the products of the first one
}
// log2(v) for v >= 1: y += (v / 2^y - 1) / ln 2
NOINLINE SMALL v32float log2_of(v32float v) {
  const I bits = aie::downshift(aie::sub(F(v).cast_to<int32>(), aie::broadcast<int32, 32>(0x3f800000)), 10);
  F y = times(plus(acc(aie::add(bits, aie::broadcast<int32, 32>(0x4b400000)).cast_to<float>()), -12582912.0f).to_vector<float>(), repeat(1.0f / 8192));
  ROLLED for (int i = 0; i < 3; i++) {
    const F more = plus(acc(times(F(v), F(power_of(aie::neg(y))))), -1.0f).to_vector<float>();
    y = A(aie::add(acc(times(more, repeat(1.4426950f))), y)).to_vector<float>();
  }
  return y;
}
// The second one: the convolution, and the factors a = (1 + exp(x + bias)) ^ rate, b = sigmoid(x). The products for a have the other sign.
// c.own: three parts of the products for a and b, [unit][a, b][value head]
NOINLINE SMALL void start_pass(Core &c, const int32 *chunk) {
  Mine &m = mine(c);
  const UnitHead &from = *(const UnitHead *)((const uint8_t *)chunk - kChunkBytes);
  if (c.init.tokens < 2) copy(chunk, m.past[0] + 256, 1024);
  copy(from.old[1], m.past[1], 2048);
  keep_products(c);
  float *const y = m.take[c.arg][0];
  for (int i = 0; i < 512; i += 32) {
    A s = aie::zeros<accfloat, 32>();
    ROLLED for (int j = 0; j < 4; j++) {
      const D v = split(load(past(c, c.set + j - 1) + i));
      const B w = aie::load_v<32>((const bfloat16 *)from.conv[j] + i);
      s = aie::mac(s, v.hi, w);
      s = aie::mac(s, v.lo, w);
    }
    aie::store_v(y + i, F(silu_of(s.to_vector<float>())));
  }
  alignas(64) float a[32], b[32];
  const F x = A(aie::add(aie::add(load(c.own), aie::load_unaligned_v<32>(c.own + 8, 8)), aie::load_unaligned_v<32>(c.own + 16, 8))).to_vector<float>();
  const F s = F(below_sigmoid(A(aie::sub(acc(x), at(from.bias))).to_vector<float>()));
  aie::store_v(b, F(inverse_of(s)));
  aie::store_v(a, F(power_of(times(at(from.rate), F(log2_of(s))))));
  ROLLED for (int h = 0; h < 2; h++) {
    const int i = c.arg * 4 + h;
    m.a[h] = a[i], m.b[h] = b[i + 2], m.ab[h] = product_of(-a[i], b[i + 2], 0.0f);
  }
  copy(from.norm, m.norm, 512);
  clear(m.sums, sizeof(m.sums));
  unit(y + 128, 1.0f, m.row[2]);
  unit(y, 0.08838834764831845f, m.row[3]);
  c.linked = c.set ? (float *)m.d : (float *)m.row;                // the tail of the first token
}
// 8 rows of a head and 64 of its columns: the state before the last run becomes the one before this run
NOINLINE void pass(const float *__restrict s, float *__restrict to, int step, const bfloat16 *__restrict row, const Pair *__restrict d, float decay, float *__restrict sums) {
  A64 sk = A64(aie::load_v<64>(sums)), sq = A64(aie::load_v<64>(sums + 128));
  const B64 one = aie::broadcast<bfloat16, 64>(bfloat16(1.0f));
  const D e = split(acc(repeat(decay)));
  const B64 less = aie::concat(e.hi, e.hi), least = aie::concat(e.lo, e.lo);
  for (int i = 0; i < 8; i++) chess_prepare_for_pipelining chess_loop_range(8, 8) {
    const auto factor = [&](int j) INLINE_MEMBER { return aie::broadcast<bfloat16, 64>(row[j * 32]); };  // high and low part of k1, k2, k and q
    A64 x = A64(aie::load_v<64>(s));
    const B64 old = x.to_vector<bfloat16>(), rest = A64(aie::msc(x, old, one)).to_vector<bfloat16>();
    x = aie::mac(x, old, less);
    x = aie::mac(x, old, least);
    x = aie::mac(x, rest, less);
    x = mac(x, d, factor(0), factor(1));
    x = mac(x, d + 4, factor(8), factor(9));
    aie::store_v(to, x.to_vector<float>());
    const B64 hi = x.to_vector<bfloat16>(), lo = A64(aie::msc(x, hi, one)).to_vector<bfloat16>();
    sk = aie::mac(sk, hi, factor(16));
    sk = aie::mac(sk, hi, factor(17));
    sk = aie::mac(sk, lo, factor(16));
    sq = aie::mac(sq, hi, factor(24));
    sq = aie::mac(sq, hi, factor(25));
    sq = aie::mac(sq, lo, factor(24));
    s += 64, to += step, row++;
  }
  aie::store_v(sums, sk.to_vector<float>());
  aie::store_v(sums + 128, sq.to_vector<float>());
}
// The change d of the state, the output and the inputs of the output projection: norm(out) * silu(z)
NOINLINE SMALL void settle(Core &c) {
  Mine &m = mine(c);
  const Tail &link = *(const Tail *)m.d;                           // of the first token, for the second one
  Tail &t = *(Tail *)m.row;
  const float *const q = m.take[c.arg][0], *const k = q + 128;
  copy(k, t.k, 512);
  ROLLED for (int h = 0; h < 2; h++) {
    float *const d = m.sums[h][0], *const out = m.sums[h][1];
    if (c.set) {
      blend(d, link.a[h], link.d[h], dot<128>(link.k, k));
      blend(out, link.a[h], link.d[h], dot<128>(link.k, q));
    }
    blend(d, m.ab[h], k + 128 + h * 128, m.b[h]);
    blend(out, m.a[h], d, dot<128>(k, q));
    copy(d, t.d[h], 512);
    t.a[h] = m.a[h];
    const F s = F(inverse_rms_of(dot<128>(out, out), 1.0f / 128));
    ROLLED for (int i = 0; i < 4; i++) {
      const int to = (c.arg * 2 + h) * 4 + i;
      put_x(times(times(times(at(out + i * 32), at(m.norm + i * 32)), s), F(silu_of(at(k + 384 + h * 128 + i * 32)))), m.ready + to * 32, m.ready_sum + to);
    }
  }
}
extern "C" {
// One half of the columns of a chunk with 8 rows
SMALL void NAME(take_state)(int32 *state, int32_t i, int32_t half, const int32 *chunk, int32 *to) {
  Core &c = *(Core *)state;
  Mine &m = mine(c);
  alignas(64) float idle[64];
  ROLLED for (int h = 0; h < 2; h++) {
    const bool own = h == c.set;
    pass((const float *)chunk + half * 1024 + h * 512, own ? (float *)to : idle, own ? 64 : 0, m.row[0][i >> 2].hi + (i & 3) * 8, &m.d[h][0][half * 2], m.decay[h], m.sums[h][0] + half * 64);
  }
  if (i + half == 16 && c.set == 0) settle(c);
}
SMALL void NAME(leave)(int32 *state, int32_t i, int32 *to) {
  Core &c = *(Core *)state;
  copy(i == 0 ? (const float *)mine(c).row : past(c, c.set + (i == 1 ? 2 : 0)), to, i == 0 ? sizeof(Tail) : 2048);
}
}
