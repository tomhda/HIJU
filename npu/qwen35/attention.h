// The attention, on cores 8 to 15. Two of them share a head of the keys: each one reads every other block of 32 positions and computes all query heads for them.
// A block has three chunks: what is left of the keys behind 8 bits, the keys, the values. query = rotated query / sqrt(256) / ln 2.
// The tokens whose keys are not in the memory yet are computed with float32 values here. The zero of all scores is the score of the token itself.
#pragma once
using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
struct Mine {
  float query[kQueries][kHead], gate[kQueries][kHead];             // later query: the values of the tokens that are not in the memory
  float own[kSets][2][kHead];                                      // key and value of the tokens of this run
  alignas(64) int32_t queries[kHead / 8 * 18];                     // [32 of 8 numbers] tiles, see tiles()
  alignas(64) int32_t weights[4 * 18];                             // [4 of 8 positions] tiles
  alignas(64) float rows[kHead / 8][64];                           // [32 of 8 numbers][rows of a tile][8]: weights * values
  float score[4][64], weight[kQueries][32], total[kQueries][32];   // total: 32 parts of the sum of the weights
  float factor[32], top[16];
};
INLINE Mine &mine(Core &c) { return *(Mine *)c.special; }
INLINE F eights(const float *p, int step) {                        // 4 times 8 numbers
  return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + step), aie::load_v<8>(p + 2 * step), aie::load_v<8>(p + 3 * step));
}
NOINLINE SMALL void take_products(Core &c, const Block *b) {
  Mine &m = mine(c);
  const int kv = c.core - kHalf >> 1, r = c.round;
  float *to = (r < 8 ? m.query : m.gate)[(r & 1) * 2];
  int count = 16;
  if (r < 16) {
    if ((r >> 1 & 3) != kv) return;
  } else {
    if ((r & 1) != kv >> 1) return;
    to = m.own[c.set][r >> 1 & 1], count = 8, b += (kv & 1) * 8;
  }
  ROLLED for (int i = 0; i < count; i++) copy(b[i].wide, to + i * 32, 128);
}
// v = rotated normal(v) * weight
NOINLINE SMALL void prepare(const Core &c, float *v, const float *weight) {
  const F k = F(inverse_rms_of(dot<kHead>(v, v), 1.0f / kHead));
  for (int i = 0; i < kHead; i += 32) aie::store_v(v + i, times(times(at(v + i), at(weight + i)), k));
  const F a = at(v), b = at(v + 32), p = at(c.init.cos), q = at(c.init.sin);
  aie::store_v(v, A(aie::sub(acc(times(a, p)), times(b, q))).to_vector<float>());
  aie::store_v(v + 32, A(aie::add(acc(times(b, p)), times(a, q))).to_vector<float>());
}
// bfp16 tiles whose rows are 8 numbers of a query head and what is left of them behind 8 bits, for four heads that are `step` apart
NOINLINE SMALL void tiles(const float *from, int step, int count, int32_t *to) {
  alignas(64) float unit[64];
  clear(unit, sizeof(unit));
  ROLLED for (int i = 0; i < 64; i += 9) unit[i] = 1.0f;
  const v64bfp16ebs8 one = to_v64bfp16ebs8(v64accfloat(A64(aie::load_v<64>(unit))));
  const auto none = aie::zeros<float, 8>();
  Out out((bfp16ebs8 *)to);
  const auto two = [&](const float *a, const auto &b, const auto &c) INLINE_MEMBER { return acc(aie::concat(aie::load_v<8>(a), b, aie::load_v<8>(a + step), c)); };
  for (int i = 0; i < count; i++, from += 8) {
    const v64accfloat all_of = join(two(from, none, none), two(from + 2 * step, none, none));
    const auto l = A64(msc_8x8_8x8T(to_v64bfp16ebs8(all_of), one, all_of)).to_vector<float>();
    out.push(to_v64bfp16ebs8(join(two(from, l.template extract<8>(0), l.template extract<8>(2)), two(from + 2 * step, l.template extract<8>(4), l.template extract<8>(6)))));
  }
}
NOINLINE void add_scores(const int32_t *queries, const int32 *keys, float *to) {
  A64 s0 = A64(aie::load_v<64>(to)), s1 = A64(aie::load_v<64>(to + 64)), s2 = A64(aie::load_v<64>(to + 128)), s3 = A64(aie::load_v<64>(to + 192));
  In q((const bfp16ebs8 *)queries), k((const bfp16ebs8 *)keys);
  for (int i = 0; i < kHead / 8; i++) chess_prepare_for_pipelining {
    const v64bfp16ebs8 a = q.pop();
    const v64bfp16ebs8 b0 = k.pop(), b1 = k.pop(), b2 = k.pop(), b3 = k.pop();
    s0 = mac_8x8_8x8T(a, b0, s0);
    s1 = mac_8x8_8x8T(a, b1, s1);
    s2 = mac_8x8_8x8T(a, b2, s2);
    s3 = mac_8x8_8x8T(a, b3, s3);
  }
  aie::store_v(to, s0.to_vector<float>());
  aie::store_v(to + 64, s1.to_vector<float>());
  aie::store_v(to + 128, s2.to_vector<float>());
  aie::store_v(to + 192, s3.to_vector<float>());
}
NOINLINE void add_values(const int32_t *weights, const int32 *values, float *rows) {
  In w((const bfp16ebs8 *)weights), v((const bfp16ebs8 *)values);
  const v64bfp16ebs8 p0 = w.pop(), p1 = w.pop(), p2 = w.pop(), p3 = w.pop();
  for (int i = 0; i < kHead / 8; i++) chess_prepare_for_pipelining {
    A64 o = A64(aie::load_v<64>(rows));
    o = mac_8x8_8x8T(p0, v.pop(), o);
    o = mac_8x8_8x8T(p1, v.pop(), o);
    o = mac_8x8_8x8T(p2, v.pop(), o);
    o = mac_8x8_8x8T(p3, v.pop(), o);
    aie::store_v(rows, o.to_vector<float>());
    rows += 64;
  }
}
NOINLINE SMALL void start_attention(Core &c, const int32 *chunk) {
  Mine &m = mine(c);
  const AttentionTail &t = *(const AttentionTail *)chunk;
  prepare(c, m.own[c.set][0], t.key);
  ROLLED for (int q = 0; q < kQueries; q++) prepare(c, m.query[q], t.query);
  tiles(m.query[0], kHead, kHead / 8, m.queries);
  c.linked = m.own[0][0];                                          // the second token sees the first one
}
NOINLINE SMALL void own_tokens(Core &c) {
  Mine &m = mine(c);
  clear(m.rows, sizeof(m.rows));
  clear(m.total, sizeof(m.total));
  ROLLED for (int q = 0; q < kQueries; q++) {
    alignas(64) float loose[kHead];
    clear(loose, sizeof(loose));
    m.top[q] = dot<kHead>(m.query[q], m.own[c.set][0]);
    ROLLED for (int k = c.core & 1 ? -1 : c.set; k >= 0; k--) {
      const F p = F(power_of(A(aie::sub(acc(repeat(dot<kHead>(m.query[q], m.own[k][0]))), repeat(m.top[q]))).to_vector<float>()));
      m.total[q][k] = p[0];
      for (int i = 0; i < kHead; i += 32) aie::store_v(loose + i, mac(load(loose + i), split(load(m.own[k][1] + i)), split(acc(repeat(p[0])))).to_vector<float>());
    }
    copy(loose, m.query[q], sizeof(loose));
  }
}
NOINLINE SMALL void take_keys(Core &c, const int32 *piece) {
  Mine &m = mine(c);
  const int kind = c.kind, count = c.init.position - (c.column * 2 + (c.core & 1)) * 32;
  if (kind == kPieces - 1) c.kind = 0, c.column++;
  else c.kind++;
  if (count <= 0) return;
  if (kind == 2) return add_values(m.weights, piece, m.rows[0]);
  if (kind == 0) clear(m.score, sizeof(m.score));
  add_scores(m.queries, piece, m.score[0]);
  if (kind == 0) return;
  const uint32_t seen = count >= 32 ? 0xffffffffu : (1u << count) - 1;
  ROLLED for (int q = 0; q < kQueries; q++) {
    const float *s = m.score[0] + q * 16;
    const A sum = aie::sub(aie::add(acc(eights(s, 64)), eights(s + 8, 64)), repeat(m.top[q]));
    const F p = aie::select(aie::zeros<float, 32>(), F(power_of(sum.to_vector<float>())), aie::mask<32>::from_uint32(seen));
    aie::store_v(m.weight[q], p);
    aie::store_v(m.total[q], A(aie::add(load(m.total[q]), p)).to_vector<float>());
  }
  tiles(m.weight[0], 32, 4, m.weights);
}
// 32 numbers of a query head, times the sigmoid of the gate and 1 / the sum of all weights
NOINLINE SMALL void make_attended(Core &c, int i, Block *b) {
  Mine &m = mine(c);
  const int n = c.round * 4 + i, q = n >> 3, part = n & 7;
  const float *rows = m.rows[part * 4] + q * 16;
  const F sum = A(aie::add(aie::add(acc(eights(rows, 64)), eights(rows + 8, 64)), at(m.query[q] + part * 32))).to_vector<float>();
  aie::store_v(b->wide, times(times(sum, repeat(m.factor[q])), F(inverse_of(below_sigmoid(at(m.gate[q] + part * 32))))));
}
