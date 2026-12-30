// Decoding with one run for all layers. Two sets of 16 cores compute one token each. Each core multiplies its own rows; every core receives all results of
// its set and keeps a full copy of the residual, so norms, SiLU, short convolutions and attention need no other device. The work of a core is a sequence
// of phases: in each one it takes chunks from its stream, then sends blocks and takes those of all cores (decode_graph.py).
// Attention: kShare cores share a head of the keys. Each one reads every kShare-th block of 32 positions and computes all query heads for them.
// The keys and values have the format of prefill.cc, with another 8 bits (kKeyPieces). query = rotated query / sqrt(128) / ln 2.
// Qwen3, where the first token gets most of the attention: key = (rotated key - shift) / even, and the query * even. shift: the key of the second token.
// The tokens whose keys are not in the memory yet, and this first token, are computed with float32 values here.
#include "layout.h"
#define ROLLED _Pragma("clang loop unroll(disable)")               // the program memory is almost full
#define SHARED static __attribute__((noinline))
#define SMALL __attribute__((minsize))
#if SMALL_CODE                                                      // see shape.py
#define CALLED NOINLINE
#define CALLED_SMALL NOINLINE SMALL
#define SMALLER SMALL
#else                                                               // faster
#define CALLED INLINE
#define CALLED_SMALL INLINE
#define SMALLER
#endif
#include "pair.h"
#include "weights.h"

using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int kQueries = kHeads / kKv, kFirstToken = kSets, kOwn = kSets + kFirstApart;  // kFirstToken: place of the first token behind the new ones
constexpr int kOwnParts = 2 * kHead / 32;

enum { kInit, kRounds, kPrepare, kKeys, kPlain };
struct Core {
  int32_t chunks, links, blocks;                                   // of this phase. decode_graph.py reads them
  int32_t phase, round, row, column, stages, core, set;
  float *h, *own;
  int32 *narrow, *wide;
  alignas(64) Stage stage;
  Turn turn;
  float squares[32];                                               // their sum is that of the residual
  float post[kPostNorms ? 32 : 0];                                 // its sum is that of the products, for the post norm
};
struct Attention {                                                 // it uses the memory of the wide x
  alignas(64) Stage next;
  float query[kQueries][kHead], key[kOwn][kHead], value[kOwn][kHead];
  alignas(64) int32_t queries[kHead / 8 * 18];                     // [16 of 8 numbers] tiles, see tiles()
  alignas(64) int32_t weights[4 * 18];                             // [4 of 8 positions] tiles
  alignas(64) float rows[kHead / 8][64];                           // [16 of 8 numbers][rows of a tile][8]: weights * values
  float loose[kQueries][kHead];                                    // the same for the tokens that are not in the memory
  float score[4][64], weight[kQueries][32], total[kQueries][32];   // total: 32 parts of the sum of the weights
  float top[16];
  alignas(64) float gate[kGates ? 32 : 0];                         // of all query heads. Later 1 + exp(-gate), a factor of the sum of the weights
};
static_assert(sizeof(Attention) <= kWideBytes && sizeof(Core) == (kSlides ? 1216 : 832));

INLINE F eights(const float *p, int step) {                        // 4 times 8 numbers
  return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + step), aie::load_v<8>(p + 2 * step), aie::load_v<8>(p + 3 * step));
}
INLINE A mac(A s, const D &a, const D &b) {
  s = aie::mac(s, a.hi, b.hi);
  s = aie::mac(s, a.hi, b.lo);
  return aie::mac(s, a.lo, b.hi);
}
CALLED_SMALL float total_of(v32float v) { return aie::reduce_add(F(v)); }
NOINLINE SMALL float dot(const float *a, const float *b) {
  A s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < kHead; i += 32) s = mac(s, split(load(a + i)), split(load(b + i)));
  return total_of(s.to_vector<float>());
}
// Functions that are called and not inlined. Vectors of these types travel in registers.
CALLED v32float times_of(v32float a, v32float b) { return mul(split(acc(F(a))), split(acc(F(b)))).to_vector<float>(); }
INLINE F times(const F &a, const F &b) { return F(times_of(a, b)); }
NOINLINE SMALL float weight_sum(v32bfloat16 x) { return total_of(A(aie::mul(B(x), all(-136.0f))).to_vector<float>()); }
INLINE F whole(const D &a) { return mul(a, all(1.0f)).to_vector<float>(); }
INLINE F repeat(float v) { return aie::broadcast<float, 32>(v); }
NOINLINE SMALL v32float inverse_rms_of(v32float squares) { return whole(inverse_rms(F(squares))); }
// 1 / v for v >= 1, from the function that the norms need anyway: 1 / sqrt(squares / kDim + kEps)
NOINLINE SMALL v32float inverse_of(v32float v) {
  const F root = inverse_rms_of(times(v, repeat(kDim)));
  return times(root, root);
}
INLINE F one_over(const F &v) { return F(inverse_of(v)); }
INLINE F at(const float *p) { return aie::load_v<32>(p); }
// v = rotated normal(v) * weight
NOINLINE SMALL void prepare(float *v, const float *weight, const Core &c) {
  const bool half = kSlides && c.stage.attention == 1;             // see kAngles
  const F k = inverse_rms_of(times(repeat(dot(v, v)), repeat(float(kDim) / kHead)));
  for (int i = 0; i < kHead; i += 32) aie::store_v(v + i, times(times(at(v + i), at(weight + i)), k));
  const float *cos = c.turn.cos + (half ? 64 : 0), *sin = c.turn.sin + (half ? 64 : 0);
  for (int i = 0; i < (half ? 32 : 64); i += 32) {
    const F a = at(v + i), b = at(v + kHead / 2 + i), p = at(cos + i), q = at(sin + i);
    aie::store_v(v + i, A(aie::sub(acc(times(a, p)), times(b, q))).to_vector<float>());
    aie::store_v(v + kHead / 2 + i, A(aie::add(acc(times(b, p)), times(a, q))).to_vector<float>());
  }
}
// 2^x for |x| <= 100. Larger numbers count as 100.
NOINLINE v32float power_of(v32float x) {
  const I bits = F(x).cast_to<int32>(), sign = aie::bit_and(bits, aie::broadcast<int32, 32>(int32(0x80000000)));
  const I size = aie::min(aie::bit_and(bits, aie::broadcast<int32, 32>(0x7fffffff)), aie::broadcast<int32, 32>(0x42c80000));
  const A a = acc(aie::bit_or(size, sign).cast_to<float>());
  const F shifted = plus(a, 12582912.0f).to_vector<float>();       // 1.5 * 2^23: the last bits are round(a)
  const I n = aie::sub(shifted.cast_to<int32>(), aie::broadcast<int32, 32>(0x4b400000));
  const D f = split(A(aie::sub(a, plus(acc(shifted), -12582912.0f).to_vector<float>())));
  const D y = split(mul(f, D{all(0.69140625f), all(0.0017395019f)}));
  A p = plus(mul(y, all(1.0f / 120)), 1.0f / 24);
  p = plus(mul(split(p), y), 1.0f / 6);
  p = plus(mul(split(p), y), 0.5f);
  p = plus(mul(split(p), y), 1.0f);
  p = plus(mul(split(p), y), 1.0f);
  return aie::add(p.to_vector<float>().cast_to<int32>(), aie::upshift(n, 23)).cast_to<float>();
}
INLINE F power(const F &x) { return F(power_of(x)); }
// bfp16 tiles whose rows are 8 numbers of a query head, what is left of them behind 8 bits, and the same for the next head. The heads are `step` apart.
NOINLINE SMALL void tiles(const float *from, int step, int count, int32_t *to) {
  alignas(64) float unit[64] = {};
  for (int i = 0; i < 64; i += 9) unit[i] = 1.0f;
  const v64bfp16ebs8 one = to_v64bfp16ebs8(v64accfloat(A64(aie::load_v<64>(unit))));
  const auto none = aie::zeros<float, 8>();
  Out out((bfp16ebs8 *)to);
  const auto two = [&](const float *a, const auto &b, const auto &c) INLINE_MEMBER {
    return acc(aie::concat(aie::load_v<8>(a), b, aie::load_v<8>(a + step), c));
  };
  for (int i = 0; i < count; i++, from += 8) {
    A low = aie::zeros<accfloat, 32>(), high = low;
    if constexpr (kQueries == 4) high = two(from + 2 * step, none, none);
    const v64accfloat all_of = join(two(from, none, none), high);
    const auto l = A64(msc_8x8_8x8T(to_v64bfp16ebs8(all_of), one, all_of)).to_vector<float>();
    low = two(from, l.template extract<8>(0), l.template extract<8>(2));
    if constexpr (kQueries == 4) high = two(from + 2 * step, l.template extract<8>(4), l.template extract<8>(6));
    out.push(to_v64bfp16ebs8(join(low, high)));
  }
}
NOINLINE SMALLER void add_scores(const int32_t *queries, const int32 *keys, float *to) {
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
NOINLINE SMALL void clear(float *to, int bytes) {
  for (int i = 0; i < bytes / 64; i++) aie::store_v(to + i * 16, aie::zeros<float, 16>());
}
NOINLINE SMALL void add_scaled(const float *v, float weight, float *to) {
  const D w = split(acc(aie::broadcast<float, 32>(weight)));
  for (int i = 0; i < kHead; i += 32) aie::store_v(to + i, mac(load(to + i), split(load(v + i)), w).to_vector<float>());
}
// 1 + exp(-g). The sigmoid is 1 / that.
NOINLINE SMALL v32float below_sigmoid(v32float g) { return plus(acc(power(times(F(g), repeat(-1.4426950f)))), 1.0f).to_vector<float>(); }
INLINE int32_t order(float v) {                                    // integers in the order of the numbers
  const int32_t i = std::bit_cast<int32_t>(v);
  return i ^ (i >> 31 & 0x7fffffff);
}


// ---------------------------------------------------------------- attention
// Take the queries, the key, the value and the gates of this core from the results of the products.
NOINLINE SMALL void take_inputs(const Core &c, int round, const Block *b) {
  constexpr int kKeyRounds = kKv * kHead / 512;                    // behind the rounds of the queries. The values follow, then the gates
  Attention &a = *(Attention *)c.wide;
  int count = kQueries * 4;                                        // blocks of 32 numbers
  float *to = a.query[0];
  if (round >= kMixedGroups) {
    round -= kMixedGroups, count = 4, to = a.key[c.set];
    if (round >= kKeyRounds) round -= kKeyRounds, to = a.value[c.set];
    if (kGates && round >= kKeyRounds) round -= kKeyRounds, count = 0, to = a.gate;
  }
  const int first = c.core / kShare * count - round * kCores;
  if (count == 0) count = 1;
  if (first < 0 || first >= kCores) return;
  ROLLED for (int i = 0; i < count; i++) aie::store_v(to + i * 32, aie::load_v<32>(b[first + i].wide));
}
NOINLINE SMALL void start_attention(const Core &c, const int32 *chunk) {
  Attention &a = *(Attention *)c.wide;
  const AttentionTail &t = *(const AttentionTail *)chunk;
  copy(&t.next, &a.next, sizeof(Stage));
  float *const key = a.key[c.set];
  prepare(key, t.key, c);
  if constexpr (kFirstApart) {
    copy(t.first_key, a.key[kFirstToken], kHead * 4);
    copy(t.first_value, a.value[kFirstToken], kHead * 4);
    for (int i = 0; i < kHead; i += 32) aie::store_v(key + i, A(aie::sub(load(key + i), aie::load_v<32>(t.shift + i))).to_vector<float>());
  }
  for (int q = 0; q < kQueries; q++) prepare(a.query[q], t.query, c);
  tiles(a.query[0], kHead, kHead / 8, a.queries);
  if constexpr (kGates) aie::store_v(a.gate, F(below_sigmoid(at(a.gate))));
}
// The tokens that are not in the memory. All cores of a head compute their scores: the highest one is the zero of all scores (Qwen3).
NOINLINE SMALL void own_tokens(const Core &c) {
  Attention &a = *(Attention *)c.wide;
  if constexpr (!kFirstApart) {                                    // the zero is the score of the token itself
    clear(a.rows[0], sizeof(a.rows) + sizeof(a.loose));
    clear(a.total[0], sizeof(a.total));
    ROLLED for (int q = 0; q < kQueries; q++) {
      a.top[q] = dot(a.query[q], a.key[c.set]);
      ROLLED for (int k = c.core % kShare ? -1 : c.set; k >= 0; k--) {
        const F p = power(A(aie::sub(acc(repeat(dot(a.query[q], a.key[k]))), repeat(a.top[q]))).to_vector<float>());
        a.total[q][k] = p[0];
        add_scaled(a.value[k], p[0], a.loose[q]);
      }
    }
    return;
  }
  // The places of the tokens that this core sees, and of those whose values it adds
  const uint32_t seen = (2u << c.set) - 1 | (kFirstApart && c.turn.position > 0 ? 1u << kFirstToken : 0);
  const uint32_t mine = seen & (c.core % 2 ? (1u << kFirstToken) - 1 : 1u << kFirstToken);
  clear(a.rows[0], sizeof(a.rows) + sizeof(a.loose));
  clear(a.total[0], sizeof(a.total));
  for (int q = 0; q < kQueries; q++) {
    alignas(64) float s[32], p[32];
    float top = 0;
    ROLLED for (int k = 0; k < kOwn; k++) {
      if (!(seen >> k & 1)) continue;
      s[k] = dot(a.query[q], a.key[k]);
      if (k == 0 || order(s[k]) > order(top)) top = s[k];
    }
    a.top[q] = top;
    aie::store_v(p, power(A(aie::sub(load(s), aie::broadcast<float, 32>(top))).to_vector<float>()));
    ROLLED for (int k = 0; k < kOwn; k++) {
      if (!(mine >> k & 1)) continue;
      a.total[q][k] = p[k];
      add_scaled(a.value[k], p[k], a.loose[q]);
    }
  }
}
// A piece for 32 positions. c.row: 0 the low parts of the keys, 1 the keys, 2 the values, 3 their low parts. c.column: how many positions came before, / 32
NOINLINE SMALL void take_keys(Core &c, const int32 *piece) {
  Attention &a = *(Attention *)c.wide;
  int from = (c.column * kShare + c.core % kShare) * 32;
  const int kind = c.row;
  if (kind == kKeyPieces - 1) c.row = 0, c.column++;
  else c.row++;
  if (kSlides) from += c.turn.from[c.stage.attention - 1];
  const int count = c.turn.position - from;
  if (count <= 0) return;
  uint32_t seen = (count >= 32 ? 0xffffffffu : (1u << count) - 1) & (kFirstApart && from == 0 ? 0xfffffffeu : 0xffffffffu);
  if (kSlides && c.stage.attention == 2) {
    const int old = count + c.set + 1 - kWindow;                   // so many of these positions are in front of the window
    if (old >= 32) return;
    if (old > 0) seen &= 0xffffffffu << old;
  }
  if (kind >= 2) return add_values(a.weights, piece, a.rows[0]);
  if (kind == 0) clear(a.score[0], sizeof(a.score));
  add_scores(a.queries, piece, a.score[0]);
  if (kind == 0) return;
  for (int q = 0; q < kQueries; q++) {
    const float *s = a.score[0] + q * 16;
    const A sum = aie::sub(aie::add(acc(eights(s, 64)), eights(s + 8, 64)), aie::broadcast<float, 32>(a.top[q]));
    const F p = aie::select(aie::zeros<float, 32>(), power(sum.to_vector<float>()), aie::mask<32>::from_uint32(seen));
    aie::store_v(a.weight[q], p);
    aie::store_v(a.total[q], A(aie::add(load(a.total[q]), p)).to_vector<float>());
  }
  tiles(a.weight[0], 32, 4, a.weights);
}
// A sum in the lane `lane` of the first 16 numbers of a block, and the sums of these numbers over all blocks
NOINLINE SMALL void put_sum(Block *b, int lane, v32float v) {
  clear(&b->sum, 64);
  (&b->sum)[lane] = total_of(v);
}
NOINLINE SMALL v32float sums_of(const Block *b) {
  A s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < kCores; i++) s = aie::add(s, F(aie::concat(aie::load_v<16>(&b[i].sum), aie::zeros<float, 16>())));
  return s.to_vector<float>();
}
// Send 32 numbers of a query head with the sum of its weights.
NOINLINE SMALL void make_attention(const Core &c, int round, Block *b) {
  const Attention &a = *(const Attention *)c.wide;
  const int q = round / 4, part = round % 4;
  const float *rows = a.rows[part * 4] + q * 16;
  aie::store_v(b->wide, A(aie::add(aie::add(acc(eights(rows, 64)), eights(rows + 8, 64)), aie::load_v<32>(a.loose[q] + part * 32))).to_vector<float>());
  const int kv = c.core / kShare;
  put_sum(b, kv, kGates ? times(at(a.total[q]), repeat(a.gate[kv * kQueries + q])) : at(a.total[q]));
}
NOINLINE SMALL void take_attention(const Core &c, int round, const Block *b) {
  alignas(64) float one[32];
  aie::store_v(one, one_over(F(sums_of(b))));
  for (int k = 0; k < kKv; k++, b += kShare) {
    const int i = (k * kQueries + round / 4) * 4 + round % 4;      // of 32 numbers
    A sum = load(b[0].wide);
    ROLLED for (int j = 1; j < kShare; j++) sum = aie::add(sum, at(b[j].wide));
    const B v = acc(times(sum.to_vector<float>(), repeat(one[k]))).to_vector<bfloat16>();
    aie::store_v((bfloat16 *)((uint8_t *)c.narrow + kNarrowX) + i * 32, v);
    ((float *)c.narrow)[i] = weight_sum(v);
  }
}

// ---------------------------------------------------------------- short convolution, feed-forward block and residual
// The new state of a short convolution, B * X, among those of the last 7 tokens in the tail chunk. The second token also needs the one of the first token.
INLINE float *states(const Core &c, int slot, int round) { return (float *)((uint8_t *)c.wide + kTailState) + slot * 128 + round * 32; }
INLINE int first_slot(const Core &c) { return ((const int32_t *)c.wide)[kTailSlot / 4]; }
NOINLINE SMALL void new_state(const Core &c, float *state, int round) { aie::store_v(state, times(at(c.own + round * 32), at(c.own + 256 + round * 32))); }
// y = C * sum(weight[k] * state[position - 6 + k])
NOINLINE SMALL void make_convolution(const Core &c, int round, Block *b) {
  int slot = first_slot(c) + c.set;
  if (slot == kConv) slot = 0;
  new_state(c, states(c, slot, round), round);
  copy(states(c, slot, round), b->wide, 128);
  const float *weight = (const float *)((const uint8_t *)c.wide + kTailConv) + (kConv - 1) * 128 + round * 32;
  A s = aie::zeros<accfloat, 32>();
  ROLLED for (int i = 0; i < kConv; i++, weight -= 128) {
    s = mac(s, split(load(states(c, slot, round))), split(load(weight)));
    slot = slot == 0 ? kConv - 1 : slot - 1;
  }
  const B y = acc(times(s.to_vector<float>(), at(c.own + 128 + round * 32))).to_vector<bfloat16>();
  aie::store_v((bfloat16 *)b->x, y);
  b->sum = weight_sum(y);
}
// The inputs for the offsets of the weights: see kShifts
NOINLINE SMALL void take_shift(int round, float *sums, bfloat16 *x) {
  bfloat16 *to = x + kFfn;
  if (round == 0) clear((float *)to, 1024);
  alignas(64) bfloat16 one[32], small[32];
  const B v = acc(times(aie::load_v<16>(sums + round * kCores).grow_replicate<32>(), aie::broadcast<float, 32>(-1.0f / 136))).to_vector<bfloat16>();
  aie::store_v(one, v);
  aie::store_v(small, A(aie::mul(v, all(0.0625f))).to_vector<bfloat16>());
  ROLLED for (int c = 0; c < kCores; c++) {
    to[c * 32 + round] = one[c];
    to[c * 32 + kBlocks + round] = small[c];
  }
  if (round + 1 == kBlocks)
    for (int c = 0; c < kCores; c++) sums[kFfn / 32 + c] = weight_sum(aie::load_v<32>(to + c * 32));
}
NOINLINE SMALL void make_gated(const float *own, Block *b) {
  const F g = aie::load_v<32>(own);
  const B x = acc(times(times(g, one_over(F(below_sigmoid(g)))), at(own + 32))).to_vector<bfloat16>();
  aie::store_v((bfloat16 *)b->x, x);
  b->sum = weight_sum(x);
}
// 32 inputs of the next product from every core
NOINLINE SMALL void take_x(int round, const Block *b, float *sums, bfloat16 *x) {
  sums += round * kCores, x += round * kCores * 32;
  ROLLED for (int i = 0; i < kCores; i++, x += 32) {
    sums[i] = b[i].sum;
    aie::store_v(x, aie::load_v<32>((const bfloat16 *)b[i].x));
  }
}
CALLED_SMALL void add_square(const float *v, float *squares) {
  const D d = split(load(v));
  A s = aie::mac(load(squares), d.hi, d.hi);
  s = aie::mac(s, d.hi, d.lo);
  aie::store_v(squares, A(aie::mac(s, d.hi, d.lo)).to_vector<float>());
}
// Post norm: the squared sums of the products of all cores
NOINLINE SMALL void make_square(const Core &c, Block *b) {
  clear(b->wide, 128);
  ROLLED for (int i = 0; i < kGroups; i++) add_square(c.own + i * 32, b->wide);
  put_sum(b, 0, at(b->wide));
}
NOINLINE SMALL void make_residual(const Core &c, int round, Block *b) {
  F v = at(c.own + round * 32);
  if constexpr (kPostNorms) v = times(times(v, at((const float *)((const uint8_t *)c.wide + kTailPost) + round * 32)), F(inverse_rms_of(repeat(total_of(at(c.post))))));
  aie::store_v(b->wide, A(aie::add(acc(v), at(c.h + (round * kCores + c.core) * 32))).to_vector<float>());
}
NOINLINE SMALL void take_residual(Core &c, int round, const Block *b) {
  if (round == 0) clear(c.squares, 128);
  float *h = c.h + round * kCores * 32;
  ROLLED for (int i = 0; i < kCores; i++, h += 32) {
    copy(b[i].wide, h, 128);
    add_square(h, c.squares);
  }
}
// Normalize the residual for the next stage and load its description. The tail chunk is in the memory of the wide x.
NOINLINE SMALL void finish(Core &c) {
  const bool convolution = kConvolutions > 0 && c.stage.op == kShortConv;
  copy(c.wide, &c.stage, sizeof(Stage));
  if (convolution) return;                                         // take_x() has the next x
  const float *weight = (const float *)((const uint8_t *)c.wide + kTailNorm);
  float *sums = (float *)c.narrow;
  bfloat16 *x = (bfloat16 *)((uint8_t *)c.narrow + kNarrowX);
  const F k = inverse_rms_of(repeat(total_of(at(c.squares))));
  for (int i = 0; i < kDim / 32; i++) {
    const B v = acc(times(times(at(c.h + i * 32), at(weight + i * 32)), k)).to_vector<bfloat16>();
    aie::store_v(x + i * 32, v);
    sums[i] = weight_sum(v);
  }
}

extern "C" {
void send_one(const int32 *own, int32 *out) { copy(own, out, 256); }
void send_two(const int32 *before, const int32 *own, int32 *out) {
  copy(before, out, 256);
  copy(own, out + 64, 256);
}
void send_four(const int32 *before, const int32 *own, const int32 *next, int32 *out) {
  copy(before, out, 512);
  copy(own, out + 128, 256);
  copy(next, out + 192, 256);
}

SMALL void open(int32 *state, float *h, int32 *narrow, int32 *wide, float *own, int32_t core, int32_t set) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  Core &c = *(Core *)state;
  c.h = h, c.own = own, c.narrow = narrow, c.wide = wide, c.core = core, c.set = set;
  c.phase = kPlain, c.stages = 1;                                  // next() starts a token
}
// Begin the next phase.
SMALL void next(int32 *state) {
  Core &c = *(Core *)state;
  const Stage &s = c.stage;
  const auto phase = [&](int phase, int chunks, int links, int blocks) __attribute__((noinline, minsize)) {
    c.phase = phase, c.chunks = chunks, c.links = links, c.blocks = blocks;
  };
  c.row = c.column = 0;
  if (c.phase == kPrepare) {
    own_tokens(c);
    return phase(kKeys, c.turn.pieces[s.attention - 1], 0, kAttentionRounds);
  }
  bool plain = false;
  if (c.phase == kRounds) {
    if (++c.round < s.rounds) return;
    if (s.attention) return phase(kPrepare, 1, kOwnParts, 0);
    plain = s.groups > 0;
  }
  if (!plain) {                                                    // a stage begins. finish() or the attention have loaded it
    if (c.phase == kInit) c.stages = s.stages;
    else if (--c.stages == 0) return phase(kInit, kInitChunks, 0, 0);
    c.round = 0;
    if (s.rounds > 0) return phase(kRounds, s.sub * kGroups, 0, s.sends);
  }
  phase(kPlain, s.groups * s.group_chunks + 1, kConvolutions > 0 && s.op == kShortConv ? 4 : 0, (kPostNorms ? s.before : 0) + s.blocks);
}
SMALL void take_chunk(int32 *state, int32_t i, const int32 *chunk) {
  Core &c = *(Core *)state;
  const Stage &s = c.stage;
  if (c.phase == kInit) {
    if (i >> 1 != c.set) return;
    if (i & 1) return copy(chunk, c.narrow, kNarrowBytes);
    copy(chunk, &c.stage, sizeof(Stage));
    copy(chunk + kInitTurn / 4, &c.turn, sizeof(Turn));
    return copy(chunk + kInitBody / 4, c.h, kDim * 4);
  }
  if (c.phase == kPrepare) return start_attention(c, chunk);
  if (c.phase == kKeys) {
    take_keys(c, chunk);
    return take_keys(c, chunk + kPieceBytes / 4);
  }
  const bool plain = c.phase == kPlain;
  if (plain && c.row == s.groups) return copy(chunk, c.wide, kChunkBytes);  // the tail
  const uint8_t *from = (const uint8_t *)c.narrow;
  int at = kNarrowX;
  if (plain && s.wide) from = (const uint8_t *)c.wide, at = kWideX;
  (!plain && s.sends == 2 ? coarse_product : product)((const bfloat16 *)(from + at) + c.column * 512, (const float *)from + c.column * 16, (const uint8_t *)chunk, c.column == 0,
                                                      c.own + c.row * 32);
  if (++c.column == (plain ? s.group_chunks : kGroups)) c.column = 0, c.row++;
}
// The second token sees the first one: 4 parts of its key, then 4 of its value, or of the new states of its short convolution.
SMALL void pass_own(const int32 *state, int32_t part, float *link) {
  const Core &c = *(const Core *)state;
  Attention &a = *(Attention *)c.wide;
  float *own = (part < 4 ? a.key[0] : a.value[0]) + part % 4 * 32;
  if (kConvolutions > 0 && c.phase == kPlain) {
    own = states(c, first_slot(c), part);
    if (c.set == 0) new_state(c, own, part);
  }
  if (c.set == 0) copy(own, link, 128);
  else copy(link, own, 128);
}
SMALL void make_block(const int32 *state, int32_t i, int32 *block) {
  const Core &c = *(const Core *)state;
  Block *b = (Block *)block;
  if (c.phase == kKeys) return make_attention(c, i, b);
  if (c.phase == kRounds && c.stage.gate) return make_gated(c.own, b);
  if (c.phase == kRounds) return copy(c.own + i * 32, b->wide, 128);
  if (kConvolutions > 0 && c.stage.op == kShortConv) return make_convolution(c, i, b);
  if (kPostNorms && i-- == 0) return make_square(c, b);
  make_residual(c, i, b);
}
SMALL void take_block(int32 *state, int32_t i, const int32 *blocks) {
  Core &c = *(Core *)state;
  const Block *b = (const Block *)blocks;
  if (c.phase == kKeys) {
    take_attention(c, i, b);
    if (i + 1 == kAttentionRounds) copy(&((const Attention *)c.wide)->next, &c.stage, sizeof(Stage));
    return;
  }
  const bool plain = c.phase == kPlain, convolution = kConvolutions > 0 && plain && c.stage.op == kShortConv;
  if (convolution || (!plain && c.stage.gate)) {
    uint8_t *const to = (uint8_t *)(convolution ? c.narrow : c.wide);
    take_x(convolution ? i : c.round, b, (float *)to, (bfloat16 *)(to + (convolution ? kNarrowX : kWideX)));
    if (kShifts && c.stage.shift) take_shift(c.round, (float *)to, (bfloat16 *)(to + kWideX));
  } else if (!plain) {
    if (c.stage.attention) take_inputs(c, c.round, b);
  } else if (kPostNorms && i == 0) {
    aie::store_v(c.post, F(sums_of(b)));
  } else {
    take_residual(c, i - kPostNorms, b);
  }
  if (plain && i + 1 == c.blocks) finish(c);
}
}
