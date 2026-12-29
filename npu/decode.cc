// Decoding with one run for all layers, with the attention on the NPU. As in lfm3.cc, two sets of 16 cores compute one token each, and every core of a set
// receives all results of its set. The work of a core is a sequence of phases: in each one it takes chunks from its stream, then sends blocks and takes
// those of all cores (decode_graph.py).
// Attention: two cores share a head of the keys. Each one reads every other block of 32 positions and computes both query heads for them.
// The keys and values have the format of prefill.cc, and the host has prepared them in the same way:
//   key = (rotated key - shift) / even, query = rotated query * even / sqrt(128) / ln 2. shift: the key of the second token of the context.
// In front of the keys are the parts that are left of them behind 8 bits: where one position gets most of the attention, 8 bits are not enough.
// The tokens whose keys are not in the memory yet, and the first token, which gets most of the attention, are computed with float32 values here.
#define ROLLED _Pragma("clang loop unroll(disable)")               // the program memory is almost full
#define SHARED static __attribute__((noinline))
#define SMALL __attribute__((minsize))
#include "layout.h"
#include "pair.h"
#include "weights.h"

using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int kQueries = kHeads / kKv, kFirstToken = kSets;        // kFirstToken: place of the first token behind the new ones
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
};
struct Attention {                                                 // it uses the memory of the wide x
  alignas(64) Stage next;
  float query[kQueries][kHead], key[kSets + 1][kHead], value[kSets + 1][kHead];
  alignas(64) int32_t queries[kHead / 8 * 18];                     // [16 of 8 numbers] tiles, see tiles()
  alignas(64) int32_t weights[4 * 18];                             // [4 of 8 positions] tiles
  alignas(64) float rows[kHead / 8][64];                           // [16 of 8 numbers][rows of a tile][8]: weights * values
  float loose[kQueries][kHead];                                    // the same for the tokens that are not in the memory
  float score[4][64], weight[kQueries][32], total[kQueries][32];   // total: 32 parts of the sum of the weights
  float top[16];
};
static_assert(sizeof(Attention) <= kWideBytes && sizeof(Core) <= 832);

INLINE F eights(const float *p, int step) {                        // 4 times 8 numbers
  return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + step), aie::load_v<8>(p + 2 * step), aie::load_v<8>(p + 3 * step));
}
INLINE A mac(A s, const D &a, const D &b) {
  s = aie::mac(s, a.hi, b.hi);
  s = aie::mac(s, a.hi, b.lo);
  return aie::mac(s, a.lo, b.hi);
}
NOINLINE SMALL float dot(const float *a, const float *b) {
  A s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < kHead; i += 32) s = mac(s, split(load(a + i)), split(load(b + i)));
  return aie::reduce_add(s.to_vector<float>());
}
// Functions that are called and not inlined. Vectors of these types travel in registers.
NOINLINE v32float times_of(v32float a, v32float b) { return mul(split(acc(F(a))), split(acc(F(b)))).to_vector<float>(); }
INLINE F times(const F &a, const F &b) { return F(times_of(a, b)); }
NOINLINE SMALL float weight_sum(v32bfloat16 x) { return sum_of(B(x), -136.0f); }
INLINE F whole(const D &a) { return mul(a, all(1.0f)).to_vector<float>(); }
INLINE F repeat(float v) { return aie::broadcast<float, 32>(v); }
// 1 / v for v >= 1, from the function that the norms need anyway: 1 / sqrt(squares / kDim + kEps)
INLINE F one_over(const F &v) {
  const F root = whole(inverse_rms(times(v, repeat(kDim))));
  return times(root, root);
}
INLINE F at(const float *p) { return aie::load_v<32>(p); }
// v = rotated normal(v) * weight
NOINLINE SMALL void prepare(float *v, const float *weight, const Turn &turn) {
  const F k = whole(inverse_rms(times(aie::broadcast<float, 32>(dot(v, v)), aie::broadcast<float, 32>(2048.0f / kHead))));
  for (int i = 0; i < kHead; i += 32) aie::store_v(v + i, times(times(at(v + i), at(weight + i)), k));
  for (int i = 0; i < kHead / 2; i += 32) {
    const F a = at(v + i), b = at(v + kHead / 2 + i), c = at(turn.cos + i), s = at(turn.sin + i);
    aie::store_v(v + i, A(aie::sub(acc(times(a, c)), times(b, s))).to_vector<float>());
    aie::store_v(v + kHead / 2 + i, A(aie::add(acc(times(b, c)), times(a, s))).to_vector<float>());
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
// bfp16 tiles whose rows are 8 numbers of a, what is left of them behind 8 bits, the same for b, and 4 rows of zeros
NOINLINE SMALL void tiles(const float *a, const float *b, int count, int32_t *to) {
  alignas(64) float unit[64] = {};
  for (int i = 0; i < 64; i += 9) unit[i] = 1.0f;
  const v64bfp16ebs8 one = to_v64bfp16ebs8(v64accfloat(A64(aie::load_v<64>(unit))));
  const auto none = aie::zeros<float, 8>();
  const A zero = aie::zeros<accfloat, 32>();
  Out out((bfp16ebs8 *)to);
  for (int i = 0; i < count; i++) {
    const auto x = aie::load_v<8>(a + i * 8), y = aie::load_v<8>(b + i * 8);
    const v64accfloat all_of = join(acc(aie::concat(x, none, y, none)), zero);
    const A64 left = msc_8x8_8x8T(to_v64bfp16ebs8(all_of), one, all_of);
    const auto l = left.to_vector<float>();
    out.push(to_v64bfp16ebs8(join(acc(aie::concat(x, l.template extract<8>(0), y, l.template extract<8>(2))), zero)));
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
NOINLINE SMALL void clear(float *to, int bytes) {
  for (int i = 0; i < bytes / 64; i++) aie::store_v(to + i * 16, aie::zeros<float, 16>());
}
NOINLINE SMALL void add_scaled(const float *v, float weight, float *to) {
  const D w = split(acc(aie::broadcast<float, 32>(weight)));
  for (int i = 0; i < kHead; i += 32) aie::store_v(to + i, mac(load(to + i), split(load(v + i)), w).to_vector<float>());
}
// The function of simd.h with the functions from here: the program memory is almost full.
INLINE F small_sigmoid(const F &g) {
  const I bits = g.cast_to<int32>();
  const F minus = aie::bit_or(bits, aie::broadcast<int32, 32>(int32(0x80000000))).cast_to<float>();
  const F e = power(times(aie::max(minus, aie::broadcast<float, 32>(-40.0f)), aie::broadcast<float, 32>(1.4426950f)));
  const F q = one_over(plus(acc(e), 1.0f).to_vector<float>());
  return aie::select(q, times(q, e), aie::lt(bits, aie::zeros<int32, 32>()));
}
INLINE int32_t order(float v) {                                    // integers in the order of the numbers
  const int32_t i = std::bit_cast<int32_t>(v);
  return i ^ (i >> 31 & 0x7fffffff);
}


// ---------------------------------------------------------------- attention
// Take the queries, the key and the value of this core from the results of the products.
NOINLINE SMALL void take_inputs(const Core &c, int round, const Block *b) {
  Attention &a = *(Attention *)c.wide;
  const int count = round < 4 ? 8 : 4, first = c.core / 2 * count;  // blocks of 32 numbers. Rounds 0 to 3: queries, 4 and 5: keys, 6 and 7: values
  if (first / kCores != (round < 4 ? round : round % 2)) return;
  float *const to = round < 4 ? a.query[0] : round < 6 ? a.key[c.set] : a.value[c.set];
  for (int i = 0; i < count; i++) aie::store_v(to + i * 32, aie::load_v<32>(b[first % kCores + i].wide));
}
NOINLINE SMALL void start_attention(const Core &c, const int32 *chunk) {
  Attention &a = *(Attention *)c.wide;
  const AttentionTail &t = *(const AttentionTail *)chunk;
  copy(&t.next, &a.next, sizeof(Stage));
  copy(t.first_key, a.key[kFirstToken], kHead * 4);
  copy(t.first_value, a.value[kFirstToken], kHead * 4);
  float *const key = a.key[c.set];
  prepare(key, t.key, c.turn);
  for (int i = 0; i < kHead; i += 32) aie::store_v(key + i, A(aie::sub(load(key + i), aie::load_v<32>(t.shift + i))).to_vector<float>());
  for (int q = 0; q < kQueries; q++) prepare(a.query[q], t.query, c.turn);
  tiles(a.query[0], a.query[1], kHead / 8, a.queries);
}
// The tokens that are not in the memory. Both cores of a head compute their scores: the highest one is the zero of all scores.
NOINLINE SMALL void own_tokens(const Core &c) {
  Attention &a = *(Attention *)c.wide;
  // The places of the tokens that this core sees, and of those whose values it adds
  const uint32_t seen = (2u << c.set) - 1 | (c.turn.position > 0 ? 1u << kFirstToken : 0), mine = seen & (c.core % 2 ? (1u << kFirstToken) - 1 : 1u << kFirstToken);
  clear(a.rows[0], sizeof(a.rows) + sizeof(a.loose));
  clear(a.total[0], sizeof(a.total));
  for (int q = 0; q < kQueries; q++) {
    alignas(64) float s[32], p[32];
    float top = 0;
    ROLLED for (int k = 0; k <= kFirstToken; k++) {
      if (!(seen >> k & 1)) continue;
      s[k] = dot(a.query[q], a.key[k]);
      if (k == 0 || order(s[k]) > order(top)) top = s[k];
    }
    a.top[q] = top;
    aie::store_v(p, power(A(aie::sub(load(s), aie::broadcast<float, 32>(top))).to_vector<float>()));
    ROLLED for (int k = 0; k <= kFirstToken; k++) {
      if (!(mine >> k & 1)) continue;
      a.total[q][k] = p[k];
      add_scaled(a.value[k], p[k], a.loose[q]);
    }
  }
}
// A piece for 32 positions. c.row: 0 the low parts of the keys, 1 the keys, 2 the values. c.column: how many positions came before, / 32
NOINLINE SMALL void take_keys(Core &c, const int32 *piece) {
  Attention &a = *(Attention *)c.wide;
  const int kind = c.row, from = (c.column * 2 + (c.core & 1)) * 32, count = c.turn.position - from;
  if (kind == 2) c.row = 0, c.column++;
  else c.row++;
  if (count <= 0) return;
  const uint32_t seen = (count >= 32 ? 0xffffffffu : (1u << count) - 1) & (from == 0 ? 0xfffffffeu : 0xffffffffu);
  if (kind == 2) return add_values(a.weights, piece, a.rows[0]);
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
  tiles(a.weight[0], a.weight[1], 4, a.weights);
}
// Send 32 numbers of a query head with the sum of its weights.
NOINLINE SMALL void make_attention(const Core &c, int round, Block *b) {
  const Attention &a = *(const Attention *)c.wide;
  const int q = round / 4, part = round % 4;
  const float *rows = a.rows[part * 4] + q * 16;
  aie::store_v(b->wide, A(aie::add(aie::add(acc(eights(rows, 64)), eights(rows + 8, 64)), aie::load_v<32>(a.loose[q] + part * 32))).to_vector<float>());
  b->sum = aie::reduce_add(aie::load_v<32>(a.total[q]));
}
NOINLINE SMALL void take_attention(const Core &c, int round, const Block *b) {
  alignas(64) float one[32], two[32];
  ROLLED for (int k = 0; k < 32; k++) one[k] = b[k % kKv * 2].sum, two[k] = b[k % kKv * 2 + 1].sum;
  aie::store_v(one, one_over(A(aie::add(load(one), at(two))).to_vector<float>()));
  for (int k = 0; k < kKv; k++) {
    const int i = (k * 2 + round / 4) * 4 + round % 4;             // of 32 numbers
    const B v = acc(times(A(aie::add(load(b[k * 2].wide), at(b[k * 2 + 1].wide))).to_vector<float>(), aie::broadcast<float, 32>(one[k]))).to_vector<bfloat16>();
    aie::store_v((bfloat16 *)((uint8_t *)c.narrow + kNarrowX) + i * 32, v);
    ((float *)c.narrow)[i] = weight_sum(v);
  }
}

// ---------------------------------------------------------------- feed-forward block and residual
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
  const B x = acc(times(times(g, small_sigmoid(g)), at(own + 32))).to_vector<bfloat16>();
  aie::store_v((bfloat16 *)b->x, x);
  b->sum = weight_sum(x);
}
NOINLINE SMALL void take_gated(const Core &c, const Block *b) {
  float *const sums = (float *)c.wide;
  bfloat16 *const x = (bfloat16 *)((uint8_t *)c.wide + kWideX);
  for (int i = 0, at = c.round * kCores; i < kCores; i++, at++) {
    sums[at] = b[i].sum;
    aie::store_v(x + at * 32, aie::load_v<32>((const bfloat16 *)b[i].x));
  }
  if (c.stage.shift) take_shift(c.round, sums, x);
}
NOINLINE SMALL void take_residual(Core &c, int round, const Block *b) {
  A s = round == 0 ? A(aie::zeros<accfloat, 32>()) : load(c.squares);
  float *h = c.h + round * kCores * 32;
  for (int i = 0; i < kCores; i++) {
    const F v = aie::load_v<32>(b[i].wide);
    aie::store_v(h + i * 32, v);
    const D d = split(acc(v));
    s = aie::mac(s, d.hi, d.hi);
    s = aie::mac(s, d.hi, d.lo);
    s = aie::mac(s, d.hi, d.lo);
  }
  aie::store_v(c.squares, s.to_vector<float>());
}
// Normalize the residual for the next stage and load its description. The tail chunk is in the memory of the wide x.
NOINLINE SMALL void finish(Core &c) {
  copy(c.wide, &c.stage, sizeof(Stage));
  const float *weight = (const float *)((const uint8_t *)c.wide + kTailNorm);
  float *sums = (float *)c.narrow;
  bfloat16 *x = (bfloat16 *)((uint8_t *)c.narrow + kNarrowX);
  const D k = inverse_rms(aie::broadcast<float, 32>(aie::reduce_add(aie::load_v<32>(c.squares))));
  for (int i = 0; i < kDim / 32; i++) {
    const B v = mul(split(mul(split(load(c.h + i * 32)), split(load(weight + i * 32)))), k).to_vector<bfloat16>();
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
    return phase(kKeys, c.turn.pieces, 0, kAttentionRounds);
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
    if (s.rounds > 0) return phase(kRounds, s.sub * 4, 0, s.sends);
  }
  phase(kPlain, s.groups * s.group_chunks + 1, 0, s.blocks);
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
  if (++c.column == (plain ? s.group_chunks : 4)) c.column = 0, c.row++;
}
// The second token sees the first one: 4 parts of its key, then 4 of its value.
SMALL void pass_own(const int32 *state, int32_t part, float *link) {
  const Core &c = *(const Core *)state;
  Attention &a = *(Attention *)c.wide;
  float *own = (part < 4 ? a.key[0] : a.value[0]) + part % 4 * 32;
  if (c.set == 0) copy(own, link, 128);
  else copy(link, own, 128);
}
SMALL void make_block(const int32 *state, int32_t i, int32 *block) {
  const Core &c = *(const Core *)state;
  Block *b = (Block *)block;
  if (c.phase == kKeys) return make_attention(c, i, b);
  if (c.phase == kRounds && c.stage.gate) return make_gated(c.own, b);
  if (c.phase == kRounds) return copy(c.own + i * 32, b->wide, 128);
  aie::store_v(b->wide, A(aie::add(load(c.own + i * 32), aie::load_v<32>(c.h + (i * kCores + c.core) * 32))).to_vector<float>());
}
SMALL void take_block(int32 *state, int32_t i, const int32 *blocks) {
  Core &c = *(Core *)state;
  const Block *b = (const Block *)blocks;
  if (c.phase == kKeys) {
    take_attention(c, i, b);
    if (i + 1 == kAttentionRounds) copy(&((const Attention *)c.wide)->next, &c.stage, sizeof(Stage));
  } else if (c.phase == kPlain) {
    take_residual(c, i, b);
    if (i + 1 == c.blocks) finish(c);
  } else if (c.stage.gate) {
    take_gated(c, b);
  } else if (c.stage.attention) {
    take_inputs(c, c.round, b);
  }
}
}
