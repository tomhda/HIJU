// Prefill of Qwen3.5-4B on pairs of cores, see prefill_layout.h and prefill_graph.py. The products are those of npu/prefill.cc.
#include <aie_api/aie.hpp>
#include "prefill_layout.h"
#define INLINE static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
#define SMALL __attribute__((minsize))
#define ROLLED _Pragma("clang loop unroll(disable) pipeline(disable)")
#define INLINE_MEMBER __attribute__((always_inline))
using B = aie::vector<bfloat16, 32>;
using A = aie::accum<accfloat, 32>;
using A64 = aie::accum<accfloat, 64>;
using T = v64bfp16ebs8;
using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int kSets = 4;                                           // of 16 tokens
INLINE A acc(const aie::vector<float, 32> &v) { A a; a.from_vector(v); return a; }
INLINE A load(const float *p) { return acc(aie::load_v<32>(p)); }
INLINE A64 load64(const float *p) { return A64(aie::load_v<64>(p)); }
INLINE T tile(const A64 &a) { return to_v64bfp16ebs8(v64accfloat(a)); }
INLINE T get(const void *p) { In in((const bfp16ebs8 *)p); return in.pop(); }
INLINE B all(float v) { return aie::broadcast<bfloat16, 32>(bfloat16(v)); }

NOINLINE SMALL void copy(const void *from, void *to, int bytes) {
  const int32 *__restrict a = (const int32 *)from;
  int32 *__restrict b = (int32 *)to;
  for (int i = 0; i < bytes / 64; i++) chess_prepare_for_pipelining {
    aie::store_v(b, aie::load_v<16>(a));
    a += 16, b += 16;
  }
}
NOINLINE SMALL void clear(float *p, int count) {                         // 64 values each
  for (int i = 0; i < count; i++) chess_prepare_for_pipelining {
    aie::store_v(p, aie::zeros<float, 32>());
    aie::store_v(p + 32, aie::zeros<float, 32>());
    p += 64;
  }
}
NOINLINE void numbers_out(const float *from, void *data) {         // 1,024 floats as bfloat16
  bfloat16 *to = (bfloat16 *)data;
  for (int i = 0; i < 32; i++) chess_prepare_for_pipelining {
    aie::store_v(to, load(from).to_vector<bfloat16>());
    from += 32, to += 32;
  }
}
// Buffers between a core and a DMA channel: locks 48 to 63 are those of this tile, 32 to 47 those of the tile above, 0 to 15 those of the tile below
struct Ring {
  int32 *buffer[3];
  int32_t acquire, release, at;
  __attribute__((noinline)) int32 *take() {
    acquire_greater_equal(acquire, 1);
    int32 *p = buffer[at];
    at = at == 2 ? 0 : at + 1;
    return p;
  }
  INLINE_MEMBER void give() const { ::release(release, 1); }
};
// ---------------------------------------------------------------- products
extern "C" void expand(const void *scale, const void *value, void *to, const void *table);
struct Job {
  const int32 *x;
  float *own_out, *other_out;
  int32_t acquire, release;
};
extern "C" void products(const Job *jobs, const int32 *own, const int32 *other, int32_t other_ready, int32_t ready);
asm(".include \"prefill.s\"");

// silu(a) * b of 64 tokens with bfloat16 factors. Two loops: each one is short enough for the compiler to overlap its iterations.
NOINLINE void half_sigmoid(const float *__restrict a, bfloat16 *__restrict to) {  // 1 / (1 + exp(-a)) = (1 + tanh(a / 2)) / 2
  const B half = all(0.5f);
  const A middle = acc(aie::broadcast<float, 32>(0.5f));
  for (int i = 0; i < kSets * 16; i++) chess_prepare_for_pipelining {
    const B t = aie::tanh<bfloat16>(A(aie::mul(load(a).to_vector<bfloat16>(), half)).to_vector<float>());
    aie::store_v(to, A(aie::mac(middle, t, half)).to_vector<bfloat16>());
    a += 32, to += 32;
  }
}
NOINLINE void gate(float *__restrict a, const float *__restrict b, const bfloat16 *__restrict sigmoid) {
  for (int i = 0; i < kSets * 16; i++) chess_prepare_for_pipelining {
    const B silu = A(aie::mul(load(a).to_vector<bfloat16>(), aie::load_v<32>(sigmoid))).to_vector<bfloat16>();
    aie::store_v(a, A(aie::mul(silu, load(b).to_vector<bfloat16>())).to_vector<float>());
    a += 32, b += 32, sigmoid += 32;
  }
}
NOINLINE SMALL void gated_out(float *rows, int32 *work, int32 *to) {          // work: 4,096 bytes
  half_sigmoid(rows, (bfloat16 *)work);
  gate(rows, rows + kSets * kGroupFloats, (const bfloat16 *)work);
  for (int s = 0; s < kSets; s++) {
    Out out((bfp16ebs8 *)(to + s * (kPartBytes / 8)));
    for (int i = 0; i < 8; i++) out.push(tile(load64(rows + (i % 4 * 2 + i / 4) * 64)));
    rows += 512;
  }
}
// ---------------------------------------------------------------- attention
// The visible keys of 8 tokens x 8 keys: key <= token, of the same question or in front of all. token, key: blocks from the first one of the unit on
INLINE aie::mask<64> visible(const Plan &p, int token, int key) {
  uint32_t low, high;
  if (token == key) low = 0x0f070301, high = 0xff7f3f1f;
  else low = high = token <= key || (key >= p.shared && key < p.start[token]) ? 0 : key + 1 == p.shared ? p.last : 0xffffffff;
  return aie::mask<64>::from_uint32(low, high);
}
// 32 tokens and 32 keys. to = 2^(query * key - kLess), sums += to. The host has scaled the queries. With h2o, the largest query * key of a token is between -6 and 139:
// kLess puts that into the middle of what a float can have. The host divides by the sums.
constexpr float kLess = 48;
NOINLINE void weigh(const int32 *q, const int32 *const *k, int32 *to, float *sums, const Plan &p, int token, int key) {
  float *const score = sums + 256;
  const T one = get(p.ones);
  In queries((const bfp16ebs8 *)q);
  Out out((bfp16ebs8 *)to);
  for (int t = 0; t < 4; t++, token++) {
    A64 s0, s1, s2, s3;
    s0.from_vector(aie::broadcast<float, 64>(-kLess)), s1 = s0, s2 = s0, s3 = s0;
    for (int half = 0; half < 2; half++) {
      In keys((const bfp16ebs8 *)k[half]);
      for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
        const T a = queries.pop();
        const T b0 = keys.pop(), b1 = keys.pop(), b2 = keys.pop(), b3 = keys.pop();
        s0 = mac_8x8_8x8T(a, b0, s0);
        s1 = mac_8x8_8x8T(a, b1, s1);
        s2 = mac_8x8_8x8T(a, b2, s2);
        s3 = mac_8x8_8x8T(a, b3, s3);
      }
    }
    aie::store_v(score, s0.to_vector<float>()), aie::store_v(score + 64, s1.to_vector<float>());
    aie::store_v(score + 128, s2.to_vector<float>()), aie::store_v(score + 192, s3.to_vector<float>());
    A64 n = load64(sums);
    ROLLED for (int i = 0; i < 4; i++) {
      A64 a;
      a.from_vector(aie::select(aie::zeros<bfloat16, 64>(), aie::exp2<bfloat16>(aie::load_v<64>(score + i * 64)), visible(p, token, key + i)));
      const T w = tile(a);
      n = mac_8x8_8x8T(w, one, n);
      out.push(w);
    }
    aie::store_v(sums, n.to_vector<float>());
    sums += 64;
  }
}
// rows[8 tokens] += weights * values, for 128 numbers of 32 values
NOINLINE void attend(const int32 *weights, const int32 *v, float *const *rows) {
  In in((const bfp16ebs8 *)weights);
  for (int t = 0; t < 4; t++) {
    const T p0 = in.pop(), p1 = in.pop(), p2 = in.pop(), p3 = in.pop();
    float *out = rows[t];
    In values((const bfp16ebs8 *)v);
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      A64 o = load64(out);
      o = mac_8x8_8x8T(p0, values.pop(), o);
      o = mac_8x8_8x8T(p1, values.pop(), o);
      o = mac_8x8_8x8T(p2, values.pop(), o);
      o = mac_8x8_8x8T(p3, values.pop(), o);
      aie::store_v(out, o.to_vector<float>());
      out += 64;
    }
  }
}
// ---------------------------------------------------------------- delta nets
// Of this core: values of 4 blocks; k by rows and the updates of the last block; updates of the blocks of a question
struct Link { uint8_t values[32][kTile], rows[16][kTile], change[8][kTile], identity[128], own[kBeforeHere][8][kTile]; };
// 8 columns and all rows of a state, 8 tokens:
//   state = state * again + change * k (of the last block), p = state * k, r = state * q,  x = v - g A p,  out = g A r + x M,  change = x U
// before: of the `count` blocks of the question in front of this one: p += own * k k, r += own * k q. more: own, from kBeforeHere on. to: where the change goes
NOINLINE void columns(float *__restrict state, const DeltaPiece *piece, const Factors *f, Link *link, int n, bfloat16 *out, const uint8_t *before, int count, const uint8_t *more, uint8_t *to) {  // n: of the values
  A64 p = aie::zeros<accfloat, 64>(), r = p;
  const T one = get(link->identity), last = get(link->change[n & 7]), again = get(f->again);
  In in((const bfp16ebs8 *)piece->rows), by_rows((const bfp16ebs8 *)link->rows);
  const float *__restrict from = state;
  for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
    const A64 before = load64(from);
    from += 64;
    const T b = tile(before);
    A64 s = mul_8x8_8x8T(b, again);
    s = mac_8x8_8x8T(tile(A64(msc_8x8_8x8T(b, one, before))), again, s);
    s = mac_8x8_8x8T(last, by_rows.pop(), s);
    aie::store_v(state, s.to_vector<float>());
    state += 64;
    const T hi = tile(s), lo = tile(A64(msc_8x8_8x8T(hi, one, s)));
    const T k = in.pop(), q = in.pop(), q2 = in.pop();
    p = mac_8x8_8x8T(hi, k, p);
    p = mac_8x8_8x8T(lo, k, p);
    r = mac_8x8_8x8T(hi, q, r);
    r = mac_8x8_8x8T(lo, q, r);
    r = mac_8x8_8x8T(hi, q2, r);
  }
  const uint8_t *own = link->own[0][n & 7];
  ROLLED for (int i = 0; i < count; i++) {
    const T d = get(own);
    p = mac_8x8_8x8T(d, get(before), p);
    r = mac_8x8_8x8T(d, get(before + kTile), r);
    own = i + 1 == kBeforeHere ? more + (n & 7) * kTile : own + sizeof link->own[0], before += 2 * kTile;
  }
  In g((const bfp16ebs8 *)f->old);
  const T old = g.pop(), old2 = g.pop(), m = g.pop(), m2 = g.pop(), u = g.pop(), u2 = g.pop();
  const T p1 = tile(p), p2 = tile(A64(msc_8x8_8x8T(p1, one, p))), r1 = tile(r), r2 = tile(A64(msc_8x8_8x8T(r1, one, r)));
  A64 x = mul_8x8_8x8T(get(link->values[n]), one);
  x = msc_8x8_8x8T(p1, old, x);
  x = msc_8x8_8x8T(p2, old, x);
  x = msc_8x8_8x8T(p1, old2, x);
  const T x1 = tile(x), x2 = tile(A64(msc_8x8_8x8T(x1, one, x)));
  A64 y = mul_8x8_8x8T(r1, old);
  y = mac_8x8_8x8T(r2, old, y);
  y = mac_8x8_8x8T(r1, old2, y);
  y = mac_8x8_8x8T(x1, m, y);
  y = mac_8x8_8x8T(x2, m, y);
  y = mac_8x8_8x8T(x1, m2, y);
  aie::store_v(out, y.to_vector<bfloat16>());
  A64 d = mul_8x8_8x8T(x1, u);
  d = mac_8x8_8x8T(x2, u, d);
  d = mac_8x8_8x8T(x1, u2, d);
  Out result((bfp16ebs8 *)to);
  result.push(tile(d));
}
// 8 columns and 64 rows: to = state + change * k
NOINLINE SMALL void update(const float *__restrict state, const uint8_t *change, const uint8_t *rows, float *__restrict to) {
  const T last = get(change);
  In by_rows((const bfp16ebs8 *)rows);
  for (int i = 0; i < 8; i++) chess_prepare_for_pipelining {
    aie::store_v(to, A64(mac_8x8_8x8T(last, by_rows.pop(), load64(state))).to_vector<float>());
    state += 64, to += 64;
  }
}
NOINLINE SMALL void turn(const DeltaPiece *piece, Link *link) {  // [8 tokens][8 rows] -> [8 rows][8 tokens]
  const T one = get(link->identity);
  In in((const bfp16ebs8 *)piece->rows);
  Out out((bfp16ebs8 *)link->rows);
  for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
    out.push(tile(A64(mul_8x8_8x8T(one, in.pop()))));
    in.pop(), in.pop();
  }
}
// ---------------------------------------------------------------- the program
// Small code: the program memory is nearly full, and nothing here takes long.
struct Core {                                                      // graph.py writes it: the addresses and locks of a core
  Ring w, r;
  Plan &p;
  int32 *own, *other;                                              // expanded weights of 32 rows, 9,216 bytes: each core reads those of the other one, too
  float *rows[8], *sums;                                           // attention and delta nets: 8 blocks of 1,024 floats. sums: 800 floats
  int32_t second, side;
  int32_t own_free, own_full, theirs_free, theirs_full, meet, met; // locks
  Job jobs[kSets + 1];                                             // of 256 columns
  // Both cores read a buffer of the input stream. The second one frees it, when the first one is done, too.
  __attribute__((noinline, minsize)) const int32 *take() {
    const int32 *p = w.take();
    if (!second) release(48 + 3, 1);
    return p;
  }
  __attribute__((noinline, minsize)) void used() {
    if (second) acquire_greater_equal(1, 1);
    w.give();
  }
  // Some bytes of the next `count` pieces, one after the other
  __attribute__((noinline, minsize)) void fetch(int count, void *to, int from, int bytes) {
    for (int i = 0; i < count; i++) {
      copy((const uint8_t *)take() + from, to, bytes);
      to = (uint8_t *)to + bytes;
      used();
    }
  }
};
NOINLINE SMALL void attention(Core &c) {
  int32 *const chance = (int32 *)c.sums + 512;
  for (int pass = 0; pass < kUnit / 64; pass++) {
    for (int i = 0; i < 4; i++) c.fetch(2, c.own, 0, i == c.side * 2 + c.second ? kPieceBytes : 0);  // queries
    for (int i = 0; i < 8; i++) clear(c.rows[i], 16);
    clear(c.sums, 4);
    for (int i = 0, key = c.p.first >> 3; i < c.p.keys; i++, key += 4) {
      const int32 *k[2];
      k[0] = c.take(), k[1] = c.take();
      weigh(c.own, k, chance, c.sums, c.p, pass * 8 + c.second * 4, key);
      c.used(), c.used();
      for (int half = 0; half < 2; half++) {
        attend(chance, c.take(), c.rows + half * 4);
        c.used();
      }
    }
    for (int i = 0; i < 8; i++) {
      int32 *to = c.r.take();
      numbers_out(c.rows[i], to);
      copy(c.sums + (i & 3) * 64, to + 512, 256);
      c.r.give();
    }
  }
}
NOINLINE SMALL void block8(Core &c, Link *link, int block, bfloat16 *out) {
  const int count = block - c.p.start[block];
  const DeltaPiece *piece = (const DeltaPiece *)c.take();
  const bool mine = block >= c.p.shared;                           // of a question: the state does not change
  uint8_t *const before = (uint8_t *)c.sums, *const more = before + kMoreAt, *to = !mine || count >= kBefore ? link->change[0] : count < kBeforeHere ? link->own[count][0] : more + (count - kBeforeHere) * sizeof link->own[0];
  for (int i = 0; i < 8; i++, out += 64, to += kTile) columns(c.rows[i], piece, piece->factors + c.second, link, block % 4 * 8 + i, out, before, count, more, to);
  if (mine) clear((float *)link->rows, 5);                         // and the first updates: nobody needs them any more
  else turn(piece, link);
  c.used();
}
NOINLINE SMALL void delta(Core &c) {
  Link *const link = (Link *)c.own;
  const int from = c.second * kResultBytes;
  for (int part = 0; part < 2; part++) {
    for (int i = 0; i < 16; i++) c.fetch(2, c.rows[i & 7], from, i >> 3 == c.side ? 2048 : 0);
    clear((float *)link->rows, 5);                                 // no update in front of the first block
    copy(c.p.ones, link->identity, 128);
    bfloat16 *out = nullptr;
    for (int block = 0; block < kUnit / 8; block++) {
      if (block % 4 == 0)
        for (int i = 0; i < 2; i++) c.fetch(1, link->values, from, i == c.side ? kResultBytes : 0);
      if (block % 2 == 0) out = (bfloat16 *)c.r.take();
      for (int i = 0; i < c.p.histories; i++) c.fetch(1, (uint8_t *)c.sums + i * kHistoryBytes, (c.side * 2 + c.second) * kHistoryBytes, i ? kMoreAt - kHistoryBytes : kHistoryBytes);
      for (int side = 0; side < 2; side++)
        if (side == c.side) block8(c, link, block, out + block % 2 * 512);
        else c.fetch(1, out, 0, 0);
      if (block % 2) c.r.give();
    }
    for (int i = 0; i < 16; i++) {                                 // with the last update
      update(c.rows[i >> 1] + (i & 1) * 512, link->change[i >> 1], link->rows[(i & 1) * 8], (float *)c.r.take());
      c.r.give();
    }
  }
}
extern "C" SMALL void run(Core &c) {
  const Plan &p = c.p;
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (;;) {
    c.fetch(1, &c.p, 0, sizeof(Plan));
    if (p.op > kGated) {
      acquire_greater_equal(c.own_free, 1);
      if (p.op == kAttention) attention(c);
      else delta(c);
      release(c.own_free, 1);
      continue;
    }
    float *const sum = c.rows[0];
    for (int pass = 0; pass < p.passes; pass++) {
      clear(sum, 64);
      for (int b = 0; b < p.pieces; b++) {                         // 256 columns each
        const int32 *piece[2];
        piece[0] = c.take(), piece[1] = c.take();
        acquire_greater_equal(c.own_free, 1);
        const ColumnPiece *mine = (const ColumnPiece *)piece[c.second];
        expand(mine->scale, mine->value, c.own, &p.table);
        release(c.own_full, 1);
        c.used(), c.used();
        acquire_greater_equal(c.theirs_full, 1);
        products(c.jobs, c.own, c.other, c.met, c.meet);
        release(48 + 15, 1);
        release(c.theirs_free, 1);
      }
      if (p.op == kGated) {
        acquire_greater_equal(c.own_free, 1);
        gated_out(sum, c.own, c.r.take());
        release(c.own_free, 1);
        c.r.give();
      } else {
        for (int i = 0; i < 4; i++) {
          numbers_out(sum + i * 2 * kGroupFloats, c.r.take());
          c.r.give();
        }
      }
    }
  }
}
