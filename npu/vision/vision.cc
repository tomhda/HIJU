// A core of the vision tower, see layout.h and graph.py. ROLE: 0 top, 1 between, 2 end of a column
#include <aie_api/aie.hpp>
#include "layout.h"
#define INLINE static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
using B = aie::vector<bfloat16, 32>;
using B64 = aie::vector<bfloat16, 64>;
using A = aie::accum<accfloat, 32>;
using A64 = aie::accum<accfloat, 64>;
using T = v64bfp16ebs8;
using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
INLINE T tile(const A64 &a) { return to_v64bfp16ebs8(v64accfloat(a)); }
INLINE T get(const void *p) { In in((const bfp16ebs8 *)p); return in.pop(); }
INLINE B64 all(float v) { return aie::broadcast<bfloat16, 64>(bfloat16(v)); }
INLINE B64 half(const A64 &a) { return a.to_vector<bfloat16>(); }
template <class P> INLINE P *mine(int at) { return (P *)(0x70000 + at); }
INLINE void acquire(int lock) { acquire_greater_equal(48 + lock, 1); }
INLINE void give(int lock) { release(48 + lock, 1); }
extern "C" void chain(const void *x, const void *w, const void *in, void *out, int step);
template <int A0, int A1> struct Pair {                             // two buffers in turn
  int at = A0;
  __attribute__((always_inline)) int next() { const int a = at; at ^= A0 ^ A1; return a; }
};
using PairX = Pair<kAtX0, kAtX1>;
using PairOut = Pair<kAtOut0, kAtOut1>;
INLINE void send(const A64 &a) {
  const v64accfloat v = a;
  put_mcd(extract_v16accfloat(v, 0)), put_mcd(extract_v16accfloat(v, 1)), put_mcd(extract_v16accfloat(v, 2)), put_mcd(extract_v16accfloat(v, 3));
}
INLINE A64 receive() {
  v64accfloat v = undef_v64accfloat();
  v = insert(v, 0, get_scd_v16accfloat()), v = insert(v, 1, get_scd_v16accfloat()), v = insert(v, 2, get_scd_v16accfloat()), v = insert(v, 3, get_scd_v16accfloat());
  return A64(v);
}
// post.py
extern "C" {
void squares(const void *x, const void *second_half, float *to);   // the sums of the squares of 16 tokens over the columns of all cores, to the end core
// 1 / sqrt(sum of the squares), 8 times each: [2 of 8 tokens][8 tokens][8]. The weights have the factor sqrt(1,024)
void norms(const float *sums, float *space, bfloat16 *to, const float *second_sums);
void linear_half(const bfloat16 *from, const bfloat16 *norms, bfloat16 *to, const void *bias);  // [16 of 8 rows][2 of 8 tokens][8][8]
void gelu_begin(const bfloat16 *u, bfloat16 *v);
void gelu_first(const bfloat16 *v, bfloat16 *r);
void gelu_next(const bfloat16 *v, bfloat16 *r);
void gelu_last(const bfloat16 *v, const bfloat16 *r, void *to, const bfloat16 *u);
void rotate_minus(const bfloat16 *a, const bfloat16 *b, void *to, const bfloat16 *table);  // 8 tiles. table: [4 of 8 numbers][2 of 8 tokens][cos, sin][8][8]
void rotate_plus(const bfloat16 *a, const bfloat16 *b, void *to, const bfloat16 *table);
void pack(const bfloat16 *from, const void *, void *to, int low, int high);  // 32 tiles through two shuffles
}
#if ROLE == 2
INLINE void rotate(const bfloat16 *from, const bfloat16 *table, char *to) {  // rotary positions: numbers j and j + 32 of a head are a pair
  for (int h = 0; h < 2; h++, from += 1024, to += 1152) rotate_minus(from, from + 512, to, table), rotate_plus(from + 512, from, to + 576, table);
}
// gelu(u) = max(u, 0) - m(|u|), m(a) = (1.75 - a / 2) times a polynomial of v = a / 2 - 1, 0 from a = 3.5. (The instructions tanh and exp2 are not exact enough.)
INLINE void gelu(const bfloat16 *u, void *to) {
  bfloat16 *const v = (bfloat16 *)(0x60000 + kAtSide), *const r = mine<bfloat16>(kAtSide);  // v in the memory of row 3, r in place of the halves
  gelu_begin(u, v), gelu_first(v, r), gelu_next(v, r), gelu_last(v, r, to, u);
}
#endif
// ---------------------------------------------------------------- attention: 128 queries of a head in this core, all keys and values pass by, 32 at a time
constexpr int kTiles = 128, kQueries = 9216;                       // [8 of 16 queries][8 of 8 numbers][2 of 8 queries]; bytes of them
// attention.py. q: [8 units][8][2]. k: [2 of 16 keys][8][2 of 8 keys], v turned: [8 of 8 numbers][4 of 8 keys]
// sums: [2 of 8 queries][8 units][9]: 8 x 8 numbers of the result, then the sums of the weights
extern "C" void weigh(const void *q, const void *k, void *to);
extern "C" void gather(const void *w, const void *v, float *sums, const void *ones);
// Loops of vision.cc that the second compilation, HOT, makes for speed; the rest of the end core is made for size
#define HOT_LOOP extern "C" __attribute__((noinline))
#if ROLE == 2 && !defined(HOT)
extern "C" {
void clear(float *to);
void finish(float *sums);
void reduce(float *sums);
void copy(const int32 *from, int32 *to);
void relay(int32 *to);
}
#else
#if ROLE == 2
HOT_LOOP void copy(const int32 *__restrict from, int32 *__restrict to) {
  for (int i = 0; i < 36; i++) chess_prepare_for_pipelining { aie::store_v(to, aie::load_v<16>(from)); from += 16, to += 16; }
}
HOT_LOOP void relay(int32 *__restrict to) {
  for (int i = 0; i < 36; i++) chess_prepare_for_pipelining { aie::store_v(to, aie::vector<int32, 16>(get_scd_v16int32())); to += 16; }
}
#endif
HOT_LOOP void clear(float *__restrict to) {
  const auto zero = aie::zeros<float, 16>();
  for (int i = 0; i < (kTiles + 16) * 4; i++) chess_prepare_for_pipelining { aie::store_v(to, zero); to += 16; }
}
#endif
#ifndef HOT
// The bytes that stay of 8 tiles of the weights, [4 of 8 keys][2 of 8 queries]: a row has an exponent and the numbers of 8 keys. The host sends them in place of weights
static __attribute__((noinline, minsize)) void mask(uint8_t *__restrict w, const uint8_t *table) {
  for (int part = 0; part < 8; part++)
    for (int i = 0; i < 9; i++) chess_prepare_for_pipelining { aie::store_v(w, aie::bit_and(aie::load_v<64>(w), aie::load_v<64>(table + 64 * i))); w += 64; }
}
#endif
#if ROLE < 2 || defined(HOT)
// sums / the sums of the weights as bfp16, in place
HOT_LOOP void finish(float *sums) {
  const float *__restrict from = sums, *__restrict other = sums + 72 * 64;
  Out out((bfp16ebs8 *)sums);
  for (int unit = 0; unit < 8; unit++) {
    alignas(64) bfloat16 r[128];
    for (int t = 0; t < 8; t++) {
      aie::store_v(r + t * 8, aie::broadcast<bfloat16, 8>(bfloat16(inv(from[512 + t * 8]))));
      aie::store_v(r + 64 + t * 8, aie::broadcast<bfloat16, 8>(bfloat16(inv(other[512 + t * 8]))));
    }
    const B64 r0 = aie::load_v<64>(r), r1 = aie::load_v<64>(r + 64);
    for (int i = 0; i < 8; i++) chess_prepare_for_pipelining {
      out.push(tile(A64(aie::mul(half(aie::accum<accfloat, 64>(aie::load_v<64>(from))), r0))));
      out.push(tile(A64(aie::mul(half(aie::accum<accfloat, 64>(aie::load_v<64>(other))), r1))));
      from += 64, other += 64;
    }
    from += 64, other += 64;
  }
}
// The sums of the cores above and these: on to the next core, or in place at the end
HOT_LOOP void reduce(float *sums) {
  const float *__restrict from = sums;
  float *__restrict to = sums;
  for (int i = 0; i < kTiles * 4 + 64; i++) chess_prepare_for_pipelining {
    aie::accum<accfloat, 16> a(aie::load_v<16>(from));
    from += 16;
#if ROLE > 0
    a = aie::add(a, aie::accum<accfloat, 16>(get_scd_v16accfloat()));
#endif
#if ROLE < 2
    put_mcd(v16accfloat(a));
#else
    aie::store_v(to, a.to_vector<float>()), to += 16;
#endif
  }
}
#endif
#ifndef HOT
#if ROLE == 2
INLINE void attention(const Plan &p, PairX &x, PairOut &out) {
#else
INLINE void attention(const Plan &p, PairX &x) {
#endif
  float *const sums = mine<float>(kAtW);
  uint8_t *const table = mine<uint8_t>(kAtMask);
  for (int i = 0; i < 576; i += 64) aie::store_v(table + i, aie::load_v<64>((const uint8_t *)sums + i));
  for (int head = 0; head < p.units + p.shared; head++) {
    const bool shared = head >= p.units;
    const int keys = shared ? p.part : p.keys, exist = keys - (shared ? p.part_masked : p.masked);
    acquire(kQFull);
#if ROLE == 2
    acquire_greater_equal(48 + kOutFree, 2), release(48 + kOutFree, 2);  // the weights are in the first buffer for the output
#endif
    clear(sums);
    for (int i = 0; i < keys; i++) {
      acquire(kXFull);
      const int in = x.next();
      weigh(mine<void>(kAtSide), mine<void>(in), mine<void>(kAtOut0));
      if (i >= exist) mask(mine<uint8_t>(kAtOut0), table);
      gather(mine<void>(kAtOut0), mine<void>(in + kPiece / 2), sums, p.ones);
      give(kXFree);
    }
    give(kQFree);
    if (shared) {
      reduce(sums);
#if ROLE < 2
      continue;
#endif
    }
    finish(sums);
    const int32 *__restrict from = (const int32 *)sums;
#if ROLE < 2
    for (int i = 0; i < kQueries / 64; i++) chess_prepare_for_pipelining { put_mcd(v16int32(aie::load_v<16>(from))); from += 16; }
#if ROLE == 1
    for (int i = 0; i < p.above * (kQueries / 64); i++) chess_prepare_for_pipelining put_mcd(get_scd_v16int32());
#endif
#else
    for (int part = 0; part < (shared ? 4 : 16); part++) {                      // of the cores in rows 2, 3, 4, 5: 4 each
      acquire(kOutFree);
      int32 *__restrict to = mine<int32>(out.next());
      if (part < 4) copy(from + part * 576, to);
      else relay(to);
      give(kOutFull);
    }
#endif
  }
}
#define NAME_(r) run##r
#define NAME(r) NAME_(r)
extern "C" __attribute__((minsize)) void NAME(ROLE)(int32 *) {
  const Plan &p = *mine<Plan>(kAtPlan);
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::store_v(mine<bfloat16>(kAtZero), aie::zeros<bfloat16, 32>());
  PairX x;
  Pair<kAtSide, kAtSide + (ROLE == 2 ? 2048 : 4096)> side;
#if ROLE == 2
  PairOut out;
  Pair<kAtSide, kAtSide + 4096> halves;
  bfloat16 *const temp = (bfloat16 *)(0x60000 + kAtTemp);
  float *const scratch = mine<float>(kAtScratch);
#endif
  for (;;) {
    acquire(kPlanFull);
    const int op = p.op;
    acquire(kWFull);
    if (op == kAttention) {
#if ROLE == 2
      attention(p, x, out);
#else
      attention(p, x);
#endif
      give(kWFree), give(kPlanFree);
      continue;
    }
    for (int unit = 0; unit < p.units; unit++) {
      acquire(kXFull);
      const void *in = mine<void>(x.next());
      if (op < kSum && !p.start) squares(in, (const char *)in + 2304, ROLE == 2 ? mine<float>(kAtScratch) : nullptr);
#if ROLE == 0
      if (p.start) {
        acquire(kSideFull);
        chain(in, mine<void>(kAtW), mine<void>(side.next()), nullptr, 64);
        give(kSideFree);
      } else chain(in, mine<void>(kAtW), mine<void>(kAtZero), nullptr, 0);
#elif ROLE == 1
      chain(in, mine<void>(kAtW), nullptr, nullptr, 0);
#else
      bfloat16 *also = nullptr;
      if (op >= kSum) acquire(kHalfFree), also = mine<bfloat16>(halves.next());
      chain(in, mine<void>(kAtW), nullptr, op == kPart ? also : temp, 0);
#endif
      give(kXFree);
#if ROLE < 2
      const v16accfloat none = extract_v16accfloat(v64accfloat(aie::zeros<accfloat, 64>()), 0);
      for (int i = 0; i < 16; i++) put_mcd(none);                  // chain() of the next core has begun with another unit
#else
      if (op < kSum && !p.start) norms(scratch, scratch + 192, (bfloat16 *)(scratch + 128), scratch + 64);
      if (op != kPart) {
        acquire(kOutFree);
        void *const to = mine<void>(out.next());
        const bfloat16 *const norm = (const bfloat16 *)(scratch + 128);
        if (op == kSum || p.start) for (int i = 0; i < 4; i++) aie::store_v((bfloat16 *)norm + i * 32, aie::broadcast<bfloat16, 32>(1.0f));
        if (op == kSum) {
          linear_half(temp, norm, also, p.bias), pack(also, nullptr, to, T512_1x2_lo, T512_1x2_hi);
        }
        else if (op == kGelu) {
          if (!unit) acquire_greater_equal(48 + kHalfFree, 2), release(48 + kHalfFree, 2);  // the halves of the pass before are out
          linear_half(temp, norm, temp, p.bias);
          gelu(temp, to);
        }
        else {
          linear_half(temp, norm, temp, p.bias);
          if (op == kRope) {
            acquire(kSideFull);
            rotate(temp, mine<bfloat16>(side.next()), (char *)to);
            give(kSideFree);
          } else if (op == kTurn) pack(temp, nullptr, to, T16_8x8_lo, T16_8x8_hi);
          else pack(temp, nullptr, to, T512_1x2_lo, T512_1x2_hi);
        }
        give(kOutFull);
      }
      if (op >= kSum) give(kHalfFull);
#endif
    }
    give(kWFree), give(kPlanFree);
  }
}
#endif
