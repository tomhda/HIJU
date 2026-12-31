// Decoding of Qwen3.5-4B with one run for all layers. Two sets of 16 cores compute one token each. A core multiplies its own rows and keeps its own part of
// the residual; every core receives all results of its set. The work is a sequence of phases (npu/qwen35_shape.py): in each one a core takes chunks from its stream,
// exchanges numbers with the same core of the other set, sends blocks and takes those of all cores, then takes the weights behind these blocks.
// ROLE 0: cores 0 to 7, delta.h. ROLE 1: cores 8 to 15, attention.h.
#include "simd.h"
#include "../weights.h"
#define JOIN(name, role) name##_##role
#define JOINED(name, role) JOIN(name, role)
#define NAME(name) JOINED(name, ROLE)                              // both programs are in one design
struct Core {
  int32_t chunks, links, states, leaves, blocks, after;            // of this phase: decode_graph.py reads them
  int32_t core, set, at, left, round, op, arg, kind, column;
  float *linked;                                                   // see pass_link()
  alignas(64) float scale[32];                                     // 1 / the root mean square of the residual
  Init init;
  float down[kGroups * 32], own[64];                               // products: of the matrices behind an exchange, of the others
  Norms norms;
  float mixed_sum[16];
  bfloat16 mixed[512];                                             // 512 inputs of the matrices behind an exchange
  alignas(64) uint8_t special[0];
};
#if ROLE == 0
#include "delta.h"
#else
#include "attention.h"
#endif
static_assert(sizeof(Core) + sizeof(Mine) <= STATE_WORDS * 4);

// 32 inputs of the next product from `count` cores
NOINLINE SMALL void take_x(const Block *b, int count, float *sums, void *x) {
  ROLLED for (int i = 0; i < count; i++) {
    sums[i] = b[i].sum;
    copy(b[i].x, (bfloat16 *)x + i * 32, 64);
  }
}
NOINLINE SMALL void make_residual(Core &c, int i, Block *b) {
  if (i > 0) {
    const int at_h = (i - 1) * 32;
    copy(c.init.h + at_h, b->wide, 128);
    return put_x(times(times(at(c.init.h + at_h), at(c.norms.weight[c.arg] + at_h)), at(c.scale)), b->x, &b->sum);
  }
  A s = aie::zeros<accfloat, 32>();
  for (int j = 0; j < kGroups * 32; j += 32) {
    const F v = A(aie::add(load(c.init.h + j), at(c.down + j))).to_vector<float>();
    aie::store_v(c.init.h + j, v);
    const D d = split(acc(v));
    s = mac(s, d, d);
  }
  clear(c.down, sizeof(c.down));
  b->sum = total_of(s.to_vector<float>());
}
NOINLINE SMALL void take_residual(Core &c, int i, const Block *b) {
  if (i > 0) return take_x(b, 16, c.init.sums + (i - 1) * 16, c.init.x + (i - 1) * 512);
  alignas(64) float squares[32];
  clear(squares, sizeof(squares));
  ROLLED for (int j = 0; j < kCores; j++) squares[j] = b[j].sum;
  aie::store_v(c.scale, F(inverse_rms_of(total_of(at(squares)), 1.0f / kDim)));
}
// The sum of the two parts of an attention head
NOINLINE SMALL void take_attended(Core &c, int i, const Block *b) {
  b += kHalf;
  ROLLED for (int kv = 0; kv < kKv; kv++, b += 2) {
    const int to = i * 4 + kv;
    put_x(A(aie::add(load(b[0].wide), at(b[1].wide))).to_vector<float>(), c.mixed + to * 32, c.mixed_sum + to);
  }
}

extern "C" {
void NAME(send_one)(const int32 *own, int32 *out) { copy(own, out, 256); }
void NAME(send_two)(const int32 *before, const int32 *own, int32 *out) {
  copy(before, out, 256);
  copy(own, out + 64, 256);
}
void NAME(send_four)(const int32 *before, const int32 *own, const int32 *next, int32 *out) {
  copy(before, out, 512);
  copy(own, out + 128, 256);
  copy(next, out + 192, 256);
}
SMALL void NAME(open)(int32 *state, int32_t core, int32_t set) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  Core &c = *(Core *)state;
  clear(&c, sizeof(Core));
  c.core = core, c.set = set;
  c.init.script[1] = Entry{.op = kInit, .repeat = 1, .chunks = 2};
}
// Begin the next phase.
SMALL void NAME(next)(int32 *state) {
  Core &c = *(Core *)state;
  c.round++;
  if (--c.left > 0) return;
  if (++c.at == c.init.period && --c.init.periods > 0) c.at = 0;
  const Entry &e = c.init.script[c.at];
  c.left = e.repeat, c.op = e.op, c.arg = e.arg, c.round = c.kind = c.column = 0;
  ROLLED for (int i = 0; i < 6; i++) (&c.chunks)[i] = (&e.chunks)[i];
  if (c.init.periods == c.init.first) c.after = e.after_first;
  if (c.op == kKeys) c.chunks = c.init.pieces;
}
SMALL void NAME(take_chunk)(int32 *state, int32_t i, int32 *chunk) {
  Core &c = *(Core *)state;
  if (c.op == kInit) {
    if (i == c.set) copy(chunk, &c.init, sizeof(Init)), c.at = -1;
    return;
  }
  if (c.op == kResidual) return copy(chunk, &c.norms, sizeof(Norms));
#if ROLE == 0
  if (c.op == kUnitA) return start_unit(c, chunk);
  if (c.op == kUnitB) return start_pass(c, chunk);
#else
  if (c.op == kTail) return start_attention(c, chunk);
  if (c.op == kKeys) {
    if (i == 0) own_tokens(c);
    return take_keys(c, chunk);
  }
#endif
  const int row = i >= kGroups, column = row ? i - kGroups : i;
  (c.op == kLogits ? coarse_product : product)((const bfloat16 *)c.init.x + column * 512, c.init.sums + column * 16, (const uint8_t *)chunk, column == 0, c.own + row * 32);
}
// The first token of a run sends to the second one
SMALL void NAME(pass_link)(int32 *state, int32_t i, float *link) {
  Core &c = *(Core *)state;
  float *const own = c.linked + i * 32;
  if (c.set == 0) copy(own, link, 128);
  else copy(link, own, 128);
#if ROLE == 0
  if (c.op == kUnitB && c.set && i + 1 == c.links) settle(c);
#endif
}
SMALL void NAME(make_block)(int32 *state, int32_t i, int32 *block) {
  Core &c = *(Core *)state;
  Block *b = (Block *)block;
  if (c.op == kResidual) return make_residual(c, i, b);
  if (c.op == kForward) return put_x(times(F(silu_of(at(c.own))), at(c.own + 32)), b->x, &b->sum);
#if ROLE == 0
  if (c.op == kMixed) {
    const int from = c.round * 2 + i;
    b->sum = mine(c).ready_sum[from];
    return copy(mine(c).ready + from * 32, b->x, 64);
  }
#else
  if (c.op == kTotals) {
    ROLLED for (int q = 0; q < kQueries; q++) b->wide[q] = total_of(at(mine(c).total[q]));
    return;
  }
  if (c.op == kAttended) return make_attended(c, i, b);
#endif
  copy(c.own + i * 32, b->wide, 128);
}
SMALL void NAME(take_block)(int32 *state, int32_t i, const int32 *blocks) {
  Core &c = *(Core *)state;
  const Block *b = (const Block *)blocks;
  if (c.op == kResidual) return take_residual(c, i, b);
  if (c.op == kForward) return take_x(b, 16, c.mixed_sum, c.mixed);
  if (c.op == kMixed) return take_x(b, 8, c.mixed_sum + i * 8, c.mixed + i * 256);
  if (c.op == kAttended) return take_attended(c, i, b);
#if ROLE == 0
  if (c.op == kInDelta) take_products(c, b);
#else
  if (c.op == kInFull) take_products(c, b);
  if (c.op == kTotals) {
    b += c.core & ~1;
    aie::store_v(mine(c).factor, F(inverse_of(A(aie::add(load(b[0].wide), at(b[1].wide))).to_vector<float>())));
  }
#endif
}
SMALL void NAME(take_after)(int32 *state, int32_t i, const int32 *chunk) {
  Core &c = *(Core *)state;
  const int group = i >= kGroups ? i - kGroups : i;
  product(c.mixed, c.mixed_sum, (const uint8_t *)chunk, false, c.down + group * 32);
}
}
