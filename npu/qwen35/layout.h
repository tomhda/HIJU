// Qwen3.5-4B: data layout shared by the NPU cores and the host.
// Two sets of 16 cores compute a token each. Cores 0 to 7 of a set also keep the states of the delta nets, cores 8 to 15 the keys and values.
#pragma once
#include <stdint.h>
#include "config.h"                                                // written by build.py from npu/qwen35_shape.py
constexpr int kCores = 16, kSets = 2, kHalf = 8, kChunkBytes = 9216;
constexpr int kGroups = kDim / 512, kQueries = kHeads / kKv, kPieces = 3;  // kPieces: chunks for the keys and values of 32 tokens
struct Entry { uint8_t op, arg, repeat, chunks, links, states, leaves, blocks, after, after_first, pad[2]; };  // a phase of the program: see next() in decode.cc
struct Init {                                                      // the first chunk of a token
  int32_t tokens, position, pieces, period, periods, first, pad[10];  // tokens: of the last run that count. position: of the first token. pieces: chunks of keys
                                                                   // and values. period: phases of four layers. first: `periods` for those with after_first
  float cos[kRotated], sin[kRotated];
  Entry script[40];
  uint8_t pad2[32];
  float h[kGroups * 32];                                           // the residual of this core
  float sums[kDim / 32];                                           // -136 * sum of 32 inputs
  uint16_t x[kDim];                                                // bfloat16
};
struct Block { float sum, pad[15], wide[32]; uint16_t x[32]; };    // what a core sends to all others of its set and to the host
struct Norms { float weight[2][kGroups * 32]; };
// The state of a key head, 18 chunks: what the last run left, then 16 chunks of rows
struct Tail { float k[128], d[2][128], a[2], pad[30]; };           // 1,664 bytes
struct UnitHead {
  int32_t tail[2][512];                                            // [token]
  float raw[2][512], old[2][512];                                  // products before the convolution: of the last run, of the two tokens before it
  uint16_t conv[4][512];
  float norm[128], bias[32], rate[32], pad[320];
};
struct AttentionTail { float query[kHead], key[kHead]; };          // norm weights, with the factor of the scores
static_assert(sizeof(Entry) == 12 && sizeof(Block) == 256 && sizeof(Init) == 6912 + 0 && sizeof(Tail) == 1664 && sizeof(UnitHead) == 2 * kChunkBytes);
