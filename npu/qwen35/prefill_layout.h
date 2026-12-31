// Prefill of Qwen3.5-4B: data layout shared by the NPU cores and the host. A run computes one step of a layer for a unit: two chunks of 128 tokens.
// Pairs of side 0 (rows 2 and 3) compute the products of chunk 0, those of side 1 (rows 4 and 5) the products of chunk 1, both from the same weights.
// In the delta nets and the attention, a pair has one of the 16 key or query heads for all 256 tokens.
#pragma once
#include <stdint.h>
#include "config.h"                                                // written by build.py from npu/qwen35_shape.py
constexpr int kColumns = 8, kChunk = 128, kUnit = 256;
constexpr int kPieceBytes = 4608, kResultBytes = 2304, kTile = 72; // a piece of the input streams, a buffer of results, 8 x 8 numbers in bfp16
constexpr int kGroupFloats = 512, kPartBytes = 1152;
struct Plan {                                                      // in the first piece of a product or of a step
  int32_t op, passes, pieces, pad0;                                // products: passes of 64 rows for each pair, pairs of pieces of 256 columns for each pass
  int32_t keys, first;                                             // attention: pieces of 32 keys; minus the position of the first token
  int32_t pad[10];
  struct Table {                                                   // for expand()
    uint8_t exponent[64];                                          // the first 8 bytes: exponents of a bfp16 value whose mantissas are integers
    uint16_t unit[64];                                             // the 8 x 8 identity in bfloat16
  } table;
  uint8_t ones[128];                                               // a tile
};
enum { kRowsOut, kGated, kAttention, kDelta };
struct ColumnPiece {                                               // 32 rows x 256 columns: 16 rows after the other 16, ordered by columns
  uint16_t scale[2][8][2][8];                                      // [16 rows][block of 32 columns][8 rows][row], bfloat16
  uint8_t value[2][32][2][8][4];                                   // [16 rows][8 columns][8 rows][column][8 rows], 4 bits with sign
};
// The delta nets. Tokens in blocks of 8, columns of a value head in two parts of 64. The state is [part][16][2 value heads][half of 8 columns x 128 rows],
// a buffer of results each: 2,048 bytes and 256 of padding. In front of every part of the state, 4 blocks have a piece with the values:
// [2 value heads][4 blocks][8 of 8 columns] tiles [8 columns][8 tokens].
struct Factors {                                                   // of a value head
  uint8_t old[2][kTile];                                           // diag(g A): from the state in memory to that of each token. g: state = g * numbers in memory
  uint8_t out[2][kTile], change[2][kTile];                         // from the errors v - old state * k to the outputs, to the updates of the state
  uint8_t again[kTile], pad[kTile];                                // factor * identity: for the numbers in memory, before all others
};
struct DeltaPiece {
  uint8_t rows[16][3][kTile];                                      // [8 rows of the state]: [8 tokens][8] of k, of q as two numbers
  Factors factors[2];
};
static_assert(sizeof(Plan) == 384 && sizeof(ColumnPiece) == kPieceBytes && sizeof(Factors) == 576 && sizeof(DeltaPiece) == kPieceBytes);
