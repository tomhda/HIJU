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
  int16_t shared, histories;                                       // blocks of 8 tokens in front of all questions, from the first one of the unit on. Pieces of history for each block
  uint32_t last;                                                   // the keys that count in the last one of them: the same byte 4 times
  int8_t start[32];                                                // of every block: where its question starts, in blocks from the first one of the unit on. Before the questions: the block itself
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
// A question goes on from the state behind the shared tokens, which stays as it is. What its own blocks add comes from their updates:
// state * k = shared state * k + sum of change * before_k. In the stream of a unit with questions, one or two pieces come in front of the DeltaPieces of both
// pairs for a block. A core copies its part, so that the buffers stay free for the next pieces.
constexpr int kBefore = 10, kBeforeHere = 8;                       // blocks of a question in front of the last one; those whose changes are next to the other data of a core
constexpr int kHistoryBytes = 1152, kMoreAt = kHistoryBytes + 320; // of a core in a piece; where the other changes are
struct History {
  uint8_t before[4][8][2][kTile];                                  // [pair, value head][block of the question]: {the k, the q} of this block [8 tokens] * k of that one [8 tokens]
};
static_assert(sizeof(History) == kPieceBytes);
static_assert(sizeof(Plan) == 384 && sizeof(ColumnPiece) == kPieceBytes && sizeof(Factors) == 576 && sizeof(DeltaPiece) == kPieceBytes);
