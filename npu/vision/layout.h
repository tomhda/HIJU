// The layer of the vision tower on 32 cores: 8 columns of 4 cores. In a product, a core keeps the weights of 128 rows x 256 columns and all patches pass through it;
// the sums go down a column over the cascade: row 5 (top) has the columns 0-255 of 1,024, row 2 (end) the last ones and what comes behind the product.
#pragma once
#include <stdint.h>
constexpr int kTokens = 16, kRows = 128, kPiece = 4608, kWeights = 36864, kPlan = 448, kTile = 72;
enum Op { kLinear, kRope, kTurn, kGelu, kSum, kPart, kAttention };  // what the end core does with the sums. kLinear to kGelu: behind a LayerNorm
struct Plan {
  int32_t op, units;                                               // units: of 16 tokens
  int32_t start;                                                   // 1: the sums start with the numbers of the second stream, and no LayerNorm in front
  int32_t keys;                                                    // attention: pieces of 32 keys
  int32_t above;                                                   // cores above this one
  int32_t masked;                                                  // attention: the last pieces with keys that do not exist
  int32_t shared;                                                  // attention: heads behind the first units, whose keys the 4 cores of a column share
  int32_t part, part_masked;                                       // pieces of this core for these
  int32_t pad[7];
  uint16_t bias[16][8];                                            // of the rows, bfloat16
  uint8_t ones[128];                                               // the 8 x 8 identity
};
// Addresses in the memory of every core. Banks of 16 KB
constexpr int kAtPlan = 0x600, kAtZero = 0x7C0, kAtX0 = 0x800, kAtX1 = 0x1A00, kAtOut0 = 0x2C00, kAtScratch = 0x3C00,
              kAtW = 0x4000, kAtSide = 0xD000, kAtOut1 = 0xF400, kAtMask = 0xFD00;
constexpr int kAtTemp = 0x2C00;                                    // of the core above the end core
enum Lock { kXFree, kXFull, kPlanFree, kPlanFull, kWFree, kWFull, kSideFree, kSideFull, kOutFree, kOutFull, kHalfFree, kHalfFull, kQFree, kQFull };
static_assert(sizeof(Plan) == kPlan);
