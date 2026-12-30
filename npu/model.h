// The numbers of the model. build.py writes config.h from a file in configs/: see shape.py.
#pragma once
#include "config.h"

constexpr bool attends(int layer) { return kKinds[layer] != 'c'; }  // the other layers have a short convolution
constexpr bool slides(int layer) { return kKinds[layer] == 's'; }   // the attention has a window

constexpr int kGroups = kDim / 512;          // of the residual: a group has 32 rows for each of 16 cores. The columns of a product also come 512 at a time
constexpr int kMixed = kHeads * kHead, kMixedGroups = kMixed / 512;  // numbers of all queries, and of what the attention returns
// The products before the attention: queries, keys, values and gates
constexpr int kInputRows = kMixed + 2 * kKv * kHead + (kGates ? kHeads : 0);
constexpr int kInputGroups = (kInputRows + 511) / 512, kInputs = kInputGroups * 512;
constexpr int kBlocks = kFfn / 512;          // rounds of the feed-forward products
constexpr int kAttentions = kLayers - kConvolutions;
// The keys and values of 32 positions for the NPU, in pieces: what is left of the keys behind 8 bits, the keys, the values, what is left of them (LFM3)
constexpr int kKeyPieces = kSlides ? 4 : 3;
