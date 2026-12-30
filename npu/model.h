// The numbers of the models. build.py chooses one of them for the kernels and the engine.
#pragma once

#ifdef MODEL_QWEN3                           // Qwen3-1.7B
constexpr const char *kArchitecture = "qwen3";
constexpr int kLayers = 28, kDim = 2048, kFfn = 6144, kHeads = 16, kKv = 8, kHead = 128, kVocab = 151936;
constexpr float kEps = 1e-6f;                // of the norms
constexpr int kConvolutions = 0;             // layers with a short convolution. All other layers have attention
constexpr bool kPostNorms = false;           // a norm behind the products whose results are added to the residual
constexpr bool kGates = false;               // a gate for every head
constexpr bool kDrafts = false;              // a draft model
constexpr bool kFirstApart = true;           // most of the attention goes to the first token: the host computes its part, see prefill.cc
constexpr bool attends(int) { return true; }
constexpr bool slides(int) { return false; } // the attention has a window
constexpr int kShifted = 3;                  // the first layers, whose feed-forward blocks have Q4_1 weights
constexpr double kTheta[2] = {1e6, 1e6};     // rotary embeddings of the full and of the sliding attention
constexpr int kRotated = 64;                 // pairs of numbers that the full attention rotates
constexpr int kControl = 151643, kControls = 26;  // <|endoftext|> to </think>: the logits of these tokens are always exact
#else                                        // LFM3-1.7B
constexpr const char *kArchitecture = "lfm3";
constexpr int kLayers = 24, kDim = 2048, kFfn = 7680, kHeads = 16, kKv = 4, kHead = 128, kVocab = 128000;
constexpr float kEps = 1e-5f;
constexpr int kConvolutions = 13;
constexpr bool kPostNorms = true, kGates = true, kDrafts = true, kFirstApart = false;
constexpr int kShifted = 0;
constexpr bool attends(int layer) { return layer >= 2 && layer % 2 == 0; }
constexpr bool slides(int layer) { return attends(layer) && layer % 4 == 0; }
constexpr double kTheta[2] = {1e6, 1e4};
constexpr int kRotated = 32;
constexpr int kControl = 124893, kControls = 14;  // <|pad|> to <|tool_call_end|>
#endif

// The products before the attention: queries, keys, values and gates
constexpr int kInputRows = kDim + 2 * kKv * kHead + (kGates ? kHeads : 0);
constexpr int kInputGroups = (kInputRows + 511) / 512, kInputs = kInputGroups * 512;
constexpr int kBlocks = kFfn / 512;          // rounds of the feed-forward products
constexpr int kAttentions = kLayers - kConvolutions, kConv = 7, kWindow = 256;  // kConv: tokens of a short convolution, kWindow: of the sliding attention
constexpr bool kSlides = kTheta[0] != kTheta[1];  // some layers have a sliding attention
// The keys and values of 32 positions for the NPU, in pieces: what is left of the keys behind 8 bits, the keys, the values, what is left of them (LFM3)
constexpr int kKeyPieces = kSlides ? 4 : 3;
