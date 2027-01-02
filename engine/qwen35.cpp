// Decoder for Qwen3.5-4B. The NPU computes all layers for a token, or for two that follow each other, in one run (npu/qwen35/decode.cc). The host packs the
// keys and values for the later runs and computes the logits of the best tokens again. Another layer of the model (multi-token prediction) guesses the second
// token of the next run. Prompts take 256 tokens at once (qwen35_prefill.h). A model with attention in two directions (kTwoWay) only reads: there is no decoder.
#include "../npu/qwen35/layout.h"
#include "common.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <array>
#include <atomic>
#include <numeric>

namespace {
#include "check.h"
#include "qwen35_weights.h"

constexpr int kKeyBlock = kPieces * kChunkBytes, kKeyBlocks = kPositions / 32;  // the keys and values of 32 positions
constexpr int kSlots = 4;                                          // for texts that stay in memory, see Prefill
constexpr bool delta(int l) { return l % 4 < 3; }                  // the other layers have attention
constexpr int in_chunks(int l) { return kIn[!delta(l)] * kGroups; }  // of the products in front of a DeltaNet or of the attention
constexpr int out_chunks(int l) { return 8 * kGroups * (delta(l) ? kOutParts : 1); }
constexpr int ffn_chunks(int l) { return kFfn / 512 * (2 + (l < kShifted ? kDownParts : 1)) * kGroups; }

void flush(const void* data, size_t bytes) {
  const char* const end = static_cast<const char*>(data) + bytes;
  for (const char* p = reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(data) & ~uintptr_t(63)); p < end; p += 64) _mm_clflushopt(p);
}
void finish(xrt::run& run, const char* name) {
  const auto state = run.wait(std::chrono::milliseconds(2000));
  require(state == ERT_CMD_STATE_COMPLETED, std::string("NPU run failed: ") + name + " state " + std::to_string(state));
}
struct Angles {                                                    // the rotary embedding of a position in time, height and width: its numbers take turns
  float cos[kRotated], sin[kRotated];
  Angles() = default;
  explicit Angles(int at) : Angles(std::array{at, at, at}.data()) {}  // of text
  explicit Angles(const int* at) {
    static const auto speed = [] { std::array<double, kRotated> s; for (int i = 0; i < kRotated; i++) s[i] = std::pow(kTheta, -double(i) / kRotated); return s; }();
    for (int i = 0; i < kRotated; i++) cos[i] = float(std::cos(at[i % 3] * speed[i])), sin[i] = float(std::sin(at[i % 3] * speed[i]));
  }
  void turn(float* v) const {
    for (int i = 0; i < kRotated; i += 16) {
      const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + kRotated + i), p = _mm512_loadu_ps(cos + i), q = _mm512_loadu_ps(sin + i);
      _mm512_storeu_ps(v + i, _mm512_fnmadd_ps(b, q, _mm512_mul_ps(a, p))), _mm512_storeu_ps(v + kRotated + i, _mm512_fmadd_ps(a, q, _mm512_mul_ps(b, p)));
    }
  }
};

// ---------------------------------------------------------------- what both programs use
// The files, the keys and values. The attention of layer 4 k + 3 has number k, that of the layer that guesses has number kPeriods.
struct Memory {
  Gguf file;
  std::unique_ptr<Gguf> guess;                                     // the layer that guesses the next token, or null
  xrt::device device{0};
  const uint8_t* table;                                            // of the tokens, also the output layer
  std::vector<float> norm;                                         // of the output
  std::vector<float> token_norm, state_norm, guess_in, guess_out;  // of the layer that guesses: of the token, of the residual behind the last layer, of their projection, of the output
  std::vector<float> in_norm[kPeriods], q_norm[kPeriods + 1], k_norm[kPeriods + 1];  // of the layers with attention
  RowSums sums[kPeriods];                                          // of their keys and values
  Checks checks;
  std::vector<float> keys, values;                                 // [attention][key head][position][kHead]
  xrt::bo slots[kSlots], &packed = slots[0];                       // [key head][attention][32 positions][kKeyBlock], then the same for the layer that guesses. packed: that of the decoder

  Memory(const std::string& path, const std::string& guess_path) : file(path) {
    table = file.at("token_embd.weight", 14, {kDim, kVocab}).data;
    norm = file.floats("output_norm.weight", {kDim});
    if (!guess_path.empty()) {
      guess = std::make_unique<Gguf>(guess_path);
      token_norm = guess->floats("blk.32.nextn.enorm.weight", {kDim}), state_norm = guess->floats("blk.32.nextn.hnorm.weight", {kDim});
      guess_in = guess->floats("blk.32.attn_norm.weight", {kDim}), guess_out = guess->floats("blk.32.nextn.shared_head_norm.weight", {kDim});
    }
    for (int k = 0; k < kPeriods + (guess != nullptr); k++) {
      const Gguf& from = k < kPeriods ? file : *guess;
      const std::string p = "blk." + std::to_string(k < kPeriods ? k * 4 + 3 : kLayers) + ".";
      q_norm[k] = from.floats(p + "attn_q_norm.weight", {kHead}), k_norm[k] = from.floats(p + "attn_k_norm.weight", {kHead});
      if (k == kPeriods) break;
      in_norm[k] = from.floats(p + "attn_norm.weight", {kDim});
      Rows rows;
      for (const char* name : {"attn_k.weight", "attn_v.weight"}) add_rows(rows, from, p + name, kDim, kKv * kHead);
      sums[k].read(rows);
    }
    keys.resize(size_t(kPeriods + 1) * kKv * kPositions * kHead), values.resize(keys.size());
  }
  static void add_rows(Rows& to, const Gguf& from, const std::string& name, uint64_t columns, uint64_t count) {  // of a Q4_0 matrix
    const auto& t = from.at(name, 2, {columns, count});
    for (uint64_t r = 0; r < count; r++) to.push_back(t.data + r * (columns / 32 * 18));
  }
  float* key(int k, int kv, int at) { return &keys[((size_t(k) * kKv + kv) * kPositions + at) * kHead]; }
  float* value(int k, int kv, int at) { return &values[((size_t(k) * kKv + kv) * kPositions + at) * kHead]; }
  void clear(int k, int kv, int at) { std::fill_n(key(k, kv, at), kHead, 0.f), std::fill_n(value(k, kv, at), kHead, 0.f); }
  static size_t place(int k, int kv) { return (k < kPeriods ? size_t(kv) * kPeriods + k : size_t(kKv) * kPeriods + kv) * kKeyBlocks * kKeyBlock; }
  // Keys and values of 32 positions, those from `begin` to `end` (8 positions each): k [32 of 8 numbers][4 of 8 keys][8 keys][8], what is left of k, v [32 of 8 numbers][4 of 8 keys][8][8 keys]
  void pack(int slot, int k, int kv, int block, int begin, int end) {
    constexpr int kTile = 72;
    uint8_t* const all = slots[slot].map<uint8_t*>() + place(k, kv) + size_t(block) * kKeyBlock;
    for (int eight = std::max(block * 4, begin); eight < std::min(block * 4 + 4, end); eight++) {
      const float *a = key(k, kv, eight * 8), *v = value(k, kv, eight * 8);
      uint8_t* to = all + eight % 4 * kTile;
      for (int i = 0; i < kHead / 8; i++, to += 4 * kTile)
        for (int t = 0; t < 8; t += 2) {
          put(to + t * 9, put(to + kChunkBytes + t * 9, _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(a + t * kHead + i * 8)), _mm256_loadu_ps(a + (t + 1) * kHead + i * 8), 1)));
          alignas(64) float r[16];
          for (int j = 0; j < 16; j++) r[j] = v[j % 8 * kHead + i * 8 + t + j / 8];
          put(to + 2 * kChunkBytes + t * 9, _mm512_load_ps(r));
        }
    }
    if (end - begin > 1) return flush(all, kKeyBlock);
    for (int i = 0; i < kHead / 8; i++) for (int piece = 0; piece < kPieces; piece++) flush(all + (i * 4 + begin % 4) * kTile + piece * kChunkBytes, kTile);
  }
  void pack(int k, int kv, int eight) { pack(0, k, kv, eight / 4, eight, eight + 1); }
};

// The projection of the layer that guesses, on the CPU: the inputs with 8 bits for every 32 of them, times 4-bit weights
class Projection {
 public:
  void load(const Tensor& t) {
    scale_.resize(size_t(kDim) * kBlocks), value_.resize(size_t(kDim) * kBlocks * 16);
    for (size_t i = 0; i < scale_.size(); i++) scale_[i] = half(t.data + i * 18), std::memcpy(&value_[i * 16], t.data + i * 18 + 2, 16);
  }
  void operator()(const float* x, float* y) {
    for (int b = 0; b < kBlocks; b++) {
      const __m512 v0 = _mm512_loadu_ps(x + b * 32), v1 = _mm512_loadu_ps(x + b * 32 + 16);
      const float s = std::max(_mm512_reduce_max_ps(_mm512_abs_ps(v0)), _mm512_reduce_max_ps(_mm512_abs_ps(v1))) / 127;
      const __m512 k = _mm512_set1_ps(s > 0 ? 1 / s : 0);
      const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, k)), i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, k));
      _mm_store_si128(reinterpret_cast<__m128i*>(q_ + b * 32), _mm512_cvtepi32_epi8(i0)), _mm_store_si128(reinterpret_cast<__m128i*>(q_ + b * 32 + 16), _mm512_cvtepi32_epi8(i1));
      for (int i = 0; i < 8; i++) step_[b / 2][b % 2 * 8 + i] = s;
      zero_[b] = 8 * s * _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
    }
    const __m512i low = _mm512_set1_epi8(15), pairs = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < kDim; r++) {
      const float* s = &scale_[size_t(r) * kBlocks];
      const uint8_t* w = &value_[size_t(r) * kBlocks * 16];
      __m512 sum = _mm512_setzero_ps();
      for (int b = 0; b < kBlocks; b += 16) sum = _mm512_fnmadd_ps(_mm512_loadu_ps(s + b), _mm512_load_ps(zero_ + b), sum);
      for (int b = 0; b < kBlocks; b += 2) {
        const __m512i two = _mm512_permutex2var_epi64(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + b * 16))), _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3), _mm512_setzero_si512());
        const __m512i bits = _mm512_and_si512(_mm512_mask_srli_epi16(two, 0xff00ff00, two, 4), low);  // low halves of the bytes, then the high ones
        const __m512 n = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), bits, _mm512_load_si512(q_ + b * 32)));
        sum = _mm512_fmadd_ps(_mm512_mul_ps(n, _mm512_load_ps(step_[b / 2])), _mm512_permutexvar_ps(pairs, _mm512_castps128_ps512(_mm_loadu_ps(s + b))), sum);
      }
      y[r] = _mm512_reduce_add_ps(sum);
    }
  }

 private:
  static constexpr int kInputs = 2 * kDim, kBlocks = kInputs / 32;
  std::vector<float> scale_;                                       // [row][block]
  std::vector<uint8_t> value_;                                     // [row][block][16]: q + 8
  alignas(64) int8_t q_[kInputs];
  alignas(64) float step_[kBlocks / 2][16], zero_[kBlocks];        // of two blocks; 8 * the sum of a block
};

struct Sampling {
  const int *seen, *banned;                                        // tokens in the text so far; tokens that must not come
  int seen_count, banned_count, top_k;
  float temperature, penalty, top_p, presence;                     // for the tokens in `seen`: penalty divides positive logits, presence is subtracted
  const double* numbers;                                           // from 0 to 1, one for each token
};

// ---------------------------------------------------------------- one token or two in a run
class Decoder {
 public:
  int position = 0, shift = 0;                                     // tokens in the context; the place of the next one in the text minus that: other than 0 behind a picture

  Decoder(Memory& memory, const std::string& folder) : m(memory) {
    const xrt::xclbin bin(read_file(folder + "/decode.xclbin"));
    context_ = xrt::hw_context(m.device, m.device.register_xclbin(bin));
    kernel_ = xrt::kernel(context_, bin.get_kernels().at(0).get_name());
    for (int r = 0; r < 2; r++) streams_[r] = xrt::bo(m.device, size_t(kStep[r]) * 4 * kHalf, xrt::bo::flags::host_only, kernel_.group_id(3 + r));
    m.packed = xrt::bo(m.device, Memory::place(kPeriods, kKv), xrt::bo::flags::host_only, kernel_.group_id(5));
    std::memset(m.packed.map<char*>(), 0, m.packed.size()), m.packed.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    results_ = xrt::bo(m.device, size_t(kRounds + 2 * kHeadRounds) * kCores * sizeof(Block) * kSets, xrt::bo::flags::host_only, kernel_.group_id(6));
    first_norm_ = m.file.floats("blk.0.attn_norm.weight", {kDim});
    open(kPlain, folder + "/decode_no_head.bin", kPeriods, kRounds);
    open(kHeadToo, folder + "/decode.bin", kPeriods, kRounds + 2 * kHeadRounds);
    if (m.guess) open(kGuess, folder + "/guess.bin", 1, kGuessRounds), projection_.load(m.guess->at("blk.32.nextn.eh_proj.weight", 2, {2 * kDim, kDim}));
    load();
  }
  ~Decoder() {
    if (running_) running_->run.wait(std::chrono::milliseconds(2000));
    CloseHandle(timer_);
  }
  // The states of head `unit` * 8 + n in front of layer l
  uint8_t* states(int l, int n, int unit) { return stream(0, n) + (state_chunk_[l] + size_t(unit) * kStateChunks) * kChunkBytes; }
  // The context has `count` tokens now, whose keys, values and states come from elsewhere.
  void go_on(int count) { position = count, last_ = 1, pending_ = 0, guessed_ = m.guess ? count : 0, forget(kPeriods + (m.guess != nullptr)); }
  void clear_states() {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < kHalf; n++)
      for (int l = 0; l < kLayers; l++)
        for (int u = 0; u < 2 * delta(l); u++)
          for (int i = 0; i < kStateChunks; i++) {
            const size_t bytes = i == 0 ? offsetof(UnitHead, conv) : i == 1 ? 0 : 8192;
            std::memset(states(l, n, u) + size_t(i) * kChunkBytes, 0, bytes), flush(states(l, n, u) + size_t(i) * kChunkBytes, bytes);
          }
    _mm_sfence();
  }
  // Append one token or two. logits: null or kVocab values for the last one, the largest ones with the weights of the file
  void step(const int* tokens, int count, float* logits) {
    Program& p = programs_[logits ? kHeadToo : kPlain];
    advance(p, tokens, count, logits ? count - 1 : count);
    if (logits) refine(p, count - 1, logits);
    finish();
  }
  // Append one token or two. rows: [token][kDim], the inputs of the output layer
  void read(const int* tokens, int count, float* rows) { advance(programs_[kPlain], tokens, count, count), std::memcpy(rows, after_, count * sizeof after_[0]), finish(); }
  // Append tokens[0], and tokens[1] if it is the token drawn behind tokens[0]. out[i]: the token drawn behind token i. Returns whether tokens[1] was right.
  int follow(const int* tokens, int count, int* out, const Sampling& how) {
    require(how.temperature >= 0 && how.penalty >= 1 && how.presence >= 0 && how.top_p > 0 && how.top_k >= 1 && how.top_k + how.banned_count <= 1024, "unexpected sampling parameters");
    Program& p = programs_[kHeadToo];
    advance(p, tokens, count, 0);
    const auto set = [&](uint8_t seen, uint8_t banned) {
      for (int i = 0; i < how.seen_count; i++) mark_[how.seen[i]] = seen;
      for (int i = 0; i < how.banned_count; i++) mark_[how.banned[i]] = banned;
    };
    set(1, 2);
    out[0] = draw(p, 0, how, -1);
    const bool right = count > 1 && out[0] == tokens[1];
    if (right) out[1] = draw(p, 1, how, tokens[1]);
    set(0, 0);
    finish();
    if (count > 1 && !right) back();
    return right;
  }
  // The second token of the last run does not count.
  void back() { last_ = 1, position--, pending_ = std::min(pending_, 1), forget(kPeriods); }
  // A guess for the token behind `token`, which comes next. -1: there is none
  int guess(int token) {
    if (!m.guess || pending_ == 0 || guessed_ + pending_ != position) return -1;
    Program& p = programs_[kGuess];
    const int count = pending_, tokens[2] = {count > 1 ? second_ : token, token};
    lengths(p, guessed_);
    for (int s = 0; s < kSets; s++) {
      const int i = std::min(s, count - 1);
      if (s == i) {
        row6(m.table + size_t(tokens[i]) * kRow6, h_);
        rms_norm(h_, m.token_norm.data(), kDim, both_), rms_norm(after_[i], m.state_norm.data(), kDim, both_ + kDim);
        projection_(both_, h_);
      }
      send(p, s, h_, m.guess_in.data(), guessed_ + i, guessed_);
    }
    compute(p, count);
    for (int s = 0; s < count; s++) remember(kPeriods, blocks(p, s, kKeyRound), guessed_ + s);
    _mm_sfence();
    alignas(64) float x[kDim];
    residual(p, count - 1, h_), rms_norm(h_, m.guess_out.data(), kDim, x);
    collect(p, count - 1, count);
    const auto best = best_of(p, count - 1, x, 1, 0, 3, errors_[1], [](float v, int) { return v; });
    finish();
    guessed_ += count, pending_ = 0;
    return best[0].second;
  }

 private:
  enum { kPlain, kHeadToo, kGuess, kPrograms };                    // without the output layer, with it, the layer that guesses
  static constexpr const char* kNames[kPrograms] = {"decode without the output layer", "decode", "guess"};
  static constexpr double kEarly[kPrograms] = {0.7, 1.2, 0.6};     // ms: the host wakes up before the usual end of the run by this
  static constexpr int kMark = 0x7fdeadbe;                         // a NaN that no result contains
  static constexpr int kVectors = kVocab / kLanes, kPart = 16, kParts = (2 * kHeadRounds + kPart - 1) / kPart;  // the host reads kPart rounds of the output layer at once
  static constexpr int kDeltaRounds = kIn[0] + 16 + 2 * (kGroups + 1) + kFfn / 512, kKeyRound = 16;  // of a layer with a DeltaNet; round of the first keys in a layer with attention
  using Choice = std::pair<float, int>;                            // logit and token
  struct Program {
    int kind = 0, periods = 0, rounds = 0, pieces = kPiecesMark * 2;  // pieces: of 32 positions, for each stream of keys and values
    uint32_t words = 0;
    xrt::bo code;
    xrt::run run;
    std::vector<size_t> lengths;                                   // where the instructions have the length of the keys
    double usual = 0;                                              // ms from the start of a run to the last result
    int body() const { return rounds - (kind == kPlain ? 0 : 2 * kHeadRounds); }  // rounds in front of the output layer
    int body_mark() const { return kind == kPlain ? rounds - 1 : body() + 4; }    // when this round is there, all of the body is
  };

  uint8_t* stream(int role, int n) { return streams_[role].map<uint8_t*>() + size_t(n) * kStep[role] * 4; }
  const Block* blocks(const Program& p, int s, int round) const { return results_.map<const Block*>() + (size_t(s) * p.rounds + round) * kCores; }
  static void rows(const Block* from, int count, float* y) {
    for (int i = 0; i < count / 32; i++) std::memcpy(y + i * 32, from[i].wide, 128);
  }
  void open(int kind, const std::string& path, int periods, int rounds) {
    Program& p = programs_[kind];
    const auto data = read_file(path);
    p.kind = kind, p.periods = periods, p.rounds = rounds, p.words = static_cast<uint32_t>(data.size() / 4);
    p.code = xrt::bo(m.device, data.size(), xrt::bo::flags::cacheable, kernel_.group_id(1));
    std::memcpy(p.code.map<char*>(), data.data(), data.size());
    for (size_t i = 0; i < p.words; i++)
      if (p.code.map<uint32_t*>()[i] == uint32_t(kPiecesMark) * kKeyBlock / 4) p.lengths.push_back(i);
    require(p.lengths.size() == size_t(kHalf) * periods, "the instructions do not match npu/qwen35_shape.py");
    p.run = xrt::run(kernel_);
    p.run.set_arg(0, 3u), p.run.set_arg(1, p.code), p.run.set_arg(2, p.words), p.run.set_arg(3, streams_[0]), p.run.set_arg(4, streams_[1]), p.run.set_arg(5, m.packed), p.run.set_arg(6, results_);
  }

  // -------------------------------------------------------------- weights
  void load() {
    std::vector<size_t> at(kCores, 2 * kChunkBytes), behind(kCores);
    for (int l = 0; l < kLayers; l++) {
      state_chunk_[l] = at[0] / kChunkBytes + in_chunks(l) + kGroups;
      load_layer(m.file, l, l, l + 1 < kLayers ? m.file.floats("blk." + std::to_string(l + 1) + ".attn_norm.weight", {kDim}) : m.norm, at);
    }
    for (int c = 0; c < kCores; c++) behind[c] = size_t(kGuessAt[c / kHalf] + 2) * kChunkBytes;
    if (m.guess) load_layer(*m.guess, kLayers, kLayers + 3, m.guess_out, behind);  // l: any other layer with attention
    sums_.start(kVocab, kDim);
#pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < kCores; c++) {
      std::vector<float> rows(size_t(64) * kDim);
      uint8_t* to = stream(c / kHalf, c % kHalf) + at[c];
      for (int r = 0; r < kHeadRounds; r++) {
        const auto row = [&](int i) { return size_t((r * 2 + i / kRows) * kCores + c) * kRows + i % kRows; };
        for (int i = 0; i < 64; i++)
          if (row(i) < kVocab) row6(m.table + row(i) * kRow6, &rows[size_t(i) * kDim]);
          else std::fill_n(&rows[size_t(i) * kDim], kDim, 0.f);
        for (int g = 0; g < kGroups; g++, to += kChunkBytes) pack2(&rows[size_t(g) * 512], to);
        for (int i = 0; i < 64 && row(i) < kVocab; i++)
          for (int b = 0; b < kDim; b += 64) {                     // what the NPU gets, for the checks
            uint8_t level[64];
            alignas(64) float v[64];
            const float scale = coarse(&rows[size_t(i) * kDim + b], level);
            for (int j = 0; j < 64; j++) v[j] = (level[j] - 1.5f) * scale;
            sums_.add(row(i), b, v, 64);
          }
      }
    }
    sums_.finish();
    for (auto& bo : streams_) bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  // The weights of block `number` of a file as layer l. next: the norm behind it. at: where the streams go on
  void load_layer(const Gguf& file, int number, int l, const std::vector<float>& next, std::vector<size_t>& at) {
    const std::string p = "blk." + std::to_string(number) + ".";
    Rows in, gate, up, out, down;
    std::vector<float> down_values, out_values, rate_a, rate_b, conv, unit_norm, bias, rate;
    const auto weight = file.floats(p + "post_attention_norm.weight", {kDim});
    const bool shifted = l < kShifted;
    Memory::add_rows(gate, file, p + "ffn_gate.weight", kDim, kFfn), Memory::add_rows(up, file, p + "ffn_up.weight", kDim, kFfn);
    if (shifted) down_values = values(file.at(p + "ffn_down.weight", 3, {kFfn, kDim}));
    else Memory::add_rows(down, file, p + "ffn_down.weight", kFfn, kDim);
    if (delta(l)) {
      Memory::add_rows(in, file, p + "attn_qkv.weight", kDim, 8192), Memory::add_rows(in, file, p + "attn_gate.weight", kDim, 4096);
      out_values = values(file.at(p + "ssm_out.weight", 13, {4096, kDim}));
      rate_a = values(file.at(p + "ssm_alpha.weight", 8, {kDim, 32})), rate_b = values(file.at(p + "ssm_beta.weight", 8, {kDim, 32}));
      for (float& v : rate_a) v = -v;
      conv = file.floats(p + "ssm_conv1d.weight", {4, 8192}), unit_norm = file.floats(p + "ssm_norm.weight", {128});
      bias = file.floats(p + "ssm_dt.bias", {32}), rate = file.floats(p + "ssm_a", {32});
    } else {
      in = queries(file, p);
      Memory::add_rows(in, file, p + "attn_k.weight", kDim, 1024), Memory::add_rows(in, file, p + "attn_v.weight", kDim, 1024);
      Memory::add_rows(out, file, p + "attn_output.weight", 4096, kDim);
    }
#pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < kCores; c++) {
      const int role = c / kHalf, n = c % kHalf;
      uint8_t* to = stream(role, n) + at[c];
      const auto of = [](const Rows& list, size_t first) { return [&list, first](int r) { return list[first + r]; }; };
      const auto floats = [](const std::vector<float>& v, int columns, size_t first) { return [&v, columns, first](int r) { return &v[(first + r) * columns]; }; };
      const auto plain = [](int c) { return [c](int b) { return c * 16 + b; }; };
      for (int r = 0; r < kIn[!delta(l)]; r++)
        for (int g = 0; g < kGroups; g++, to += kChunkBytes) pack(of(in, size_t(r * kCores + c) * kRows), plain(g), to);
      if (role == 0 && delta(l)) {
        const auto value_head = [&](int i) { return n + i / 4 * 8 + i % 2 * 16; };
        for (int g = 0; g < kGroups; g++, to += kChunkBytes) {     // three parts of 8 rows, 8 rows with zeros
          std::vector<uint8_t> part(size_t(kChunkBytes) * 3);
          for (int k = 0; k < 3; k++)
            pack_part([&](int r) { return r / 8 == k ? &(r % 4 < 2 ? rate_a : rate_b)[size_t(value_head(r % 8)) * kDim] : nullptr; }, plain(g), k, &part[size_t(k) * kChunkBytes]);
          for (int b = 0; b < 16; b++)
            for (int i = 0; i < 576; i++) {
              const int row = i < 64 ? i / 2 : (i - 64) % 16 * 2;
              to[b * 576 + i] = part[size_t(std::min(row / 8, 2)) * kChunkBytes + b * 576 + i];
            }
        }
        for (int u = 0; u < 2; u++, to += size_t(kStateChunks) * kChunkBytes) {
          std::memset(to, 0, size_t(kStateChunks) * kChunkBytes);
          auto& h = *reinterpret_cast<UnitHead*>(to);
          for (int part = 0; part < 4; part++)
            for (int k = 0; k < 128; k++)
              for (int j = 0; j < 4; j++) h.conv[j][part * 128 + k] = brain(conv[(size_t(part < 2 ? part * 2048 + (n + u * 8) * 128 : 4096 + (n + u * 8 + (part - 2) * 16) * 128) + k) * 4 + j]);
          std::memcpy(h.norm, unit_norm.data(), 512);
          for (int v = 0; v < 2; v++) h.bias[u * 4 + v] = bias[n + u * 8 + v * 16], h.rate[u * 4 + v] = rate[n + u * 8 + v * 16];
        }
      }
      if (role == 1 && !delta(l)) {
        auto& t = *reinterpret_cast<AttentionTail*>(to);
        for (int i = 0; i < kHead; i++) t.query[i] = m.q_norm[l / 4][i] * 1.44269504f / 16, t.key[i] = m.k_norm[l / 4][i];
        to += kChunkBytes;
      }
      for (int r = 0; r < 8; r++, to += out_chunks(l) / 8 * size_t(kChunkBytes))
        for (int g = 0; g < kGroups; g++) {
          const size_t first = size_t(g * kCores + c) * kRows;
          uint8_t* const chunk = to + size_t(g) * kChunkBytes;
          if (delta(l)) pack_two(floats(out_values, 4096, first), [&](int b) { const int j = r * 2 + b / 8; return (b % 8 + j / 8 * 8 + j / 4 % 2 * 16) * 4 + j % 4; }, chunk, chunk + kGroups * kChunkBytes);
          else pack(of(out, first), [&](int b) { const int k = r * 4 + b / 4; return (b % 4 * 4 + k / 8) * 8 + k % 8; }, chunk);
        }
      auto& t = *reinterpret_cast<Norms*>(to);
      for (int g = 0; g < kGroups; g++) std::memcpy(t.weight[0] + g * 32, &weight[size_t(g * kCores + c) * 32], 128), std::memcpy(t.weight[1] + g * 32, &next[size_t(g * kCores + c) * 32], 128);
      to += kChunkBytes;
      for (int r = 0; r < kFfn / 512; r++) {
        for (const auto* list : {&gate, &up})
          for (int g = 0; g < kGroups; g++, to += kChunkBytes) pack(of(*list, size_t(r * kCores + c) * kRows), plain(g), to);
        for (int g = 0; g < kGroups; g++, to += kChunkBytes) {
          const size_t first = size_t(g * kCores + c) * kRows;
          if (shifted) pack_two(floats(down_values, kFfn, first), plain(r), to, to + kGroups * kChunkBytes);
          else pack(of(down, first), plain(r), to);
        }
        if (shifted) to += kGroups * kChunkBytes;
      }
      at[c] = to - stream(role, n);
    }
  }

 public:
  // The rows of attn_q: the queries of all heads, then their gates
  static Rows queries(const Gguf& file, const std::string& p) {
    Rows all, sorted;
    Memory::add_rows(all, file, p + "attn_q.weight", kDim, 8192);
    for (int part = 0; part < 2; part++)
      for (int i = 0; i < 4096; i++) sorted.push_back(all[i / kHead * 2 * kHead + part * kHead + i % kHead]);
    return sorted;
  }

 private:
  // -------------------------------------------------------------- inputs of a run
  // The first chunk of token s. h: the residual in front of the first layer, at: the position of the token, first: that of the first token of the run
  void send(const Program& p, int s, const float* h, const float* norm, int at, int first) {
    alignas(64) float x[kDim];
    static_assert(sizeof(Init) <= kChunkBytes);
    const bool guesses = p.kind == kGuess;
    rms_norm(h, norm, kDim, x);
    Init& t = init_;
    std::memset(&t, 0, sizeof t);
    for (int i = 0; i < kDim; i += 16) {
      const __m512i bits = _mm512_castps_si512(_mm512_load_ps(x + i)), odd = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(t.x + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, _mm512_set1_epi32(0x7fff)), odd), 16)));
    }
    for (int g = 0; g < kDim / 32; g++) {
      const auto back = [&](int i) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.x + g * 32 + i))), 16)); };
      t.sums[g] = -136 * _mm512_reduce_add_ps(_mm512_add_ps(back(0), back(16)));
    }
    const Angles angles(at + shift);
    std::memcpy(t.cos, angles.cos, sizeof t.cos), std::memcpy(t.sin, angles.sin, sizeof t.sin);
    t.tokens = last_, t.position = first, t.pieces = p.pieces * kPieces, t.periods = p.periods, t.first = guesses ? 0 : p.periods;
    for (int c = 0; c < kCores; c++) {
      const int role = c / kHalf;
      const auto& script = scripts_[p.kind][role];
      if (c % kHalf == 0) std::memset(t.script, 0, sizeof t.script), std::copy(script.begin(), script.end(), t.script), t.period = guesses ? static_cast<int>(script.size()) : kPeriod[role];
      for (int g = 0; g < kGroups; g++) std::memcpy(t.h + g * 32, h + (g * kCores + c) * 32, 128);
      uint8_t* to = stream(role, c % kHalf) + size_t(s + (guesses ? kGuessAt[role] : 0)) * kChunkBytes;
      std::memcpy(to, &t, sizeof t), flush(to, sizeof t);
    }
  }
  // How many keys a run reads
  static void lengths(Program& p, int position) {
    const int pieces = std::max(1, (position + 63) / 64);
    if (pieces == p.pieces) return;
    for (size_t at : p.lengths) p.code.map<uint32_t*>()[at] = uint32_t(pieces) * kKeyBlock / 4;
    p.pieces = pieces;
    p.code.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }

  // -------------------------------------------------------------- runs
  // Append the tokens. first: the first one whose logits are of interest. The run has not ended yet: see finish()
  void advance(Program& p, const int* tokens, int count, int first) {
    require(count >= 1 && count <= kSets && position + count <= kPositions, "one or two tokens within the context");
    if (pending_) guess(tokens[0]);                                // nobody has asked: the layer that guesses needs the keys of all tokens
    lengths(p, position);
    for (int s = 0; s < kSets; s++) {
      const int i = std::min(s, count - 1);
      if (s == i) row6(m.table + size_t(tokens[i]) * kRow6, h_);
      send(p, s, h_, first_norm_.data(), position + s, position);
    }
    compute(p, count, first);
    double error[kPeriods][kSets] = {};
#pragma omp parallel for schedule(static)
    for (int k = 0; k < kPeriods; k++)
      for (int s = 0; s < count; s++) {
        const Block* layer = blocks(p, s, k * kPeriodRounds + 3 * kDeltaRounds);
        remember(k, layer + kKeyRound * kCores, position + s, &error[k][s], layer - kGroups * kCores);
      }
    _mm_sfence();
    for (int s = 0; s < count; s++) residual(p, s, h_), rms_norm(h_, m.norm.data(), kDim, after_[s]);
    if (p.kind != kPlain) {
      collect(p, first, count);
      for (int s = first; s < count; s++) m.checks.note(Checks::kHead, sums_.error_of(RowSums::kAll, after_[s], signed_sum(s)));
    }
    for (const auto& e : error) for (int s = 0; s < count; s++) m.checks.note(Checks::kSingle, e[s]);
    position += count, last_ = count, pending_ = m.guess ? count : 0, second_ = tokens[count - 1];
  }
  // Start a run and wait for the body: everything but the output layer
  void compute(Program& p, int count, int first = -1) {
    if (first < 0) first = count - 1;
    for (int s = 0; s < count; s++) mark(blocks(p, s, p.body_mark()));
    for (int part = 0; part < kParts && p.kind != kPlain; part++)
      for (int s = first; s < count; s++) mark(blocks(p, s, part_end(p, part)));
    _mm_mfence();
    started_ = now();
    p.run.start(), running_ = &p;
    const double left = p.usual, limit = rest(p.usual, kEarly[p.kind]);
    for (int s = 0; s < count && running_; s++)
      if (!there(blocks(p, s, p.body_mark()), limit)) finish();
    if (p.kind == kPlain) p.usual = left == 0 ? now() - started_ : std::min(now() - started_, left + 0.05);
  }
  void finish() {
    if (!running_) return;
    Program& p = *running_;
    running_ = nullptr;
    ::finish(p.run, kNames[p.kind]);
  }
  static int part_end(const Program& p, int part) { return p.body() + std::min((part + 1) * kPart, 2 * kHeadRounds) - 1; }
  static void mark(const Block* round) {
    char* const at = reinterpret_cast<char*>(const_cast<Block*>(round));
    for (size_t i = 0; i < kCores * sizeof(Block); i += 64) _mm512_store_si512(at + i, _mm512_set1_epi32(kMark)), _mm_clflushopt(at + i);
  }
  static bool marked(const char* line) { return _mm512_cmpeq_epi32_mask(_mm512_load_si512(line), _mm512_set1_epi32(kMark)); }
  // Wait until no mark is left in a round. false: the driver has to tell
  static bool there(const Block* round, double limit) {
    const char* at = reinterpret_cast<const char*>(round);
    for (size_t i = 0; i < kCores * sizeof(Block); i += 64)
      while (marked(at + i)) {
        _mm_clflushopt(at + i), _mm_mfence(), _mm_pause();
        if (now() > limit) return false;
      }
    return true;
  }
  static bool complete(const Block* round) {
    const char* line = reinterpret_cast<const char*>(round) + kCores * sizeof(Block) - 64;
    _mm_clflushopt(line), _mm_mfence();
    return !marked(line);
  }
  // Sleep until `early` ms before the usual end of the run. Returns the time to give up
  double rest(double usual, double early) {
    const double left = usual - (now() - started_), limit = now() + std::max(left, 0.) + 100, sleep = left - early - late_;
    if (sleep > 0) {
      const double until = now() + sleep;
      LARGE_INTEGER due;
      due.QuadPart = -static_cast<LONGLONG>(sleep * 1e4);
      if (SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_, 200);
      late_ = std::clamp(late_ + 0.1 * (now() - until), 0., 1.);
    }
    return limit;
  }

  // -------------------------------------------------------------- results
  void residual(const Program& p, int s, float* h) {               // behind the last layer
    const Block* from = blocks(p, s, p.body() - kGroups);
    flush(from, kGroups * kCores * sizeof(Block)), _mm_mfence();
    rows(from, kDim, h);
  }
  // Keep the keys and values of a token for the attention k. from: the products. h: null or the residual in front of the layer, to check them
  void remember(int k, const Block* from, int at, double* error = nullptr, const Block* h = nullptr) {
    alignas(64) float y[2][kKv * kHead], x[kDim];
    flush(from, 4 * kCores * sizeof(Block));
    if (h) flush(h, kGroups * kCores * sizeof(Block));
    _mm_mfence();
    for (int i = 0; i < 2; i++) rows(from + i * 2 * kCores, kKv * kHead, y[i]);
    if (h) rows(h, kDim, x), rms_norm(x, m.in_norm[k].data(), kDim, x), *error = m.sums[k].error(RowSums::kAll, x, [&](size_t i) { return _mm256_load_ps(y[0] + i * 8); });
    const Angles angles(at + shift);
    for (int kv = 0; kv < kKv; kv++) {
      float* const key = m.key(k, kv, at);
      rms_norm(y[0] + kv * kHead, m.k_norm[k].data(), kHead, key), angles.turn(key);
      std::memcpy(m.value(k, kv, at), y[1] + kv * kHead, kHead * 4);
      for (int t = at + 1; t % 8; t++) m.clear(k, kv, t);
      m.pack(k, kv, at / 8);
    }
  }
  // Clear the keys and values from `position` on, up to a multiple of 8. They would change those before them: 8 positions share exponents.
  void forget(int attentions) {
    if (position % 8 == 0) return;
#pragma omp parallel for schedule(static)
    for (int k = 0; k < attentions; k++)
      for (int kv = 0; kv < kKv; kv++) {
        for (int t = position; t % 8; t++) m.clear(k, kv, t);
        m.pack(k, kv, position / 8);
      }
    _mm_sfence();
  }
  // The results of the output layer, while they come: the largest of every 16 numbers, sums for the checks
  void collect(Program& p, int first, int count) {
    if (running_ && gather(p, first, count)) return;
    finish();
    require(gather(p, first, count), "the NPU returned no logits");
  }
  bool gather(Program& p, int first, int count) {
    const double limit = std::max(now(), started_ + p.usual) + 100;
    const bool late = complete(blocks(p, count - 1, part_end(p, kParts - 1)));
    double took = now() - started_;
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const int all = kParts * (count - first);
#pragma omp parallel num_threads(2)
    for (int job; (job = next++) < all && ok;) {
      const int s = first + job % (count - first), part = job / (count - first);
      const Block *from = blocks(p, s, p.body()), *end = blocks(p, s, part_end(p, part));
      if (!complete(end)) {
        if (!there(end, limit)) { ok = false; break; }
        if (part + 1 == kParts && s + 1 == count) took = now() - started_;
      }
      const int i0 = part * kPart * kCores, i1 = std::min(i0 + kPart * kCores, kVocab / 32);
      flush(from + i0, (i1 - i0) * sizeof(Block)), _mm_mfence();
      __m512 sum = _mm512_setzero_ps();
      for (int i = i0; i < i1; i++)
        for (int j = 0; j < 2; j++) {
          const size_t eight = size_t(i) * 4 + j * 2;
          const __m512 v = _mm512_loadu_ps(from[i].wide + j * 16);
          const __mmask16 minus = static_cast<__mmask16>(RowSums::signs(eight) | RowSums::signs(eight + 1) << 8);
          most_[s][i * 2 + j] = _mm512_reduce_max_ps(v);
          sum = _mm512_mask_sub_ps(_mm512_mask_add_ps(sum, static_cast<__mmask16>(~minus), sum, v), minus, sum, v);
        }
      signed_[s][part] = _mm512_reduce_add_ps(sum);
    }
    p.usual = p.usual == 0 ? took : late ? std::min(took, p.usual) - 0.3 : std::min(took, p.usual + 0.1);
    return ok;
  }
  float signed_sum(int s) const { float sum = 0; for (float v : signed_[s]) sum += v; return sum; }
  // The tokens with the `want` largest logits behind token s, the largest first, down to `range` below the best one. The output layer on the NPU has 2-bit
  // weights: the logits come from the weights of the file, for all tokens that could be among them. x: the input of the output layer. error: that of the
  // 2-bit weights lately (root mean square). Every token that is not computed again is `margin` errors behind those that count.
  // change(logit, token): the penalties. They never raise a logit.
  template <class F> std::vector<Choice> best_of(const Program& p, int s, const float* x, size_t want, float range, float margin, float& error, F change) {
    const Block* from = blocks(p, s, p.body());
    const float *most = most_[s], best = *std::max_element(most, most + kVectors);
    require(std::isfinite(best), "the NPU returned invalid logits");
    std::vector<std::pair<Choice, float>> rough;                   // with the logit of the NPU
    const auto select = [&](float low, float high) {               // all tokens from `low` on
      rough.clear();
      for (int i = 0; i < kVectors; i += kLanes)
        for (unsigned k = _mm512_cmp_ps_mask(_mm512_loadu_ps(most + i), _mm512_set1_ps(low), _CMP_GE_OQ); k; k &= k - 1) {
          const int g = i + static_cast<int>(_tzcnt_u32(k));
          const float* v = from[g / 2].wide + g % 2 * 16;
          for (unsigned lanes = _mm512_cmp_ps_mask(_mm512_loadu_ps(v), _mm512_set1_ps(low), _CMP_GE_OQ); lanes; lanes &= lanes - 1) {
            const int j = static_cast<int>(_tzcnt_u32(lanes)), token = g * kLanes + j;
            if (const float w = change(v[j], token); w >= low && w < high) rough.push_back({{w, token}, v[j]});
          }
        }
    };
    const auto higher = std::greater<Choice>();
    float low = want > 1 ? best - 4 : best;
    for (select(low, INFINITY); rough.size() < want; select(low, INFINITY)) low -= 3;
    std::nth_element(rough.begin(), rough.begin() + want - 1, rough.end(), [](const auto& a, const auto& b) { return a.first.first > b.first.first; });
    low = rough[want - 1].first.first;
    if (want > 1) low = std::max(low, std::max_element(rough.begin(), rough.end())->first.first - range);
    std::vector<Choice> list;
    double sum = 0;
    float high = INFINITY;
    low -= margin * error;
    for (int pass = 0; pass < 2 && low < high; pass++) {
      select(low, high);
      const size_t old = list.size();
      list.resize(old + rough.size());
#pragma omp parallel for schedule(static) if (rough.size() > 400)
      for (int i = 0; i < static_cast<int>(rough.size()); i++) {
        if (i + 4 < static_cast<int>(rough.size()))
          for (size_t b = 0; b < kRow6; b += 64) _mm_prefetch(reinterpret_cast<const char*>(m.table + size_t(rough[i + 4].first.second) * kRow6 + b), _MM_HINT_T0);
        list[old + i] = {dot6(m.table + size_t(rough[i].first.second) * kRow6, x), rough[i].first.second};
      }
      for (size_t i = 0; i < rough.size(); i++) {
        Choice& c = list[old + i];
        sum += double(c.first - rough[i].second) * (c.first - rough[i].second), c.first = change(c.first, c.second);
      }
      const size_t keep = std::min(want, list.size());
      std::partial_sort(list.begin(), list.begin() + keep, list.end(), higher);
      high = low, low = std::max(list[keep - 1].first, want > 1 ? list[0].first - range : -INFINITY) - margin * error;
    }
    if (list.size() >= 8) error += 0.1f * (static_cast<float>(std::sqrt(sum / list.size())) - error);
    list.resize(std::min(want, list.size()));
    return list;
  }
  // A token behind token s. also: another token that counts as seen, or -1
  int draw(const Program& p, int s, const Sampling& how, int also) {
    const auto change = [&](float v, int token) {
      if (!mark_[token] && token != also) return v;
      if (mark_[token] == 2) return -INFINITY;
      v -= how.presence;
      return v > 0 ? v / how.penalty : v * how.penalty;
    };
    if (how.temperature == 0) return best_of(p, s, after_[s], 1, 0, 5, errors_[0], change)[0].second;
    auto list = best_of(p, s, after_[s], how.top_k, 12 * how.temperature, 4, errors_[0], change);  // e^-12: such tokens never come
    double sum = 0, part = 0;
    const auto weight = [&](const Choice& c) { return std::exp((double(c.first) - list[0].first) / how.temperature); };
    for (const auto& c : list) sum += weight(c);
    if (how.top_p < 1) {                                           // only the most likely tokens that reach top_p together
      size_t kept = 0;
      while (kept < list.size() && part < how.top_p * sum) part += weight(list[kept++]);
      list.resize(kept), sum = part;
    }
    double left = how.numbers[s] * sum;
    for (const auto& c : list)
      if ((left -= weight(c)) < 0) return c.second;
    return list.back().second;
  }
  // All logits behind token s. Those of the 512 best tokens and of all that could be among the first 50 come from the weights of the file.
  void refine(const Program& p, int s, float* logits) {
    const Block* from = blocks(p, s, p.body());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kVocab / 32; i++) std::memcpy(logits + size_t(i) * 32, from[i].wide, 128);
    constexpr int kTop = 50, kBest = 512;
    std::vector<float> order(most_[s], most_[s] + kVectors), exact;
    std::nth_element(order.begin(), order.begin() + kBest - 1, order.end(), std::greater<float>());
    float low = order[kBest - 1], high = INFINITY;
    require(std::isfinite(low), "the NPU returned invalid logits");
    std::vector<int> chosen;
    for (int pass = 0; pass < 2 && low < high; pass++) {
      chosen.clear();
      for (int g = 0; g < kVectors; g++) {
        if (most_[s][g] < low) continue;
        const __m512 v = _mm512_loadu_ps(from[g / 2].wide + g % 2 * 16);
        for (unsigned k = _mm512_cmp_ps_mask(v, _mm512_set1_ps(low), _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, _mm512_set1_ps(high), _CMP_LT_OQ); k; k &= k - 1) chosen.push_back(g * kLanes + static_cast<int>(_tzcnt_u32(k)));
      }
      exact.resize(chosen.size());
#pragma omp parallel for schedule(static)
      for (int i = 0; i < static_cast<int>(chosen.size()); i++) exact[i] = dot6(m.table + size_t(chosen[i]) * kRow6, after_[s]);
      double error = 0;
      for (size_t i = 0; i < chosen.size(); i++) error += double(exact[i] - logits[chosen[i]]) * (exact[i] - logits[chosen[i]]), logits[chosen[i]] = exact[i];
      if (pass > 0) break;
      std::nth_element(exact.begin(), exact.begin() + kTop - 1, exact.end(), std::greater<float>());
      high = low, low = exact[kTop - 1] - 4 * static_cast<float>(std::sqrt(error / chosen.size()));
    }
  }

  Memory& m;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  xrt::bo streams_[2], results_;                                   // [role]: 8 streams of weights and states. results: [token][round][core]
  Program programs_[kPrograms], *running_ = nullptr;
  const std::vector<Entry> scripts_[kPrograms][2] = {{SCRIPT}, {SCRIPT_HEAD}, {SCRIPT_GUESS}};
  size_t state_chunk_[kLayers] = {};
  std::vector<float> first_norm_;
  Projection projection_;
  RowSums sums_;                                                   // of the output layer with 2-bit weights
  Init init_;
  alignas(64) float h_[kDim], both_[2 * kDim];
  alignas(64) float after_[kSets][kDim];                           // the input of the output layer for the tokens of the last run
  float most_[kSets][kVectors], signed_[kSets][kParts];            // see collect()
  float errors_[2] = {1, 1};                                       // of the 2-bit weights: behind the model, behind the layer that guesses
  std::vector<uint8_t> mark_ = std::vector<uint8_t>(kVocab);       // of tokens. 1: seen, 2: banned
  int last_ = 1;                                                   // tokens of the last run that count
  int guessed_ = 0, pending_ = 0, second_ = 0;                     // tokens whose keys the layer that guesses has; those of the last run that it does not have yet, the last of them
  double started_ = 0, late_ = 0.5;                                // ms: start of the run, how late the timer is
  HANDLE timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
};

#include "qwen35_prefill.h"

// ---------------------------------------------------------------- the context
// The states of the DeltaNets cannot go back. Those behind the last prompt stay in the memory of prefill: from there, the text can go on in another way.
class Model {
 public:
  Model(const std::string& path, const std::string& kernels, int context, int threads, const std::string& guess)
      : context_(context), threads_(with(context, threads)), memory_(path, guess), decoder_(kTwoWay ? nullptr : std::make_unique<Decoder>(memory_, kernels)), prefill_(memory_, kernels) {}
  int saved() const { return static_cast<int>(text_.size()); }     // the tokens in front of this position came from prompt()
  int position() const { return decoder().position; }
  void reset() {
    text_.clear(), old_ = true;
    if (decoder_) decoder_->shift = 0, decoder_->go_on(0);
  }
  void restore() { decoder().go_on(saved()), old_ = true; }
  // Append tokens to the context, which has to be at saved(). behind: the token that comes next, or -1
  void prompt(const int* tokens, int count, int behind) {
    check(tokens, count);
    require(count >= 1 && position() == saved(), "a prompt has to start behind another one: restore() first");
    require(behind >= -1 && behind < kVocab, "token out of range");
    const int start = saved();
    use([&] {
      text_.insert(text_.end(), tokens, tokens + count);
      std::vector<Prefill::Token> all;
      for (int at = 0; at < saved(); at++) all.push_back({text_[at], nullptr, {at, at, at}});
      const Prefill::Job job{0, all.data(), start, saved(), nullptr, 0, nullptr, 0, nullptr, memory_.guess ? behind < 0 ? tokens[count - 1] : behind : -1};
      prefill_.run(&job, 1);
      return 0;
    });
    decoder().go_on(saved()), old_ = true;
  }
  void step(const int* tokens, int count, float* logits) {         // any number of tokens. logits: of the last one
    check(tokens, count);
    use([&] {
      states();
      for (int i = 0, n; i < count; i += n) n = (count - i) % 2 ? 1 : 2, decoder().step(tokens + i, n, i + n == count ? logits : nullptr);
      return 0;
    });
  }
  int follow(const int* tokens, int count, int* out, const Sampling& how) {
    for (const auto& [list, n] : {std::pair{how.seen, how.seen_count}, {how.banned, how.banned_count}}) valid(list, n);
    check(tokens, count);
    return use([&] { return states(), decoder().follow(tokens, count, out, how); });
  }
  int guess(int token) { return valid(&token, 1), use([&] { return decoder().guess(token); }); }

  // Questions behind common texts, and replies. They end the conversation when they use slot 0: reset() starts another one.
  void ask(const Prefill::Job* jobs, int count) {
    for (int i = 0; i < count; i++) if (jobs[i].slot == 0) reset();
    use([&] { return prefill_.run(jobs, count), 0; });
  }
  void copy(int from, int to) {
    if (to == 0) reset();
    use([&] { return prefill_.copy(from, to), 0; });
  }
  // The decoder goes on behind the `count` tokens of slot 0. place: of the next token in the text
  void go_on(int count, int place) { use([&] { return prefill_.hand_over(decoder()), decoder_->shift = place - count, decoder_->go_on(count), old_ = false, 0; }); }
  void next(const int* tokens, int count, float* rows) { check(tokens, count), use([&] { return decoder().read(tokens, count, rows), 0; }); }
  void drop() { use([&] { return decoder().back(), 0; }); }
  // The logits of some tokens, or with ids = null of the first `count`. x: an input of the output layer
  void logits(const float* x, const int* ids, int count, float* out) const {
#pragma omp parallel for schedule(static) if (count > 1000)
    for (int i = 0; i < count; i++) out[i] = dot6(memory_.table + size_t(ids ? ids[i] : i) * kRow6, x);
  }

 private:
  Decoder& decoder() const { return require(decoder_ != nullptr, "this model gives no replies"), *decoder_; }
  template <class F> int use(F f) {                                // the NPU
    require(!failed_, "an NPU run failed before: open the engine again");
    failed_ = true;
    const int result = f();
    failed_ = false;
    return result;
  }
  static int with(int context, int threads) {
    require(context >= 1 && context <= kPositions, "the context can have up to " + std::to_string(kPositions) + " tokens");
    omp_set_num_threads(threads);
    // Without this, Windows moves the threads of a process in the background to the slower cores.
    PROCESS_POWER_THROTTLING_STATE power{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &power, sizeof power);
    return threads;
  }
  static void valid(const int* tokens, int count) { for (int i = 0; i < count; i++) require(tokens[i] >= 0 && tokens[i] < kVocab, "token out of range"); }
  void check(const int* tokens, int count) const { valid(tokens, count), require(position() + count <= context_, "context is full"); }
  void states() {                                                  // for the decoder, if those it has are old
    if (!old_) return;
    if (saved()) prefill_.hand_over(decoder());
    else decoder().clear_states();
    old_ = false;
  }
  int context_, threads_;
  Memory memory_;
  std::unique_ptr<Decoder> decoder_;                               // or null: see kTwoWay
  Prefill prefill_;
  std::vector<int> text_;                                          // the tokens from prompt()
  bool old_ = true, failed_ = false;
};

thread_local std::string error;
template <class F> auto guard(F f, decltype(f()) failed) -> decltype(f()) {
  try { return f(); } catch (const std::exception& e) { error = e.what(); return failed; }
}
}  // namespace

// The names are those of engine.cpp
#define API extern "C" __declspec(dllexport)
API const char* lfm3_error() { return error.c_str(); }
API const char* lfm3_architecture() { return kArchitecture; }
API int lfm3_vocabulary() { return kVocab; }
API void* lfm3_open_draft(const char* path, const char* kernels, int context, int threads, const char* guess) {
  return guard([&]() -> void* { return new Model(path, kernels, context, threads, guess); }, nullptr);
}
API void lfm3_close(void* m) { delete static_cast<Model*>(m); }
API void lfm3_reset(void* m) { static_cast<Model*>(m)->reset(); }
API int lfm3_saved(void* m) { return static_cast<Model*>(m)->saved(); }
API void lfm3_restore(void* m) { static_cast<Model*>(m)->restore(); }
API int lfm3_prompt(void* m, const int* tokens, int count) {
  return guard([&] { static_cast<Model*>(m)->prompt(tokens, count, -1); return 0; }, -1);
}
API int lfm3_prompt_before(void* m, const int* tokens, int count, int behind) {
  return guard([&] { static_cast<Model*>(m)->prompt(tokens, count, behind); return 0; }, -1);
}
API int lfm3_step(void* m, const int* tokens, int count, float* logits) {
  return guard([&] { static_cast<Model*>(m)->step(tokens, count, logits); return 0; }, -1);
}
API int lfm3_follow(void* m, const int* tokens, int count, int* out, const int* seen, int seen_count, const int* banned, int banned_count, int top_k,
                    float temperature, float penalty, float top_p, float presence, const double* numbers) {
  return guard([&] { return static_cast<Model*>(m)->follow(tokens, count, out, {seen, banned, seen_count, banned_count, top_k, temperature, penalty, top_p, presence, numbers}); }, -1);
}
// The guess + 1. 0: there is none
API int lfm3_guess(void* m, int token) { return guard([&] { return static_cast<Model*>(m)->guess(token) + 1; }, -1); }

// See Prefill::run. ids: of the common text, then of the questions. at: [token][3]. picture: the row of `rows` for a token, or -1
struct Ask { int slot; const int *ids, *at, *picture; const float* rows; int start, common; const int* lengths; int questions; const int* places; int count; float* out; };
API int hiju_ask(void* m, const Ask* asks, int count) {
  return guard([&] {
    std::vector<std::vector<Prefill::Token>> tokens(count);
    std::vector<Prefill::Job> jobs;
    for (int i = 0; i < count; i++) {
      const Ask& a = asks[i];
      const int all = std::accumulate(a.lengths, a.lengths + a.questions, a.common);
      for (int t = 0; t < all; t++) {
        require(a.ids[t] >= 0 && a.ids[t] < kVocab, "token out of range");
        tokens[i].push_back({a.ids[t], a.picture[t] < 0 ? nullptr : a.rows + size_t(a.picture[t]) * kDim, {a.at[t * 3], a.at[t * 3 + 1], a.at[t * 3 + 2]}});
      }
      jobs.push_back({a.slot, tokens[i].data(), a.start, a.common, a.lengths, a.questions, a.places, a.count, a.out, -1});
    }
    return static_cast<Model*>(m)->ask(jobs.data(), count), 0;
  }, -1);
}
API int hiju_copy(void* m, int from, int to) { return guard([&] { return static_cast<Model*>(m)->copy(from, to), 0; }, -1); }
API int hiju_go_on(void* m, int count, int place) { return guard([&] { return static_cast<Model*>(m)->go_on(count, place), 0; }, -1); }
// Read one token or two behind them. rows: [token][kDim], for hiju_logits()
API int hiju_next(void* m, const int* tokens, int count, float* rows) { return guard([&] { return static_cast<Model*>(m)->next(tokens, count, rows), 0; }, -1); }
// The second token of the last call does not count.
API int hiju_drop(void* m) { return guard([&] { return static_cast<Model*>(m)->drop(), 0; }, -1); }
API void hiju_logits(void* m, const float* x, const int* ids, int count, float* out) { static_cast<Model*>(m)->logits(x, ids, count, out); }
