// Prefill of Qwen3.5-4B for units of 256 tokens (npu/qwen35/prefill.cc, npu/qwen35/prefill_graph.py): a common text and questions behind it.
// The common text comes first. A conversation is a common text without questions. Each question has blocks of 8 tokens of its own in one unit; it sees the
// common text and itself. The NPU computes the matrix products, the states of the DeltaNets and the attention; the host computes norms, residuals,
// convolutions, rotary embeddings and the factors of the DeltaNets. A layer has four steps on the NPU with the work of the host between them. The units go
// through the steps one behind the other: the host prepares the next step of one while the NPU works on others. A tile holds 8 tokens x 8 numbers; a
// residual is [32 of 8 tokens][kEights of 8 numbers] tiles.
// With attention in two directions (kTwoWay), every token sees the whole text. Then all units of a text take a step before the next one starts, and the
// attention of a layer waits for the keys and values of all of them.
#pragma once

namespace prefill {
#include "../npu/qwen35/prefill_layout.h"
constexpr int kEights = kDim / 8, kUnits = kTwoWay ? kPositions / kUnit : 4, kSides = 2, kStateHeads = 32;
enum { kInDelta, kInFull, kStates, kAttend, kOutDelta, kOutFull, kForward2, kForward, kGuessIn, kGuessKeys, kKinds };  // steps. The last two: for the layer that guesses
constexpr const char* kNames[kKinds] = {"in_delta", "in_attention", "delta0", "attention", "out_delta", "out_attention", "feed_forward_sum", "feed_forward", "guess_in", "guess_keys"};
constexpr size_t kRowsOf512 = size_t(kColumns) * 8 * kResultBytes;  // the results of a pass for a chunk
constexpr size_t kGates = size_t(2) * 16 * 18 * kPieceBytes;        // x of the second product of a feed-forward block, in front of its results
constexpr size_t kStateBytes = size_t(kColumns) * 64 * kPieceBytes, kMostPieces = 1 + 8 * 20;
constexpr int kLongest = (kBefore + 1) * 8;                       // tokens of a question
constexpr uint32_t kKeyMark = 101 * 8 * 576;                        // of prefill_graph.py

__m512 wide(const uint8_t* p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16)); }
__m512 twice(const float* p) { return _mm512_broadcast_f32x8(_mm256_loadu_ps(p)); }
__m512 two_of(float a, float b) { return _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(a), _mm512_set1_ps(b)); }
float low_sum(__m512 v) { return _mm512_mask_reduce_add_ps(0x00ff, v); }
float high_sum(__m512 v) { return _mm512_mask_reduce_add_ps(0xff00, v); }
__m512 inverse_rms(__m512 squares, int n) { return two_of(1.f / std::sqrt(low_sum(squares) / n + kEps), 1.f / std::sqrt(high_sum(squares) / n + kEps)); }  // of two tokens
__m512 sigmoid(__m512 v) { const __m512 one = _mm512_set1_ps(1); return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), v)))); }
void put_tile(uint8_t* to, const float* v) { for (int q = 0; q < 4; q++) put(to + q * 18, _mm512_loadu_ps(v + q * 16)); }
void put_two(uint8_t* to, const float* v) { for (int q = 0; q < 4; q++) put(to + kTile + q * 18, put(to + q * 18, _mm512_loadu_ps(v + q * 16))); }  // what is left of them, too
void transpose(const float* a, float* b) {                  // 8 x 8
  __m256 r[8], s[8];
  for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(a + i * 8);
  for (int i = 0; i < 8; i += 2) s[i] = _mm256_unpacklo_ps(r[i], r[i + 1]), s[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
  for (int i = 0; i < 8; i += 4)
    for (int k = 0; k < 2; k++) {
      r[i + k * 2] = _mm256_shuffle_ps(s[i + k], s[i + k + 2], 0x44), r[i + k * 2 + 1] = _mm256_shuffle_ps(s[i + k], s[i + k + 2], 0xee);
    }
  for (int i = 0; i < 4; i++) _mm256_storeu_ps(b + i * 8, _mm256_permute2f128_ps(r[i], r[i + 4], 0x20)), _mm256_storeu_ps(b + (i + 4) * 8, _mm256_permute2f128_ps(r[i], r[i + 4], 0x31));
}
// Rows of a product for 16 tokens (one of 8) and 8 rows: two tiles of bfloat16, 128 bytes each
const uint8_t* rows_at(const uint8_t* rows, int passes, int sixteen, int r8) {
  const int chunk = sixteen >> 3, core = sixteen >> 2 & 1, s = sixteen & 3, pass = r8 >> 6, column = r8 >> 3 & 7, g = r8 >> 2 & 1;
  return rows + ((size_t(chunk * kColumns + column) * passes + pass) * 8 + (g * 2 + (s >> 1)) * 2 + core) * kResultBytes + (s & 1) * 1024 + (r8 & 3) * 256;
}
// Whole lines past the caches. A line that is flushed and then written again costs 300 ns.
void stream(uint8_t* to, const uint8_t* from, size_t bytes) { for (size_t i = 0; i < bytes; i += 64) _mm512_stream_si512(reinterpret_cast<__m512i*>(to + i), _mm512_load_si512(from + i)); }
// The same place in the x of a product: a tile of bfp16, the one of the next 8 tokens is 4 tiles behind it
uint8_t* x_at(uint8_t* x, int width, int sixteen, int c8) {
  const int chunk = sixteen >> 3, core = sixteen >> 2 & 1, s = sixteen & 3, part = c8 >> 2 & 15, block = c8 >> 6;
  return x + (size_t(chunk * 16 + part) * width + block) * kPieceBytes + (core * 2 + (s >> 1)) * (16 * kTile) + ((s & 1) * 8 + (c8 & 3)) * kTile;
}

class Prefill {
 public:
  Prefill(Memory& memory, const std::string& folder) : m(memory) {
    const xrt::xclbin bin(read_file(folder + "/prefill.xclbin"));
    context_ = xrt::hw_context(m.device, m.device.register_xclbin(bin));
    kernel_ = xrt::kernel(context_, bin.get_kernels().at(0).get_name());
    for (int k = 0; k < (kTwoWay ? kGuessIn : kKinds); k++) {
      const auto bytes = read_file(folder + "/prefill_" + kNames[k] + ".bin");
      words_[k].resize(bytes.size() / 4), std::memcpy(words_[k].data(), bytes.data(), bytes.size());
      code_[k] = instructions(k);
    }
    for (int h = 0; h < (kTwoWay ? 1 : 3); h++) {
      const auto bytes = read_file(folder + "/prefill_delta" + std::to_string(h) + ".bin");
      state_words_[h] = uint32_t(bytes.size() / 4), state_code_[h] = xrt::bo(m.device, bytes.size(), xrt::bo::flags::cacheable, kernel_.group_id(1));
      std::memcpy(state_code_[h].map<char*>(), bytes.data(), bytes.size()), state_code_[h].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (size_t i = 0; i < words_[kAttend].size(); i++) if (words_[kAttend][i] == kKeyMark) lengths_.push_back(i);
    require(lengths_.size() == kColumns, "the instructions do not match npu/qwen35/prefill_graph.py");
    for (int i = 0; i < 4; i++) make(units_[i]);
    for (int l = 0; l < kLayers; l++) load(l);
    if (m.guess) {
      load_guess(), both_.resize(kDim);
      for (int i = 0; i < kDim; i++) both_[i] = m.norm[i] * m.state_norm[i];
    }
  }
  ~Prefill() {
    for (Unit& u : units_) if (u.run) u.run->wait(std::chrono::milliseconds(2000));
  }
  // A slot holds a common text: its states, keys and values. Slot 0 is that of the decoder.
  // tokens: those of the common text, then the questions, each with its length. start: the common tokens that the slot already has: none or all that it holds.
  // places: tokens of the common text whose residuals are of interest. out: [question, then place][kDim], the residual of the last token, normalized for the output layer
  // behind: the token behind the common text, for the layer that guesses, or -1: no guesses will follow
  // Jobs for different slots are read together. That for slot 0 is the last one: its keys and values stay in the memory of the host, where the decoder needs them.
  struct Token { int id; const float* row; int at[3]; };           // row: of a picture, or null. at: positions in time, height, width
  struct Job { int slot; const Token* tokens; int start, common; const int* lengths; int questions; const int* places; int count; float* out; int behind; };
  void run(const Job* jobs, int count) {
    try {
      std::vector<Plot> plots;
      require(!kTwoWay || (count == 1 && jobs[0].questions == 0 && jobs[0].start == 0), "with attention in two directions, one whole text at a time");
      for (int i = 0; i < count; i++) {
        for (int j = 0; j < i; j++) require(jobs[j].slot != jobs[i].slot && jobs[j].slot != 0, "jobs need slots of their own, slot 0 at the end");
        plan(jobs[i], plots);
      }
      read(plots);
      for (int i = 0; i < count; i++) lengths_of_[jobs[i].slot] = jobs[i].common;
    } catch (...) {                                                // the next call needs runs that have ended
      for (Unit& u : units_) if (u.run) u.run->wait(std::chrono::milliseconds(2000)), u.run = nullptr;
      throw;
    }
  }
  // The common text of a slot also becomes that of another one.
  void copy(int from, int to) {
    const int blocks = (lengths_of_[from] + 31) / 32;
    require(from != to && lengths_of_[from] > 0, "nothing to copy");
    use(to), lengths_of_[to] = 0;
    const uint8_t* const keys = m.slots[from].map<const uint8_t*>();
    uint8_t* const more = m.slots[to].map<uint8_t*>();
#pragma omp parallel
    {
#pragma omp for schedule(dynamic) nowait
      for (int i = 0; i < kLayers * kColumns; i++) {
        if (!delta(i / kColumns)) continue;
        const State& a = layers_[i / kColumns].slots[from];
        State& b = layers_[i / kColumns].slots[to];
        const size_t part = kStateBytes / kColumns, at = i % kColumns * part;
        flush(a.state.map<const uint8_t*>() + at, part), _mm_mfence();
        stream(b.state.map<uint8_t*>() + at, a.state.map<const uint8_t*>() + at, part);
        if (i % kColumns == 0) b.past = a.past, std::copy_n(a.scale, kStateHeads, b.scale);
      }
#pragma omp for schedule(dynamic)
      for (int i = 0; i < kPeriods * kKv; i++) {
        const size_t at = Memory::place(i / kKv, i % kKv), bytes = size_t(blocks) * kKeyBlock;
        stream(more + at, keys + at, bytes);
      }
      _mm_sfence();
    }
    lengths_of_[to] = lengths_of_[from];
  }
  // The states behind the last token of slot 0, for the decoder
  void hand_over(Decoder& to) const {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < kHalf; n++)
      for (int l = 0; l < kLayers; l++) {
        if (!delta(l)) continue;
        const State& y = layers_[l].slots[0];
        const uint8_t* state = y.state.map<const uint8_t*>();
        for (int u = 0; u < 2; u++) {
          const int head = n + u * 8;                              // of the keys
          uint8_t* const chunks = to.states(l, n, u);
          auto& first = *reinterpret_cast<UnitHead*>(chunks);
          std::memset(first.tail, 0, sizeof first.tail);
          for (auto& t : first.tail) reinterpret_cast<Tail*>(t)->a[0] = reinterpret_cast<Tail*>(t)->a[1] = 1;
          for (int part = 0; part < 4; part++)
            for (int g = 0; g < 16; g++) {
              const float* past = &y.past[size_t((part < 3 ? part * 256 + head * 16 : 512 + (head + 16) * 16) + g) * 24];
              std::memcpy(first.old[0] + part * 128 + g * 8, past, 32), std::memcpy(first.old[1] + part * 128 + g * 8, past + 8, 32), std::memcpy(first.raw[0] + part * 128 + g * 8, past + 16, 32);
            }
          flush(chunks, offsetof(UnitHead, conv));
          float* rows = reinterpret_cast<float*>(chunks + 2 * kChunkBytes);  // [8 rows]{[64 columns][value head][8 rows][64 columns]}
          for (int part = 0; part < 2; part++)
            for (int i = 0; i < 16; i++) {                         // [8 columns][64 rows]
              const uint8_t* piece = state + (size_t(head / 2) * 64 + part * 32 + head % 2 * 16 + i) * kPieceBytes;
              flush(piece, kPieceBytes), _mm_mfence();
              for (int h = 0; h < 2; h++) {
                const float g = float(y.scale[head + h * 16]);
                const float* from = reinterpret_cast<const float*>(piece + h * kResultBytes);
                for (int r8 = 0; r8 < 8; r8++)
                  for (int c = 0; c < 8; c++)
                    for (int r = 0; r < 8; r++) rows[size_t(i % 2 * 8 + r8) * 2304 + part * 1024 + h * 512 + r * 64 + i / 2 * 8 + c] = from[r8 * 64 + c * 8 + r] * g;
              }
            }
          for (int r = 0; r < 16; r++) flush(rows + size_t(r) * 2304, 8192);
        }
      }
    _mm_sfence();
  }

 private:
  struct Plot;
  // Spread the tokens over units
  void plan(const Job& job, std::vector<Plot>& all) {
    const auto& [slot, tokens, start, common, lengths, questions, places, count, out, behind] = job;
    use(slot);
    require(common > 0 && start <= common && (start == 0 || start == lengths_of_[slot]), "the common text is another one");
    if (start == 0) clear(slot);
    lengths_of_[slot] = 0;                                         // until the end: a failure leaves no common text
    const int before = (common + 7) / 8 * 8, base = start == common ? before : start / 8 * 8;  // the questions start behind a whole block
    std::vector<Plot> plots;
    const auto open = [&](int position) {
      Plot& p = plots.emplace_back();
      p.slot = slot, p.common = common, p.position = position, p.shared = (before - position) / 8, p.out = out, p.end = tokens + common, p.behind = behind;
    };
    const auto put_block = [&](Plot& p, const Token* from, int count) {
      for (int t = 0; t < 8; t++) p.token[p.blocks * 8 + t] = from + std::min(t, count - 1), p.valid[p.blocks * 8 + t] = t < count;
      p.start[p.blocks] = static_cast<int8_t>(p.blocks), p.blocks++;
    };
    for (int at = base; at < common; at += 8) {
      if (plots.empty() || plots.back().blocks == kUnit / 8) open(at);
      put_block(plots.back(), tokens + at, std::min(8, common - at));
    }
    if (base < start) plots[0].skip = start - base, std::fill_n(plots[0].valid, start - base, false);
    std::vector<int> order(questions), begin(questions);
    for (int q = 0, at = common; q < questions; at += lengths[q++]) order[q] = q, begin[q] = at, require(lengths[q] > 0 && lengths[q] <= kLongest, "a question is too long");
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return (lengths[a] + 7) / 8 > (lengths[b] + 7) / 8; });
    for (int i = 0; i < count; i++) {
      require(places[i] >= start && places[i] < common, "a place outside of the new text");
      plots[(places[i] - base) / kUnit].answers.push_back({questions + i, (places[i] - base) % kUnit});
    }
    size_t first = plots.empty() ? 0 : plots.size() - 1;           // the questions go where there is room
    for (int q : order) {
      const int blocks = (lengths[q] + 7) / 8;
      size_t p = first;
      while (p < plots.size() && plots[p].blocks + blocks > kUnit / 8) p++;
      if (p == plots.size()) open(plots.empty() ? before : plots.back().position + kUnit);
      Plot& plot = plots[p];
      const int from = plot.blocks;
      for (int b = 0; b < blocks; b++) put_block(plot, tokens + begin[q] + b * 8, std::min(8, lengths[q] - b * 8)), plot.start[from + b] = static_cast<int8_t>(from);
      plot.answers.push_back({q, from * 8 + lengths[q] - 1}), plot.histories = std::max(plot.histories, blocks > 9 ? 2 : 1);
    }
    require(!plots.empty() && plots.back().position + plots.back().blocks * 8 <= kPositions, "no tokens or too many");
    for (Plot& p : plots)
      for (int b = p.blocks; b < kUnit / 8; b++) p.start[b] = static_cast<int8_t>(b), std::fill_n(p.token + b * 8, 8, tokens), std::fill_n(p.valid + b * 8, 8, false);
    std::move(plots.begin(), plots.end(), std::back_inserter(all));
  }
  void read(const std::vector<Plot>& plots) {
    size_t next = 0;
    const auto go_on = [&](Unit& u) {
      launch(u, u.step / 4, u.step % 4);
      if (u.step % 4 == 0 && u.step < kLayers * 4 && delta(u.step / 4)) rates(u, u.step / 4);
    };
    const auto load_unit = [&](Unit& u) {
      u.step = -1;
      if (next == plots.size()) return;
      u.plot = &plots[next++], u.step = 0;
      begin_unit(u);
      go_on(u);
    };
    const int used = static_cast<int>(std::min<size_t>(kUnits, plots.size()));
    for (int i = 0; i < used; i++) if (!units_[i].x) make(units_[i]);
    for (int i = 0; i < used; i++) load_unit(units_[i]);
    for (bool busy = true, started = false; busy;) {
      const bool spread_out = !started && !kTwoWay;                // at the start, a unit waits until it is one step behind the one before
      busy = false, started = true;
      for (int i = 0; i < used; i++) {
        Unit& u = units_[i];
        const int at = u.step;
        if (at < 0) continue;
        busy = true;
        if (spread_out && i > 0 && units_[i - 1].step >= 0 && units_[i - 1].step < at + 2) { started = false; continue; }
        xrt::run& run = *u.run;
        u.run = nullptr;
        finish(run, kNames[kind(at / 4, at % 4)]);
        host(u, at / 4, at % 4);
        if (at == u.plot->last()) { load_unit(u); continue; }
        u.step = at + 1;
        if (!kTwoWay || kind(u.step / 4, u.step % 4) != kAttend) go_on(u);
      }
      for (int i = 0; i < used && kTwoWay; i++) if (units_[i].step >= 0 && !units_[i].run) go_on(units_[i]);  // the keys and values of all units are there now
    }
  }
  struct State {                                                   // of a layer and a common text
    xrt::bo state, keys;
    std::vector<float> past;                                       // the last 3 products in front of the convolution: [1024 of 8 channels][3][8]
    double scale[kStateHeads];                                     // a state is this times the numbers in memory
  };
  struct Layer {
    xrt::bo in, out, forward;
    std::vector<float> norm, ffn_norm, conv, unit_norm, rate, bias, rates;  // conv: [1024 of 8 channels][4][8]. rates: [alpha, beta][32] rows of x
    State slots[kSlots];
  };
  struct Plot {                                                    // what a unit has
    int slot, common;                                              // where its text is, the tokens of the common text
    float* out;                                                    // for the answers
    const Token* end;                                              // of the common text
    int behind;                                                    // the token behind it, or -1
    int position = 0, blocks = 0, shared = 0;                      // of the first token in the memory of the keys, a multiple of 8; blocks of 8 tokens; those of the common text, from the first one of the unit on
    int skip = 0;                                                  // the slot has the first `skip` tokens of the unit already
    int histories = 0;                                             // pieces for each block
    int8_t start[kUnit / 8];                                       // of every block: the first one of its question
    const Token* token[kUnit];
    bool valid[kUnit];                                             // whether a token counts and is new
    struct Answer { int question, token; };
    std::vector<Answer> answers;
    bool ends_early() const { return behind < 0 && answers.empty(); }  // the keys and values of the last layer are all that is of interest
    int last() const { return behind >= 0 ? kLayers * 4 + 1 : ends_early() ? (kLayers - 1) * 4 : kLayers * 4 - 1; }  // step
  };
  struct Unit {
    xrt::bo x, rows, pieces, mixed, out_x, forward_x, forward, code;  // of the steps: x of the first product, its rows, inputs and results of the second step ...
    std::vector<float> h = std::vector<float>(size_t(kUnit) * kDim + 16);
    std::vector<double> a = std::vector<double>(size_t(kUnit) * kStateHeads), b = a;
    xrt::run runs[kKinds], *run = nullptr;                         // made once: a hang followed now and then when they came and went. run: the active one
    std::vector<Angles> angles = std::vector<Angles>(kUnit);
    const Plot* plot;
    int step;
    float* residual() { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(h.data()) + 63) & ~uintptr_t(63)); }
  };

  void make(Unit& u) {                                             // its buffers
    u.x = buffer(size_t(2) * 16 * 5 * kPieceBytes, 1), u.rows = buffer(2 * 24 * kRowsOf512, 3);
    u.pieces = buffer(kMostPieces * kColumns * kPieceBytes, 1), u.mixed = buffer(size_t(16) * 64 * kResultBytes, 3);
    u.out_x = buffer(size_t(2) * 16 * 10 * kPieceBytes, 1), u.forward_x = buffer(size_t(2) * 16 * 5 * kPieceBytes, 1), u.forward = buffer(kGates + 2 * 5 * kRowsOf512, 3);
    u.code = instructions(kAttend);
    for (auto* b : {&u.x, &u.rows, &u.pieces, &u.mixed, &u.out_x, &u.forward_x, &u.forward}) std::memset(b->map<char*>(), 0, b->size()), b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  xrt::bo buffer(size_t bytes, int argument) { return xrt::bo(m.device, bytes, xrt::bo::flags::host_only, kernel_.group_id(3 + argument)); }
  xrt::bo instructions(int k) {
    xrt::bo bo(m.device, words_[k].size() * 4, xrt::bo::flags::cacheable, kernel_.group_id(1));
    std::memcpy(bo.map<char*>(), words_[k].data(), words_[k].size() * 4), bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return bo;
  }
  static int kind(int l, int step) {
    if (l == kLayers) return step == 0 ? kGuessIn : kGuessKeys;
    const bool d = delta(l);
    return step == 0 ? (d ? kInDelta : kInFull) : step == 1 ? (d ? kStates : kAttend) : step == 2 ? (d ? kOutDelta : kOutFull) : l < kShifted ? kForward2 : kForward;
  }
  static void fill_plan(uint8_t* to, int op, int passes, int pieces) {
    alignas(64) float v[64];
    Plan p{};
    p.op = op, p.passes = passes, p.pieces = pieces;
    std::memset(p.table.exponent, 133, sizeof p.table.exponent);
    for (int i = 0; i < 64; i++) p.table.unit[i] = brain(i % 9 == 0 ? 1.f : 0.f), v[i] = op == kAttention || i % 9 == 0 ? 1.f : 0.f;
    put_tile(p.ones, v);
    std::memcpy(to, &p, sizeof p), flush(to, sizeof p);
  }
  void use(int slot) {
    require(slot >= 0 && slot < kSlots, "no such slot");
    if (!m.slots[slot].size()) m.slots[slot] = buffer(Memory::place(kPeriods, kKv), 2);
    for (int l = 0; l < kLayers; l++) {
      State& s = layers_[l].slots[slot];
      if (!delta(l)) { if (!s.keys) s.keys = xrt::bo(m.slots[slot], m.slots[slot].size() - Memory::place(l / 4, 0), Memory::place(l / 4, 0)); }
      else if (!s.state) s.state = buffer(kStateBytes, 2), s.past.resize(1024 * 24);
    }
  }
  void clear(int slot) {                                           // for a new text
#pragma omp parallel for schedule(dynamic)
    for (int l = 0; l < kLayers; l++) {
      if (!delta(l)) continue;
      State& y = layers_[l].slots[slot];
      std::memset(y.state.map<char*>(), 0, kStateBytes), flush(y.state.map<char*>(), kStateBytes);
      y.past.assign(1024 * 24, 0.f), std::fill_n(y.scale, kStateHeads, 1.0);
    }
    _mm_mfence();
  }

  // -------------------------------------------------------------- weights
  // A chunk of the decoder (32 rows, 512 columns) as two pieces with 256 columns
  static void turn(const uint8_t* chunk, uint8_t* first, uint8_t* second) {
    for (int half = 0; half < 2; half++) {
      alignas(64) ColumnPiece p;
      for (int b = 0; b < 8; b++) {
        const uint8_t* from = chunk + (half * 8 + b) * 576;
        for (int r = 0; r < 32; r++) std::memcpy(&p.scale[r / 16][b][r / 8 % 2][r % 8], from + r * 2, 2);
        for (int i = 0; i < 32; i++)
          for (int r = 0; r < 16; r++) p.value[r / 8][b * 4 + i / 8][r / 4 % 2][i % 8][r % 4] = from[64 + i * 16 + r] ^ 0x88;
      }
      std::memcpy(half ? second : first, &p, sizeof p);
    }
  }
  // [column][pass][sheet][512 columns][256 columns][32 rows]. chunk(first row, 512 columns, sheets): fills the chunks of all sheets
  template <class F> static void weights(uint8_t* to, int passes, int sheets, int width, int words_of_column, F chunk) {
#pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < kColumns * passes * width * 2; i++) {
      const int g = i % 2, b = i / 2 % width, pass = i / 2 / width % passes, column = i / 2 / width / passes;
      alignas(64) uint8_t parts[2][kChunkBytes];
      chunk(pass, column, g, b, parts[0], parts[1]);
      for (int s = 0; s < sheets; s++) {
        uint8_t* p = to + (size_t(column) * words_of_column + ((size_t(pass) * sheets + s) * width + b) * 4 + g) * kPieceBytes;
        turn(parts[s], p, p + 2 * kPieceBytes);
      }
    }
  }
  template <class F> void make(xrt::bo& bo, int op, int passes, int sheets, int width, F chunk) {
    const int size = 1 + passes * sheets * width * 4;
    bo = buffer(size_t(size) * kColumns * kPieceBytes, 0);
    uint8_t* to = bo.map<uint8_t*>();
    for (int c = 0; c < kColumns; c++) fill_plan(to + size_t(c) * size * kPieceBytes, op, passes, 2 * width * sheets);
    weights(to + kPieceBytes, passes, sheets, width, size, chunk);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  static size_t first_row(int pass, int column, int g) { return size_t(pass) * 512 + column * 64 + g * 32; }
  static void plain(const Rows& list, size_t first, int b, uint8_t* to) {
    pack([&](int r) { return list[first + r]; }, [&](int k) { return b * 16 + k; }, to);
  }
  static void exact(const std::vector<float>& v, int columns, size_t first, int b, uint8_t* to, uint8_t* more) {
    pack_two([&](int r) { return &v[(first + r) * columns]; }, [&](int k) { return b * 16 + k; }, to, more);
  }
  void load_guess() {
    Rows list[2];
    Memory::add_rows(list[0], *m.guess, "blk.32.nextn.eh_proj.weight", 2 * kDim, kDim);
    for (const char* name : {"blk.32.attn_k.weight", "blk.32.attn_v.weight"}) Memory::add_rows(list[1], *m.guess, name, kDim, 1024);
    for (int i = 0; i < 2; i++)
      make(i ? guess_keys_ : guess_in_, kRowsOut, i ? 4 : 5, 1, i ? 5 : 10, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(list[i], first_row(pass, c, g), b, to); });
  }
  void load(int l) {
    Layer& y = layers_[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    y.norm = m.file.floats(p + "attn_norm.weight", {kDim}), y.ffn_norm = m.file.floats(p + "post_attention_norm.weight", {kDim});
    Rows in, out, gate, up, down;
    if (delta(l)) Memory::add_rows(in, m.file, p + "attn_qkv.weight", kDim, 8192), Memory::add_rows(in, m.file, p + "attn_gate.weight", kDim, 4096);
    else in = Decoder::queries(m.file, p), Memory::add_rows(in, m.file, p + "attn_k.weight", kDim, 1024), Memory::add_rows(in, m.file, p + "attn_v.weight", kDim, 1024);
    make(y.in, kRowsOut, static_cast<int>(in.size() / 512), 1, 5, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(in, first_row(pass, c, g), b, to); });
    if (delta(l)) {
      const auto v = values(m.file.at(p + "ssm_out.weight", 13, {4096, kDim}));
      make(y.out, kRowsOut, 5, 2, 8, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t* more) { exact(v, 4096, first_row(pass, c, g), b, to, more); });
      y.rates = values(m.file.at(p + "ssm_alpha.weight", 8, {kDim, 32}));
      const auto beta = values(m.file.at(p + "ssm_beta.weight", 8, {kDim, 32})), conv = m.file.floats(p + "ssm_conv1d.weight", {4, 8192});
      y.rates.insert(y.rates.end(), beta.begin(), beta.end());
      y.conv.resize(conv.size());
      for (int c = 0; c < 8192; c++) for (int j = 0; j < 4; j++) y.conv[c / 8 * 32 + j * 8 + c % 8] = conv[c * 4 + j];
      y.unit_norm = m.file.floats(p + "ssm_norm.weight", {128}), y.bias = m.file.floats(p + "ssm_dt.bias", {32}), y.rate = m.file.floats(p + "ssm_a", {32});
    } else {
      Memory::add_rows(out, m.file, p + "attn_output.weight", 4096, kDim);
      make(y.out, kRowsOut, 5, 1, 8, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(out, first_row(pass, c, g), b, to); });
    }
    const int sheets = l < kShifted ? kDownParts : 1, half = 1 + 36 * 5 * 4, size = half + 1 + 5 * sheets * 18 * 4;
    y.forward = buffer(size_t(size) * kColumns * kPieceBytes, 0);
    uint8_t* to = y.forward.map<uint8_t*>();
    for (int c = 0; c < kColumns; c++) {
      fill_plan(to + size_t(c) * size * kPieceBytes, kGated, 36, 2 * 5);
      fill_plan(to + (size_t(c) * size + half) * kPieceBytes, kRowsOut, 5, 2 * 18 * sheets);
    }
    Memory::add_rows(gate, m.file, p + "ffn_gate.weight", kDim, kFfn), Memory::add_rows(up, m.file, p + "ffn_up.weight", kDim, kFfn);
    weights(to + kPieceBytes, 36, 1, 5, size, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(g ? up : gate, size_t(pass) * 256 + c * 32, b, to); });
    std::vector<float> v;
    if (sheets > 1) v = values(m.file.at(p + "ffn_down.weight", 3, {kFfn, kDim}));
    else Memory::add_rows(down, m.file, p + "ffn_down.weight", kFfn, kDim);
    weights(to + (half + 1) * kPieceBytes, 5, sheets, 18, size, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t* more) {
      if (sheets > 1) exact(v, kFfn, first_row(pass, c, g), b, to, more);
      else plain(down, first_row(pass, c, g), b, to);
    });
    y.forward.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }

  // -------------------------------------------------------------- the host between two steps
  // x = normal(h) of 16 tokens. sum: the squares of h, [8 tokens][2 tokens]
  static void write(const float* h, const float* norm, uint8_t* x, int sixteen, __m512 (&sum)[2][4]) {
    for (auto& a : sum) for (auto& b : a) b = inverse_rms(b, kDim);
    for (int r = 0; r < kEights; r++) {
      const __m512 w = twice(norm + r * 8);
      uint8_t* to = x_at(x, 5, sixteen, r);
      for (int z = 0; z < 2; z++)
        for (int q = 0; q < 4; q++) put(to + z * 4 * kTile + q * 18, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(h + (z * kEights + r) * 64 + q * 16), sum[z][q]), w));
      if (r % 4 == 3) flush(to - 3 * kTile, 8 * kTile);
    }
  }
  // The tokens -> x of the first layer
  void begin_unit(Unit& u) {
    const Plot& p = *u.plot;
    uint8_t* const x = u.x.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 16; i++) {
      alignas(64) float rows[16][kDim];
      for (int t = 0; t < 16; t++) {
        const Token& k = *p.token[i * 16 + t];
        u.angles[i * 16 + t] = Angles(k.at);
        if (k.row) std::memcpy(rows[t], k.row, sizeof rows[t]);
        else row6(m.table + size_t(k.id) * kRow6, rows[t]);
      }
      float* h = u.residual() + size_t(i) * 2 * kEights * 64;
      __m512 sum[2][4];
      for (auto& a : sum) for (auto& b : a) b = _mm512_setzero_ps();
      for (int z = 0; z < 2; z++)
        for (int r = 0; r < kEights; r++) {
          for (int t = 0; t < 8; t++) std::memcpy(h + (z * kEights + r) * 64 + t * 8, rows[z * 8 + t] + r * 8, 32);
          for (int q = 0; q < 4; q++) {
            const __m512 v = _mm512_load_ps(h + (z * kEights + r) * 64 + q * 16);
            sum[z][q] = _mm512_fmadd_ps(v, v, sum[z][q]);
          }
        }
      write(h, layers_[0].norm.data(), x, i, sum);
    }
  }
  // h += rows, x = normal(h)
  void add(Unit& u, const uint8_t* rows, const float* norm, uint8_t* x) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 16; i++) {
      float* h = u.residual() + size_t(i) * 2 * kEights * 64;
      __m512 sum[2][4];
      for (auto& a : sum) for (auto& b : a) b = _mm512_setzero_ps();
      for (int r = 0; r < kEights; r += 4) flush(rows_at(rows, 5, i, r), 1024);
      _mm_mfence();
      for (int r = 0; r < kEights; r++) {
        const uint8_t* from = rows_at(rows, 5, i, r);
        for (int z = 0; z < 2; z++)
          for (int q = 0; q < 4; q++) {
            float* to = h + (z * kEights + r) * 64 + q * 16;
            const __m512 v = _mm512_add_ps(wide(from + z * 128 + q * 32), _mm512_load_ps(to));
            _mm512_store_ps(to, v), sum[z][q] = _mm512_fmadd_ps(v, v, sum[z][q]);
          }
      }
      write(h, norm, x, i, sum);
    }
  }
  // Behind the last layer: normal(h + rows) of the last token of each question
  void answer(Unit& u, const uint8_t* rows) {
    for (const auto& a : u.plot->answers) {
      alignas(64) float x[kDim];
      const int t = a.token;
      for (int r = 0; r < kEights; r++) flush(rows_at(rows, 5, t >> 4, r), 256);
      _mm_mfence();
      for (int r = 0; r < kEights; r++) {
        const uint8_t* from = rows_at(rows, 5, t >> 4, r) + (t >> 3 & 1) * 128 + t % 8 * 16;
        const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from))), 16));
        _mm256_store_ps(x + r * 8, _mm256_add_ps(v, _mm256_loadu_ps(u.residual() + (size_t(t / 8) * kEights + r) * 64 + t % 8 * 8)));
      }
      rms_norm(x, m.norm.data(), kDim, u.plot->out + size_t(a.question) * kDim);
    }
  }
  // Behind the last layer: h += rows, then the x of the layer that guesses: normal(token behind this one), normal(normal(h))
  void add_last(Unit& u, const uint8_t* rows, uint8_t* x) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 16; i++) {
      alignas(64) static thread_local float e[16][kDim], tiles[2 * kEights][64];
      for (int t = 0; t < 16; t++) {
        const Token* next = u.plot->token[i * 16 + t] + 1;
        row6(m.table + size_t(next < u.plot->end ? next->id : u.plot->behind) * kRow6, e[t]);
      }
      float* h = u.residual() + size_t(i) * 2 * kEights * 64;
      __m512 a[2][4], b[2][4], c[2][4];                            // squares of h, of h * norm, of the tokens
      for (auto* s : {&a, &b, &c}) for (auto& r : *s) for (auto& v : r) v = _mm512_setzero_ps();
      for (int r = 0; r < kEights; r += 4) flush(rows_at(rows, 5, i, r), 1024);
      _mm_mfence();
      for (int r = 0; r < kEights; r++) {
        const uint8_t* from = rows_at(rows, 5, i, r);
        const __m512 w = twice(&m.norm[r * 8]);
        for (int z = 0; z < 2; z++) {
          float* const tile = tiles[z * kEights + r];
          for (int t = 0; t < 8; t++) std::memcpy(tile + t * 8, e[z * 8 + t] + r * 8, 32);
          for (int q = 0; q < 4; q++) {
            float* to = h + (z * kEights + r) * 64 + q * 16;
            const __m512 v = _mm512_add_ps(wide(from + z * 128 + q * 32), _mm512_load_ps(to)), n = _mm512_mul_ps(v, w), k = _mm512_load_ps(tile + q * 16);
            _mm512_store_ps(to, v), a[z][q] = _mm512_fmadd_ps(v, v, a[z][q]), b[z][q] = _mm512_fmadd_ps(n, n, b[z][q]), c[z][q] = _mm512_fmadd_ps(k, k, c[z][q]);
          }
        }
      }
      for (int z = 0; z < 2; z++)
        for (int q = 0; q < 4; q++) {
          const __m512 k = inverse_rms(a[z][q], kDim);
          a[z][q] = _mm512_mul_ps(k, inverse_rms(_mm512_mul_ps(b[z][q], _mm512_mul_ps(k, k)), kDim)), c[z][q] = inverse_rms(c[z][q], kDim);
        }
      for (int part = 0; part < 2; part++)
        for (int r = 0; r < kEights; r++) {
          const __m512 w = twice((part ? both_.data() : m.token_norm.data()) + r * 8);
          uint8_t* to = x_at(x, 10, i, part * kEights + r);
          for (int z = 0; z < 2; z++)
            for (int q = 0; q < 4; q++) {
              const float* v = part ? h + (z * kEights + r) * 64 + q * 16 : tiles[z * kEights + r] + q * 16;
              put(to + z * 4 * kTile + q * 18, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(v), part ? a[z][q] : c[z][q]), w));
            }
          flush(to, kTile), flush(to + 4 * kTile, kTile);
        }
    }
  }
  // The factors a and b of the DeltaNets, from the x of the first product. Those of tokens that do not count change no state.
  void rates(Unit& u, int l) {
    const Layer& y = layers_[l];
    uint8_t* const x = u.x.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 8; i++) {
      alignas(64) float tiles[kEights][64], out[8][64];
      for (int r = 0; r < kEights; r++) {
        const uint8_t* p = x_at(x, 5, i >> 1, r) + (i & 1) * 4 * kTile;
        for (int t = 0; t < 8; t++, p += 9)
          _mm256_store_ps(tiles[r] + t * 8, _mm256_scalef_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 1)))), _mm256_set1_ps(p[0] - 133.f)));
      }
      for (int w = 0; w < 64; w += 2) {
        __m512 s[2][4];
        for (auto& a : s) for (auto& b : a) b = _mm512_setzero_ps();
        const float* weight = &y.rates[size_t(w) * kDim];
        for (int r = 0; r < kEights; r++) {
          const __m512 k[2] = {twice(weight + r * 8), twice(weight + kDim + r * 8)};
          for (int q = 0; q < 4; q++) {
            const __m512 v = _mm512_load_ps(tiles[r] + q * 16);
            s[0][q] = _mm512_fmadd_ps(v, k[0], s[0][q]), s[1][q] = _mm512_fmadd_ps(v, k[1], s[1][q]);
          }
        }
        for (int j = 0; j < 2; j++) for (int q = 0; q < 4; q++) out[q * 2][w + j] = low_sum(s[j][q]), out[q * 2 + 1][w + j] = high_sum(s[j][q]);
      }
      for (int t = 0; t < 8; t++)
        for (int h = 0; h < kStateHeads; h++) {
          double &a = u.a[size_t(i * 8 + t) * kStateHeads + h], &b = u.b[size_t(i * 8 + t) * kStateHeads + h];
          if (!u.plot->valid[i * 8 + t]) { a = 1, b = 0; continue; }
          const double v = double(out[t][h]) + y.bias[h];
          a = std::exp(y.rate[h] * (v > 30 ? v : std::log1p(std::exp(v)))), b = 1 / (1 + std::exp(-double(out[t][32 + h])));
        }
    }
  }
  // to[8][8] = a * b' * scale: 8 tokens each, [16 of 8 numbers][kUnit tokens][8]
  static void products(const float* a, const float* b, float scale, float* to) {
    __m512 s[8][4];
    for (auto& r : s) for (auto& c : r) c = _mm512_setzero_ps();
    for (int i = 0; i < 16; i++, a += kUnit * 8, b += kUnit * 8)
      for (int t = 0; t < 8; t++) {
        const __m512 v = twice(a + t * 8);
        for (int q = 0; q < 4; q++) s[t][q] = _mm512_fmadd_ps(v, _mm512_load_ps(b + q * 16), s[t][q]);
      }
    for (int t = 0; t < 8; t++) for (int q = 0; q < 4; q++) to[t * 8 + q * 2] = low_sum(s[t][q]) * scale, to[t * 8 + q * 2 + 1] = high_sum(s[t][q]) * scale;
  }
  // Products -> convolution -> unit vectors, values and factors for the states
  void prepare_states(Unit& u, int l) {
    Layer& y = layers_[l];
    const Plot& p = *u.plot;
    const uint8_t* rows = u.rows.map<const uint8_t*>();
    uint8_t* const pieces = u.pieces.map<uint8_t*>();
    constexpr int kBlocks = kUnit / 8;
    const int shared = std::clamp(p.shared, 0, kBlocks), group = 4 + 4 * (2 + p.histories), common_end = std::min(p.common - p.position, kUnit);  // behind the last token of the common text
    std::vector<std::pair<int, int>> parts;                        // pairs of tokens that follow each other: the common text, the questions
    if (shared) parts.push_back({0, shared * 4});
    for (int b = shared; b < kBlocks; b++) if (p.start[b] == b) parts.push_back({b * 4, b * 4 + 4}); else parts.back().second += 4;
#pragma omp parallel for schedule(dynamic)
    for (int n = 0; n < kHeads; n++) {
      static thread_local std::vector<float> memory(size_t(64) * kUnit * 8 + 16);
      float* const all = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(memory.data()) + 63) & ~uintptr_t(63));  // [q, k, v, v][16 of 8 numbers][token][8]
      uint8_t* const mine = pieces + (size_t(n / 2) * (1 + 8 * group) + 1) * kPieceBytes;
      const int side = n % 2;
      for (int g = 0; g < 64; g += 4) for (int i = 0; i < kUnit / 16; i++) flush(rows_at(rows, 24, i, (g < 48 ? g / 16 * 256 + n * 16 : 512 + (n + 16) * 16) + g % 16), 1024);
      _mm_mfence();
      for (int g = 0; g < 64; g++) {
        const int r8 = (g < 48 ? g / 16 * 256 + n * 16 : 512 + (n + 16) * 16) + g % 16;
        alignas(64) float raw[(kUnit + 8) * 8];                    // token t is at (t + 8) * 8
        for (int i = 0; i < kUnit / 16; i++) {
          const uint8_t* from = rows_at(rows, 24, i, r8);
          for (int q = 0; q < 8; q++) _mm512_store_ps(raw + 64 + (i * 8 + q) * 16, wide(from + q * 32));
        }
        float* past = &y.slots[p.slot].past[size_t(r8) * 24];
        const float* conv = &y.conv[size_t(r8) * 32];
        const __m512 w[4] = {twice(conv), twice(conv + 8), twice(conv + 16), twice(conv + 24)};
        for (const auto& [first, end] : parts) {
          const int from = first * 2 + (first ? 0 : p.skip);
          std::memset(raw + (first * 2 + 5) * 8, 0, size_t(from - first * 2) * 32);  // the tokens that the slot has do not count, but their numbers must be finite
          std::memcpy(raw + (from + 5) * 8, past, 96);             // in front of each question: the end of the common text
          for (int q = first; q < end; q++) {
            const float* from = raw + (q * 2 + 5) * 8;
            __m512 s = _mm512_mul_ps(_mm512_loadu_ps(from), w[0]);
            for (int j = 1; j < 4; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(from + j * 8), w[j], s);
            _mm512_store_ps(all + (size_t(g) * kUnit + q * 2) * 8, _mm512_mul_ps(s, sigmoid(s)));
          }
          if (first < shared * 4) std::memcpy(past, raw + (common_end + 5) * 8, 96);
        }
      }
      for (int part = 0; part < 2; part++) {                       // q / sqrt(128), k
        __m512 s[kUnit / 2];
        for (auto& v : s) v = _mm512_setzero_ps();
        float* const f = all + size_t(part) * 16 * kUnit * 8;
        for (int g = 0; g < 16; g++) for (int q = 0; q < kUnit / 2; q++) { const __m512 v = _mm512_load_ps(f + (size_t(g) * kUnit + q * 2) * 8); s[q] = _mm512_fmadd_ps(v, v, s[q]); }
        const float k = part ? 1.f : 0.08838834764831845f;
        for (auto& v : s) v = two_of(k / std::sqrt(low_sum(v) + 1e-6f), k / std::sqrt(high_sum(v) + 1e-6f));
        for (int g = 0; g < 16; g++) for (int q = 0; q < kUnit / 2; q++) { float* p = f + (size_t(g) * kUnit + q * 2) * 8; _mm512_store_ps(p, _mm512_mul_ps(_mm512_load_ps(p), s[q])); }
      }
      const auto tile_of = [&](int part, int g, int block) { return all + ((size_t(part) * 16 + g) * kUnit + block * 8) * 8; };
      for (int four = 0; four < kBlocks / 4; four++)
        for (int half = 0; half < 2; half++) {                     // values: 64 numbers of both heads
          uint8_t* to = mine + (four * group + (half ? group - 2 : 0) + side) * kPieceBytes;
          for (int h = 0; h < 2; h++)
            for (int b = 0; b < 4; b++)
              for (int i = 0; i < 8; i++) {
                alignas(64) float t[64];
                transpose(tile_of(2 + h, half * 8 + i, four * 4 + b), t), put_tile(to + h * kResultBytes + (b * 8 + i) * kTile, t);
              }
          flush(to, kPieceBytes);
        }
      double again[2] = {1, 1}, left[2][kBefore + 1], part[2];     // of a question: what is left of the change of each block, of the common state
      for (int block = 0; block < kBlocks; block++) {
        auto& piece = *reinterpret_cast<DeltaPiece*>(mine + (block / 4 * group + 2 + block % 4 * (2 + p.histories) + p.histories + side) * kPieceBytes);
        auto* const history = reinterpret_cast<History*>(&piece - side - p.histories);
        const bool mine = block >= shared;
        const int number = mine ? block - p.start[block] : 0;      // of the block in its question
        __m512 gg[8][4], hh[8][4];
        for (auto* a : {&gg, &hh}) for (auto& r : *a) for (auto& c : r) c = _mm512_setzero_ps();
        for (int i = 0; i < 16; i++) {
          const float *q = tile_of(0, i, block), *k = tile_of(1, i, block);
          put_tile(piece.rows[i][0], k), put_two(piece.rows[i][1], q);
          for (int t = 0; t < 8; t++) {
            const __m512 kt = twice(k + t * 8), qt = twice(q + t * 8);
            for (int s = 0; s < 4; s++) { const __m512 v = _mm512_load_ps(k + s * 16); gg[t][s] = _mm512_fmadd_ps(kt, v, gg[t][s]), hh[t][s] = _mm512_fmadd_ps(qt, v, hh[t][s]); }
          }
        }
        for (int h = 0; h < 2; h++) {
          const int head = n + h * 16;
          Factors& f = piece.factors[h];
          double &g = y.slots[u.plot->slot].scale[head], A[8], W[8][8] = {}, MW[8][8] = {}, ratio[8][8];
          const auto a = [&](int t) { return u.a[size_t(block * 8 + t) * kStateHeads + head]; };
          if (block == 0) { again[h] = g < 0x1p-20 ? std::exp2(std::round(std::log2(g))) : 1, g /= again[h]; }  // what the last unit has left
          for (int t = 0; t < 8; t++) {
            A[t] = (t ? A[t - 1] : 1) * a(t), ratio[t][t] = 1;
            for (int s = 0; s < t; s++) ratio[t][s] = ratio[t - 1][s] * a(t);
            const double b = u.b[size_t(block * 8 + t) * kStateHeads + head];
            W[t][t] = b;
            for (int s = 0; s < t; s++) {
              const double c = b * ratio[t][s] * (s % 2 ? high_sum(gg[t][s / 2]) : low_sum(gg[t][s / 2]));
              for (int r = 0; r <= s; r++) W[t][r] -= c * W[s][r];
            }
            for (int s = 0; s <= t; s++) {
              const double c = ratio[t][s] * (s % 2 ? high_sum(hh[t][s / 2]) : low_sum(hh[t][s / 2]));
              for (int r = 0; r <= s; r++) MW[t][r] += c * W[s][r];
            }
          }
          alignas(64) float old[64] = {}, out[64], change[64], id[64] = {};
          if (mine) {                                              // the state in memory stays. change: what this block adds to the state at its end
            if (number == 0) part[h] = 1;
            const double now_g = g * std::max(part[h], 0x1p-20);   // the common state does not count any more below that
            for (int t = 0; t < 8; t++) old[t * 9] = float(now_g * A[t]), id[t * 9] = float(again[h]);
            again[h] = 1;
            for (int t = 0; t < 8; t++) for (int r = 0; r < 8; r++) out[t * 8 + r] = float(MW[t][r]), change[t * 8 + r] = float(ratio[7][t] * W[t][r]);
            for (int i = 0; i < number; i++) {
              alignas(64) float kk[64], qk[64];
              products(tile_of(1, 0, block), tile_of(1, 0, block - number + i), float(left[h][i] / now_g), kk);
              products(tile_of(0, 0, block), tile_of(1, 0, block - number + i), float(left[h][i] / now_g), qk);
              put_tile(history[i / 8].before[side * 2 + h][i % 8][0], kk), put_tile(history[i / 8].before[side * 2 + h][i % 8][1], qk);
              left[h][i] *= A[7];
            }
            left[h][number] = 1, part[h] *= A[7];
            put_two(f.old[0], old), put_two(f.out[0], out), put_two(f.change[0], change), put_tile(f.again, id);
            continue;
          }
          double next = std::max(g * A[7], 1e-30);                 // the state in memory does not count any more then
          for (int t = 0; t < 8; t++) old[t * 9] = float(g * A[t]), id[t * 9] = float(again[h]);
          again[h] = block + 1 < kBlocks && next < 0x1p-20 ? std::exp2(std::round(std::log2(next))) : 1;
          next /= again[h];
          for (int t = 0; t < 8; t++) for (int r = 0; r < 8; r++) out[t * 8 + r] = float(MW[t][r]), change[t * 8 + r] = float(ratio[7][t] / next * W[t][r]);
          g = next;
          put_two(f.old[0], old), put_two(f.out[0], out), put_two(f.change[0], change), put_tile(f.again, id);
        }
        flush(&piece, sizeof piece);
        for (int h = 0; h < 2; h++) for (int i = 0; i < number; i += 8) flush(history[i / 8].before[side * 2 + h], size_t(std::min(8, number - i)) * 2 * kTile);
      }
    }
  }
  // Outputs of the states -> norm(out) * silu(z)
  void finish_states(Unit& u, int l) {
    const Layer& y = layers_[l];
    const uint8_t *rows = u.rows.map<const uint8_t*>(), *mixed = u.mixed.map<const uint8_t*>();
    uint8_t* const x = u.out_x.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int head = 0; head < kStateHeads; head++) {
      const int pair = head % 16, core = head / 16;
      for (int part = 0; part < 2; part++) for (int b = 0; b < kUnit / 16; b++) flush(mixed + ((size_t(pair) * 2 + part) * 32 + b * 2 + core) * kResultBytes, 2048);
      for (int i = 0; i < 16; i += 4) for (int s = 0; s < kUnit / 16; s++) flush(rows_at(rows, 24, s, 1024 + head * 16 + i), 1024);
      _mm_mfence();
      alignas(64) uint8_t tiles[4][8 * kTile + 64];                // of 16 tokens: [4 of 32 numbers][8 tokens][8 numbers]
      for (int b = 0; b < kUnit / 8; b++) {
        alignas(64) float out[16][64];
        __m512 sum[4];
        for (auto& s : sum) s = _mm512_setzero_ps();
        for (int i = 0; i < 16; i++) {
          alignas(64) float t[64];
          const uint8_t* from = mixed + ((size_t(pair) * 2 + i / 8) * 32 + b / 2 * 2 + core) * kResultBytes + (b % 2 * 8 + i % 8) * 128;
          for (int q = 0; q < 4; q++) _mm512_store_ps(t + q * 16, wide(from + q * 32));
          transpose(t, out[i]);
          for (int q = 0; q < 4; q++) { const __m512 v = _mm512_load_ps(out[i] + q * 16); sum[q] = _mm512_fmadd_ps(v, v, sum[q]); }
        }
        for (auto& s : sum) s = inverse_rms(s, 128);
        for (int i = 0; i < 16; i++) {
          const uint8_t* z = rows_at(rows, 24, b >> 1, 1024 + head * 16 + i) + (b & 1) * 128;
          const __m512 w = twice(&y.unit_norm[i * 8]);
          uint8_t* to = tiles[i / 4] + ((b & 1) * 4 + i % 4) * kTile;
          for (int q = 0; q < 4; q++) {
            const __m512 v = wide(z + q * 32);
            put(to + q * 18, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(out[i] + q * 16), _mm512_mul_ps(sum[q], w)), _mm512_mul_ps(v, sigmoid(v))));
          }
        }
        if (b & 1) for (int i = 0; i < 4; i++) stream(x_at(x, 8, b >> 1, head * 16 + i * 4), tiles[i], 8 * kTile);
      }
    }
  }
  // Queries, keys and values. l = kLayers: only the keys and values, of the layer that guesses
  void prepare_attention(Unit& u, int l) {
    const int passes = l == kLayers ? 4 : 20;
    const Plot& p = *u.plot;
    const uint8_t* rows = u.rows.map<const uint8_t*>();
    uint8_t* const pieces = u.pieces.map<uint8_t*>();
    const int k = l / 4, first = p.position / 32, last = (p.position + p.blocks * 8 + 31) / 32;  // of 32 positions
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (int i = 0; i < kUnit / 8; i++) {
        alignas(64) float y[8][4096], q[8][kHead];
        const auto read = [&](int first, int count) {              // rows
          for (int r = 0; r < count / 8; r++) flush(rows_at(rows, passes, i >> 1, first / 8 + r) + (i & 1) * 128, 128);
          _mm_mfence();
          for (int r = 0; r < count / 8; r++) {
            const uint8_t* from = rows_at(rows, passes, i >> 1, first / 8 + r) + (i & 1) * 128;
            for (int t = 0; t < 4; t++) { const __m512 v = wide(from + t * 32); _mm256_storeu_ps(y[t * 2] + r * 8, _mm512_castps512_ps256(v)), _mm256_storeu_ps(y[t * 2 + 1] + r * 8, _mm512_extractf32x8_ps(v, 1)); }
          }
        };
        const Angles* const angles = &u.angles[i * 8];
        read(l == kLayers ? 0 : 8192, 2048);
        for (int t = 0; t < 8; t++) {
          for (int kv = 0; kv < kKv && i < p.blocks && i * 8 + t >= p.skip; kv++) {
            const int at = p.position + i * 8 + t;
            if (!p.valid[i * 8 + t]) { m.clear(k, kv, at); continue; }
            float* key = m.key(k, kv, at);
            rms_norm(y[t] + kv * kHead, m.k_norm[k].data(), kHead, key), angles[t].turn(key);
            std::memcpy(m.value(k, kv, at), y[t] + 1024 + kv * kHead, kHead * 4);
          }
        }
        if (l == kLayers || (l + 1 == kLayers && p.ends_early())) continue;
        read(0, 4096);
        const __m512 scale = _mm512_set1_ps(1.44269504f / 16);
        for (int h = 0; h < kHeads; h++) {
          for (int t = 0; t < 8; t++) rms_norm(y[t] + h * kHead, m.q_norm[k].data(), kHead, q[t]), angles[t].turn(q[t]);
          uint8_t* to = pieces + (size_t(h / 2) * 33 + 1 + i / 8 * 8 + h % 2 * 4 + i / 4 % 2 * 2) * kPieceBytes + i % 4 * 32 * kTile;
          for (int d = 0; d < 32; d++)
            for (int t = 0; t < 8; t += 2) put(to + d * kTile + t * 9, _mm512_mul_ps(_mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(q[t] + d * 8)), _mm256_loadu_ps(q[t + 1] + d * 8), 1), scale));
          flush(to, 32 * kTile);
        }
      }
#pragma omp for schedule(static)
      for (int i = 0; i < kKv * (last - first); i++) m.pack(p.slot, k, i % kKv, first + i / kKv, p.position / 8, p.position / 8 + p.blocks);
    }
  }
  // Compare the keys and values of a token with its residual in front of the layer.
  void check(Unit& u, int l) {
    const int tokens = u.plot->blocks * 8;
    int t = static_cast<int>(m.checks.next() % tokens);
    while (!u.plot->valid[t]) t = (t + tokens - 1) % tokens;
    const uint8_t* rows = u.rows.map<const uint8_t*>();
    alignas(64) float x[kDim];
    for (int r = 0; r < kEights; r++) std::memcpy(x + r * 8, u.residual() + (size_t(t / 8) * kEights + r) * 64 + t % 8 * 8, 32);
    rms_norm(x, layers_[l].norm.data(), kDim, x);
    m.checks.note(Checks::kEights, m.sums[l / 4].error(RowSums::kAll, x, [&](size_t i) {
      const uint8_t* from = rows_at(rows, 20, t >> 4, 1024 + static_cast<int>(i)) + (t >> 3 & 1) * 128 + t % 8 * 16;
      return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from))), 16));
    }));
  }
  // Attention -> its results, with the gates
  void finish_attention(Unit& u) {
    const uint8_t *rows = u.rows.map<const uint8_t*>(), *mixed = u.mixed.map<const uint8_t*>();
    uint8_t* const x = u.out_x.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int h = 0; h < kHeads; h++) {
      const uint8_t* const mine = mixed + size_t(h) * 64 * kResultBytes;
      flush(mine, 64 * kResultBytes);
      for (int i = 0; i < 32; i += 4) for (int s = 0; s < kUnit / 16; s++) flush(rows_at(rows, 20, s, 512 + h * 32 + i), 1024);
      _mm_mfence();
      alignas(64) uint8_t tiles[8][8 * kTile + 64];                // of 16 tokens: [8 of 32 numbers][8 tokens][8 numbers]
      for (int b = 0; b < kUnit / 8; b++) {
        for (int half = 0; half < 2; half++) {
          const uint8_t* from = mine + (b / 8 * 16 + (half * 4 + b % 4) * 2 + b / 4 % 2) * kResultBytes;
          const float* sums = reinterpret_cast<const float*>(from + 2048);
          for (int i = 0; i < 16; i++) {
            const int d8 = half * 16 + i;
            const uint8_t* g = rows_at(rows, 20, b >> 1, 512 + h * 32 + d8) + (b & 1) * 128;
            uint8_t* to = tiles[d8 / 4] + ((b & 1) * 4 + d8 % 4) * kTile;
            for (int q = 0; q < 4; q++) put(to + q * 18, _mm512_mul_ps(_mm512_div_ps(wide(from + i * 128 + q * 32), _mm512_loadu_ps(sums + q * 16)), sigmoid(wide(g + q * 32))));
          }
        }
        if (b & 1) for (int i = 0; i < 8; i++) stream(x_at(x, 8, b >> 1, h * 32 + i * 4), tiles[i], 8 * kTile);
      }
    }
  }

  // -------------------------------------------------------------- runs
  void launch(Unit& u, int l, int step) {
    const int k = kind(l, step);
    Layer& y = layers_[std::min(l, kLayers - 1)];
    xrt::run& run = u.runs[k];
    if (!run) run = xrt::run(kernel_), run.set_arg(0, 3u), run.set_arg(1, k == kAttend ? u.code : code_[k]), run.set_arg(2, uint32_t(words_[k].size()));
    if (l == kLayers) {
      run.set_arg(3, step ? guess_keys_ : guess_in_), run.set_arg(4, step ? u.x : u.out_x), run.set_arg(5, u.pieces), run.set_arg(6, step ? u.rows : u.forward);
    } else {
      run.set_arg(3, step == 0 ? y.in : step == 2 ? y.out : step == 3 ? y.forward : u.pieces);
      run.set_arg(4, step == 0 ? u.x : step == 1 ? u.pieces : step == 2 ? u.out_x : u.forward_x);
      run.set_arg(5, k == kStates ? y.slots[u.plot->slot].state : u.pieces);
      run.set_arg(6, step == 0 ? u.rows : step == 1 ? u.mixed : u.forward);
    }
    if (l < kLayers && step == 1) {
      const Plot& plot = *u.plot;
      uint8_t* p = u.pieces.map<uint8_t*>();
      const int size = k == kStates ? 1 + 8 * (4 + 4 * (2 + plot.histories)) : 33, keys = ((kTwoWay ? plot.common : plot.position + plot.blocks * 8) + 31) / 32;
      const int away = kTwoWay && k == kAttend ? 2 * kPositions : 0;  // the kernel hides the keys behind a token: with such numbers, all keys are in front of all tokens
      for (int c = 0; c < kColumns; c++) {
        fill_plan(p + size_t(c) * size * kPieceBytes, k == kStates ? kDelta : kAttention, 0, 0);
        auto& plan = *reinterpret_cast<Plan*>(p + size_t(c) * size * kPieceBytes);
        plan.keys = keys, plan.first = -plot.position - away, plan.shared = static_cast<int16_t>(plot.shared - away / 8), plan.histories = static_cast<int16_t>(plot.histories);
        plan.last = ((2u << (plot.common - 1) % 8) - 1) * 0x01010101u, std::memcpy(plan.start, plot.start, sizeof plan.start), _mm_clflushopt(&plan);
      }
      if (k == kStates) {
        run.set_arg(1, state_code_[plot.histories]), run.set_arg(2, state_words_[plot.histories]);
      } else {
        for (size_t at : lengths_) u.code.map<uint32_t*>()[at] = uint32_t(keys) * 8 * 576;
        u.code.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        run.set_arg(5, y.slots[plot.slot].keys);
      }
    }
    _mm_mfence();
    run.start(), u.run = &run;
  }
  void host(Unit& u, int l, int step) {
    uint8_t* const results = u.forward.map<uint8_t*>();
    if (l == kLayers) {
      if (step == 0) std::memset(u.residual(), 0, size_t(kUnit) * kDim * 4), add(u, results, m.guess_in.data(), u.x.map<uint8_t*>());
      else prepare_attention(u, l);
    } else if (step == 0) {
      if (delta(l)) prepare_states(u, l);
      else prepare_attention(u, l), check(u, l);
    } else if (step == 1) {
      if (delta(l)) finish_states(u, l);
      else finish_attention(u);
    } else if (step == 2) {
      add(u, results, layers_[l].ffn_norm.data(), u.forward_x.map<uint8_t*>());
    } else if (l + 1 < kLayers) {
      add(u, results + kGates, layers_[l + 1].norm.data(), u.x.map<uint8_t*>());
    } else {
      answer(u, results + kGates);
      if (u.plot->behind >= 0) add_last(u, results + kGates, u.out_x.map<uint8_t*>());
    }
  }

  Memory& m;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  std::vector<uint32_t> words_[kKinds];
  std::vector<size_t> lengths_;                                    // where the instructions of the attention have the length of the keys
  xrt::bo code_[kKinds], state_code_[3];                           // state_code_: for the number of histories
  uint32_t state_words_[3];
  xrt::bo guess_in_, guess_keys_;                                  // weights of the layer that guesses: 5120 -> 2560, keys and values
  std::vector<float> both_;                                        // norm of the output * norm of the residual in the layer that guesses
  Layer layers_[kLayers];
  int lengths_of_[kSlots] = {};                                    // the tokens of their common texts
  Unit units_[kUnits];
};
}  // namespace prefill
using prefill::Prefill;
