// Prefill of Qwen3.5-4B for units of 256 tokens (npu/qwen35/prefill.cc, npu/qwen35/prefill_graph.py). The NPU computes the matrix products, the states of the
// DeltaNets and the attention; the host computes norms, residuals, convolutions, rotary embeddings and the factors of the DeltaNets. A layer has four steps on
// the NPU with the work of the host between them. The units go through the steps one behind the other: the host prepares the next step of one while the NPU
// works on others. A tile holds 8 tokens x 8 numbers; a residual is [32 of 8 tokens][kEights of 8 numbers] tiles.
#pragma once

namespace prefill {
#include "../npu/qwen35/prefill_layout.h"
constexpr int kEights = kDim / 8, kUnits = 4, kSides = 2, kStateHeads = 32;
enum { kInDelta, kInFull, kStates, kAttend, kOutDelta, kOutFull, kForward2, kForward, kGuessIn, kGuessKeys, kKinds };  // steps. The last two: for the layer that guesses
constexpr const char* kNames[kKinds] = {"in_delta", "in_attention", "delta", "attention", "out_delta", "out_attention", "feed_forward_sum", "feed_forward", "guess_in", "guess_keys"};
constexpr size_t kRowsOf512 = size_t(kColumns) * 8 * kResultBytes;  // the results of a pass for a chunk
constexpr size_t kGates = size_t(2) * 16 * 18 * kPieceBytes;        // x of the second product of a feed-forward block, in front of its results
constexpr size_t kStateBytes = size_t(kColumns) * 64 * kPieceBytes, kDeltaPieces = 1 + 8 * 12;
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
    for (int k = 0; k < kKinds; k++) {
      const auto bytes = read_file(folder + "/prefill_" + kNames[k] + ".bin");
      words_[k].resize(bytes.size() / 4), std::memcpy(words_[k].data(), bytes.data(), bytes.size());
      code_[k] = instructions(k);
    }
    for (size_t i = 0; i < words_[kAttend].size(); i++) if (words_[kAttend][i] == kKeyMark) lengths_.push_back(i);
    require(lengths_.size() == kColumns, "the instructions do not match npu/qwen35/prefill_graph.py");
    for (Unit& u : units_) {
      u.x = buffer(size_t(2) * 16 * 5 * kPieceBytes, 1), u.rows = buffer(2 * 24 * kRowsOf512, 3);
      u.pieces = buffer(kDeltaPieces * kColumns * kPieceBytes, 1), u.mixed = buffer(size_t(16) * 64 * kResultBytes, 3);
      u.out_x = buffer(size_t(2) * 16 * 10 * kPieceBytes, 1), u.forward_x = buffer(size_t(2) * 16 * 5 * kPieceBytes, 1), u.forward = buffer(kGates + 2 * 5 * kRowsOf512, 3);
      u.code = instructions(kAttend);
      for (auto* b : {&u.x, &u.rows, &u.pieces, &u.mixed, &u.out_x, &u.forward_x, &u.forward}) std::memset(b->map<char*>(), 0, b->size()), b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (int l = 0; l < kLayers; l++) load(l);
    if (m.guess) {
      load_guess(), both_.resize(kDim);
      for (int i = 0; i < kDim; i++) both_[i] = m.norm[i] * m.state_norm[i];
    }
  }
  ~Prefill() {
    for (Unit& u : units_) if (u.run) u.run->wait(std::chrono::milliseconds(2000));
  }
  // The tokens of `text` from `start` on: 0, or where the last call has ended. behind: the token behind them, for the layer that guesses
  void run(const std::vector<int>& text, int start, int behind) {
    if (start == 0) clear();
    const int last = m.guess ? kLayers * 4 + 1 : (kLayers - 1) * 4, count = static_cast<int>(text.size());
    total_ = count, behind_ = behind;
    int next = start / 8 * 8, skip = start % 8;                    // the memory of the keys has groups of 8
    const auto load_unit = [&](Unit& u) {
      u.step = -1;
      if (next >= count) return;
      u.tokens = &text[next], u.position = next, u.count = std::min(kUnit, count - next), u.skip = skip, next += u.count, skip = 0, u.step = 0;
      begin(u);
      launch(u, 0, 0);
      if (delta(0)) rates(u, 0);
    };
    const int used = std::min(kUnits, (count - next + kUnit - 1) / kUnit);
    for (int i = 0; i < used; i++) load_unit(units_[i]);
    for (bool busy = true, started = false; busy;) {
      const bool spread_out = !started;                            // at the start, a unit waits until it is one step behind the one before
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
        if (at == last) { load_unit(u); continue; }
        u.step = at + 1;
        launch(u, u.step / 4, u.step % 4);
        if (u.step % 4 == 0 && u.step < kLayers * 4 && delta(u.step / 4)) rates(u, u.step / 4);
      }
    }
  }
  // The states behind the last token, for the decoder
  void hand_over(Decoder& to) const {
#pragma omp parallel for schedule(static)
    for (int n = 0; n < kHalf; n++)
      for (int l = 0; l < kLayers; l++) {
        if (!delta(l)) continue;
        const Layer& y = layers_[l];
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
  struct Layer {
    xrt::bo in, out, forward, state, keys;
    std::vector<float> norm, ffn_norm, conv, unit_norm, rate, bias, rates;  // conv: [1024 of 8 channels][4][8]. rates: [alpha, beta][32] rows of x
    std::vector<float> past;                                       // the last 3 products in front of the convolution: [1024 of 8 channels][3][8]
    double scale[kStateHeads];                                     // a state is this times the numbers in memory
  };
  struct Unit {
    xrt::bo x, rows, pieces, mixed, out_x, forward_x, forward, code;  // of the steps: x of the first product, its rows, inputs and results of the second step ...
    std::vector<float> h = std::vector<float>(size_t(kUnit) * kDim + 16);
    std::vector<double> a = std::vector<double>(size_t(kUnit) * kStateHeads), b = a;
    xrt::run runs[kKinds], *run = nullptr;                         // made once: a hang followed now and then when they came and went. run: the active one
    const int* tokens;
    int position, count, skip, step;                               // position: a multiple of 8. The context has the first `skip` tokens; count includes them
    float* residual() { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(h.data()) + 63) & ~uintptr_t(63)); }
  };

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
  void clear() {                                                   // for a new text
#pragma omp parallel for schedule(dynamic)
    for (int l = 0; l < kLayers; l++) {
      Layer& y = layers_[l];
      if (!delta(l)) continue;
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
  void load_guess() {
    Rows list[2];
    Memory::add_rows(list[0], *m.guess, "blk.32.nextn.eh_proj.weight", 2 * kDim, kDim);
    for (const char* name : {"blk.32.attn_k.weight", "blk.32.attn_v.weight"}) Memory::add_rows(list[1], *m.guess, name, kDim, 1024);
    for (int i = 0; i < 2; i++)
      make(i ? guess_keys_ : guess_in_, kRowsOut, i ? 4 : 5, 1, i ? 5 : 10, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(list[i], first_row(pass, c, g), b, to); });
  }
  static void plain(const Rows& list, size_t first, int b, uint8_t* to) {
    pack([&](int r) { return list[first + r]; }, [&](int k) { return b * 16 + k; }, to);
  }
  static void exact(const std::vector<float>& v, int columns, size_t first, int b, uint8_t* to, uint8_t* more) {
    pack_two([&](int r) { return &v[(first + r) * columns]; }, [&](int k) { return b * 16 + k; }, to, more);
  }
  void load(int l) {
    Layer& y = layers_[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    y.norm = m.file.floats(p + "attn_norm.weight", {kDim}), y.ffn_norm = m.file.floats(p + "post_attention_norm.weight", {kDim});
    Rows in, out, gate, up, down;
    if (delta(l)) Memory::add_rows(in, m.file, p + "attn_qkv.weight", kDim, 8192), Memory::add_rows(in, m.file, p + "attn_gate.weight", kDim, 4096);
    else in = Decoder::queries(m.file, p), Memory::add_rows(in, m.file, p + "attn_k.weight", kDim, 1024), Memory::add_rows(in, m.file, p + "attn_v.weight", kDim, 1024);
    make(y.in, kRowsOut, static_cast<int>(in.size() / 512), 1, 5, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t*) { plain(in, first_row(pass, c, g), b, to); });
    if (l + 1 == kLayers && !m.guess) return;                      // the last layer ends with its keys and values then
    if (delta(l)) {
      const auto v = values(m.file.at(p + "ssm_out.weight", 13, {4096, kDim}));
      make(y.out, kRowsOut, 5, 2, 8, [&](int pass, int c, int g, int b, uint8_t* to, uint8_t* more) { exact(v, 4096, first_row(pass, c, g), b, to, more); });
      y.rates = values(m.file.at(p + "ssm_alpha.weight", 8, {kDim, 32}));
      const auto beta = values(m.file.at(p + "ssm_beta.weight", 8, {kDim, 32})), conv = m.file.floats(p + "ssm_conv1d.weight", {4, 8192});
      y.rates.insert(y.rates.end(), beta.begin(), beta.end());
      y.conv.resize(conv.size());
      for (int c = 0; c < 8192; c++) for (int j = 0; j < 4; j++) y.conv[c / 8 * 32 + j * 8 + c % 8] = conv[c * 4 + j];
      y.unit_norm = m.file.floats(p + "ssm_norm.weight", {128}), y.bias = m.file.floats(p + "ssm_dt.bias", {32}), y.rate = m.file.floats(p + "ssm_a", {32});
      y.state = buffer(kStateBytes, 2);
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
  void begin(Unit& u) {
    uint8_t* const x = u.x.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 16; i++) {
      alignas(64) float rows[16][kDim];
      for (int t = 0; t < 16; t++) row6(m.table + size_t(u.tokens[std::min(i * 16 + t, u.count - 1)]) * kRow6, rows[t]);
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
  // Behind the last layer: h += rows, then the x of the layer that guesses: normal(token behind this one), normal(normal(h))
  void add_last(Unit& u, const uint8_t* rows, uint8_t* x) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kUnit / 16; i++) {
      alignas(64) static thread_local float e[16][kDim], tiles[2 * kEights][64];
      for (int t = 0; t < 16; t++) {
        const int at = std::min(i * 16 + t, u.count - 1);
        row6(m.table + size_t(u.position + at + 1 < total_ ? u.tokens[at + 1] : behind_) * kRow6, e[t]);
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
          if (i * 8 + t < u.skip || i * 8 + t >= u.count) { a = 1, b = 0; continue; }
          const double v = double(out[t][h]) + y.bias[h];
          a = std::exp(y.rate[h] * (v > 30 ? v : std::log1p(std::exp(v)))), b = 1 / (1 + std::exp(-double(out[t][32 + h])));
        }
    }
  }
  // Products -> convolution -> unit vectors, values and factors for the states
  void prepare_states(Unit& u, int l) {
    Layer& y = layers_[l];
    const uint8_t* rows = u.rows.map<const uint8_t*>();
    uint8_t* const pieces = u.pieces.map<uint8_t*>();
    constexpr int kBlocks = kUnit / 8;
#pragma omp parallel for schedule(dynamic)
    for (int n = 0; n < kHeads; n++) {
      static thread_local std::vector<float> memory(size_t(64) * kUnit * 8 + 16);
      float* const all = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(memory.data()) + 63) & ~uintptr_t(63));  // [q, k, v, v][16 of 8 numbers][token][8]
      uint8_t* const mine = pieces + (size_t(n / 2) * kDeltaPieces + 1) * kPieceBytes;
      const int side = n % 2;
      for (int g = 0; g < 64; g++) {
        const int r8 = (g < 48 ? g / 16 * 256 + n * 16 : 512 + (n + 16) * 16) + g % 16;
        alignas(64) float raw[(kUnit + 8) * 8];                    // token t is at (t + 8) * 8
        if (g % 4 == 0) { for (int i = 0; i < kUnit / 16; i++) flush(rows_at(rows, 24, i, r8), 1024); _mm_mfence(); }
        for (int i = 0; i < kUnit / 16; i++) {
          const uint8_t* from = rows_at(rows, 24, i, r8);
          for (int q = 0; q < 8; q++) _mm512_store_ps(raw + 64 + (i * 8 + q) * 16, wide(from + q * 32));
        }
        float* past = &y.past[size_t(r8) * 24];
        std::memset(raw + 5 * 8, 0, size_t(u.skip) * 32);          // the first tokens do not count, but their numbers must be finite
        std::memcpy(raw + (u.skip + 5) * 8, past, 96), std::memcpy(past, raw + (u.count + 5) * 8, 96);
        const float* conv = &y.conv[size_t(r8) * 32];
        const __m512 w[4] = {twice(conv), twice(conv + 8), twice(conv + 16), twice(conv + 24)};
        for (int q = 0; q < kUnit / 2; q++) {
          const float* from = raw + (q * 2 + 5) * 8;
          __m512 s = _mm512_mul_ps(_mm512_loadu_ps(from), w[0]);
          for (int j = 1; j < 4; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(from + j * 8), w[j], s);
          _mm512_store_ps(all + (size_t(g) * kUnit + q * 2) * 8, _mm512_mul_ps(s, sigmoid(s)));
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
          uint8_t* to = mine + (four * 12 + (half ? 10 : 0) + side) * kPieceBytes;
          for (int h = 0; h < 2; h++)
            for (int b = 0; b < 4; b++)
              for (int i = 0; i < 8; i++) {
                alignas(64) float t[64];
                transpose(tile_of(2 + h, half * 8 + i, four * 4 + b), t), put_tile(to + h * kResultBytes + (b * 8 + i) * kTile, t);
              }
          flush(to, kPieceBytes);
        }
      double again[2] = {1, 1};
      for (int block = 0; block < kBlocks; block++) {
        auto& piece = *reinterpret_cast<DeltaPiece*>(mine + (block / 4 * 12 + 2 + block % 4 * 2 + side) * kPieceBytes);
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
          double &g = y.scale[head], A[8], W[8][8] = {}, MW[8][8] = {}, ratio[8][8];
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
          double next = std::max(g * A[7], 1e-30);                 // the state in memory does not count any more then
          for (int t = 0; t < 8; t++) old[t * 9] = float(g * A[t]), id[t * 9] = float(again[h]);
          again[h] = block + 1 < kBlocks && next < 0x1p-20 ? std::exp2(std::round(std::log2(next))) : 1;
          next /= again[h];
          for (int t = 0; t < 8; t++) for (int r = 0; r < 8; r++) out[t * 8 + r] = float(MW[t][r]), change[t * 8 + r] = float(ratio[7][t] / next * W[t][r]);
          g = next;
          put_two(f.old[0], old), put_two(f.out[0], out), put_two(f.change[0], change), put_tile(f.again, id);
        }
        flush(&piece, sizeof piece);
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
          uint8_t* to = x_at(x, 8, b >> 1, head * 16 + i) + (b & 1) * 4 * kTile;
          for (int q = 0; q < 4; q++) {
            const __m512 v = wide(z + q * 32);
            put(to + q * 18, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(out[i] + q * 16), _mm512_mul_ps(sum[q], w)), _mm512_mul_ps(v, sigmoid(v))));
          }
          flush(to, kTile);
        }
      }
    }
  }
  // Queries, keys and values. l = kLayers: only the keys and values, of the layer that guesses
  void prepare_attention(Unit& u, int l) {
    const int passes = l == kLayers ? 4 : 20;
    const uint8_t* rows = u.rows.map<const uint8_t*>();
    uint8_t* const pieces = u.pieces.map<uint8_t*>();
    const int k = l / 4, end = u.position + u.count;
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
        std::vector<Angles> angles;
        for (int t = 0; t < 8; t++) angles.emplace_back(u.position + i * 8 + t);
        read(l == kLayers ? 0 : 8192, 2048);
        for (int t = 0; t < 8; t++) {
          if (i * 8 + t < u.skip || i * 8 + t >= u.count) continue;
          for (int kv = 0; kv < kKv; kv++) {
            const int at = u.position + i * 8 + t;
            float* key = m.key(k, kv, at);
            rms_norm(y[t] + kv * kHead, m.k_norm[k].data(), kHead, key), angles[t].turn(key);
            std::memcpy(m.value(k, kv, at), y[t] + 1024 + kv * kHead, kHead * 4);
          }
        }
        if (l == kLayers || (l + 1 == kLayers && !m.guess)) continue;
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
      for (int i = 0; i < kKv * ((u.count + 7) / 8); i++) {
        const int kv = i % kKv, eight = u.position / 8 + i / kKv;
        for (int t = end; t < eight * 8 + 8; t++) m.clear(k, kv, t);
        m.pack(k, kv, eight);
      }
    }
  }
  // Compare the keys and values of a token with its residual in front of the layer.
  void check(Unit& u, int l) {
    const int t = u.skip + static_cast<int>(m.checks.next() % (u.count - u.skip));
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
      for (int b = 0; b < kUnit / 8; b++)
        for (int half = 0; half < 2; half++) {
          const uint8_t* from = mine + (b / 8 * 16 + (half * 4 + b % 4) * 2 + b / 4 % 2) * kResultBytes;
          const float* sums = reinterpret_cast<const float*>(from + 2048);
          for (int i = 0; i < 16; i++) {
            const int d8 = half * 16 + i;
            const uint8_t* g = rows_at(rows, 20, b >> 1, 512 + h * 32 + d8) + (b & 1) * 128;
            uint8_t* to = x_at(x, 8, b >> 1, h * 32 + d8) + (b & 1) * 4 * kTile;
            for (int q = 0; q < 4; q++) put(to + q * 18, _mm512_mul_ps(_mm512_div_ps(wide(from + i * 128 + q * 32), _mm512_loadu_ps(sums + q * 16)), sigmoid(wide(g + q * 32))));
            flush(to, kTile);
          }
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
      run.set_arg(5, k == kStates ? y.state : u.pieces);
      run.set_arg(6, step == 0 ? u.rows : step == 1 ? u.mixed : u.forward);
    }
    if (l < kLayers && step == 1) {
      uint8_t* p = u.pieces.map<uint8_t*>();
      const int size = k == kStates ? kDeltaPieces : 33, keys = (u.position + u.count + 31) / 32;
      for (int c = 0; c < kColumns; c++) {
        fill_plan(p + size_t(c) * size * kPieceBytes, k == kStates ? kDelta : kAttention, 0, 0);
        auto& plan = *reinterpret_cast<Plan*>(p + size_t(c) * size * kPieceBytes);
        plan.keys = keys, plan.first = -u.position, _mm_clflushopt(&plan);
      }
      if (k == kAttend) {
        for (size_t at : lengths_) u.code.map<uint32_t*>()[at] = uint32_t(keys) * 8 * 576;
        u.code.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (!y.keys) y.keys = xrt::bo(m.packed, m.packed.size() - Memory::place(l / 4, 0), Memory::place(l / 4, 0));
        run.set_arg(5, y.keys);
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
      add_last(u, results + kGates, u.out_x.map<uint8_t*>());
    }
  }

  Memory& m;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  std::vector<uint32_t> words_[kKinds];
  std::vector<size_t> lengths_;                                    // where the instructions of the attention have the length of the keys
  xrt::bo code_[kKinds], guess_in_, guess_keys_;                   // weights of the layer that guesses: 5120 -> 2560, keys and values
  Layer layers_[kLayers];
  std::vector<float> both_;                                        // norm of the output * norm of the residual in the layer that guesses
  int total_ = 0, behind_ = 0;                                     // tokens of the text, the token behind them
  Unit units_[kUnits];
};
}  // namespace prefill
using prefill::Prefill;
