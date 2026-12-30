// Prompt processing for 128 tokens at a time (npu/prefill.cc). The NPU computes the matrix products and the attention; the host computes norms,
// residuals, short convolutions and rotary embeddings. Every layer has three steps on the NPU with the work of the host between them. Several
// chunks go through the steps one behind the other, so that the host prepares the next step of one while the NPU works on another one.
// A tile holds 8 tokens x 8 numbers; a residual is [16 of 8 tokens][kEights of 8 numbers] tiles.
#pragma once

// Where the NPU finds the keys and values: bytes from one head of the keys, layer with attention and block of 32 positions to the next one. A block has
// kKeyPieces pieces. npu/decode_graph.py has the same order. Every layer starts at a page: it can be a buffer inside the one of all layers.
struct KeyPlaces {
  size_t head, layer, block, bytes;
  explicit KeyPlaces(int span) {
    if (kSlides) layer = 20480, head = kAttentions * layer, block = kKv * head, bytes = size_t(span + 127) / 128 * 4 * block;
    else block = kKeyPieces * kPieceBytes, layer = size_t(span + 255) / 256 * 8 * block, head = kAttentions * layer, bytes = kKv * head;
  }
};

class Prefill {
  static constexpr int kChunk = 128, kUnits = 5, kTile = 72;       // kUnits: runs at a time, of one chunk or two. kTile: bytes in bfp16
  enum { kConvolution, kQueries, kOutput, kAttention, kFeedForward, kSteps };
  struct Step {
    const char* name;                                              // of the instruction stream; the one for two chunks ends with a 2
    int op, passes, pieces;                                        // the plan; pieces per pair in the inputs
    size_t rows_at, bytes;                                         // of the results: where the rows start, and all of them
    int second;                                                    // blocks of the second product of the step, whose plan and x are in the results
    int plan_stride() const { return second + 1; }
  };
  static constexpr size_t kPass = size_t(kPairs) * 8 * kResultBytes;  // the results of a pass
  static constexpr size_t kFour = size_t(kPairs) * (kMixedGroups + 1) * kPieceBytes, kMany = size_t(kPairs) * (kBlocks + 1) * kPieceBytes;  // second products
  static constexpr int kEights = kDim / 8, kPasses = kDim / 1024;  // of the residual
  static constexpr Step steps[kSteps] = {{"prefill_convolution", kPlanRows, 3 * kPasses, kGroups + 1, 0, 3 * kPasses * kPass, 0},
                                         {"prefill_queries", kPlanRows, (kInputRows + 1023) / 1024, kGroups + 1, 0, (kInputRows + 1023) / 1024 * kPass, 0},
                                         {"prefill_output", kPlanRows, kPasses, kGroups + 1, 0, kPasses * kPass, 0},
                                         {"prefill_attention", kPlanAttention, 2, 7, kFour, kFour + kPasses * kPass, kMixedGroups},
                                         {"prefill_feed_forward", kPlanGated, kBlocks, kGroups + 1, kMany, kMany + kPasses * kPass, kBlocks}};
  static constexpr size_t kReadBytes = 2 * kPieceBytes;            // 32 keys, their values. In front of them is what is left of the keys behind 8 bits
  // npu/shape.py: the lengths of the keys (words) and the distance of the heads (bytes) that this class replaces
  static constexpr uint32_t kLengthMark[2] = {101 * kReadBytes / 4, 107 * kReadBytes / 4}, kHeadMark = kSlides ? 4 * 56320 : 131 * kKeyPieces * kPieceBytes;

  struct Chunk {
    uint8_t *in[kSteps], *out[kSteps];
    std::vector<float> h = std::vector<float>(kChunk * kDim + kLanes);
    Angles angles[kChunk];
    const int* tokens;                                             // the first one that is new
    int position, skip, count;                                     // position: a multiple of 32. The context has the first `skip` tokens; count includes them
    float* residual() { return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(h.data()) + 63) & ~uintptr_t(63)); }
  };
  struct Unit {
    xrt::bo in[kSteps], out[kSteps], attention_code[2];
    xrt::run run[2][kSteps], *running = nullptr;                   // run: for the first chunk alone, for both
    int two = 0;
  };
  struct Weights {
    xrt::bo in, out, forward;
    std::vector<xrt::bo> keys_from;                                // the keys and values from a multiple of 128 positions on
    uint8_t* key_data = nullptr;
  };

 public:
  double waited = 0;                                               // ms for the NPU, since the start of the last run()

  // span: positions in the keys and values of a head
  // keys: see KeyPlaces. The decoder uses the same ones
  Prefill(xrt::device& device, const std::string& dir, Layer* layers, int span, Checks& checks, const xrt::bo& keys)
      : checks_(checks), device_(device), layers_(layers), span_(span), places_(span), keys_(keys) {
    const xrt::xclbin bin(read_file(dir + "/prefill.xclbin"));
    context_ = xrt::hw_context(device_, device_.register_xclbin(bin));
    kernel_ = xrt::kernel(context_, bin.get_kernels().at(0).get_name());
    for (int two = 0; two < 2; two++)
      for (int i = 0; i < kSteps; i++) {
        if (!needed(i)) continue;
        const auto bytes = read_file(dir + "/" + steps[i].name + (two ? "2.bin" : ".bin"));
        auto& words = words_[two][i];
        words.resize(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), bytes.size());
        if (i == kAttention) find_marks(two);
        code_[two][i] = code(words);
      }
    for (int u = 0; u < kUnits; u++) prepare_unit(u);
    std::vector<int> natural(kFfn / 32), heads(kMixed / 32);
    std::iota(natural.begin(), natural.end(), 0);
    for (int i = 0; i < 4; i++)
      for (int h = 0; h < kHeads; h++) heads[i * kHeads + h] = h * 4 + i;  // the attention returns 32 numbers of every head
    for (int l = 0; l < kLayers; l++) {
      Layer& layer = layers_[l];
      Weights& w = weights_[l];
      w.in = pack({&layer.in}, steps[kind(layer, 0)].passes, kGroups, natural);
      if (l + 1 < kLayers) {                                       // the last layer ends with its states, or its keys and values
        w.out = pack({&layer.out}, kPasses, layer.attention ? kMixedGroups : kGroups, layer.attention ? heads : natural);
        const size_t down = size_t(kPairs) * kBlocks * kGroups * 4 * kPieceBytes;
        w.forward = buffer(down + size_t(kPairs) * kPasses * kBlocks * 4 * kPieceBytes, 0);
        pack({&layer.gate, &layer.up}, kBlocks, kGroups, natural, w.forward.map<uint8_t*>());
        pack({&layer.down}, kPasses, kBlocks, natural, w.forward.map<uint8_t*>() + down);
        w.forward.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      }
      if (!layer.attention) continue;
      w.key_data = keys_.map<uint8_t*>() + attentions_++ * places_.layer;
      w.keys_from.resize(size_t(span) / kChunk + 1);
    }
  }
  ~Prefill() { settle(); }

  // The keys and values from `position` on will change. 8 values share an exponent, so the NPU needs those before `position` again.
  void forget(int position) {
    if (packed_ > position) packed_ = position / 8 * 8;
  }
  // Prepare those before `position` for the NPU.
  void ready(int position) {
    require(!failed_, "an NPU run failed before: open the engine again");
    for (; packed_ < position; packed_ = (packed_ / 8 + 1) * 8) {
#pragma omp parallel for schedule(static)
      for (int i = 0; i < kAttentions * kKv; i++) {
        const int l = kLayerOf[1][i / kKv], kv = i % kKv;
        clear_values(l, kv, position, (packed_ / 8 + 1) * 8);
        pack_keys(l, kv, packed_ / 8);
        const uint8_t* at = key_block(l, kv, packed_ / 32) + packed_ / 8 % 4 * kTile;
        for (int d = 0; d < 16 * kKeyPieces; d++) flush(at + d * 4 * kTile, kTile);
      }
    }
    packed_ = position;
  }

  static constexpr int kSamples = kFfn / 32;
  static size_t sample(int i) { return size_t(i) * 32 + i * 7 % 32; }  // a channel of the feed-forward block for each 32 rows

  // Append tokens. states: for every convolution layer the last 6 tokens, [256 of 8 numbers][6 tokens][8].
  // embed(token, float[kDim]), angles(position), remember(layer, queries to gates, position, angles): what the model does for one token
  // attend(layer, queries to gates, position, kv head, angles, float[kMixed]): the attention of its query heads
  // keep(layer, residual behind it, position, first token, end): 128 tokens from a multiple of 32 on, the ones from the first to the end are new
  // residuals: keep() needs all of them up to the layer before the last one
  template <class E, class A, class R, class T, class K>
  void run(const int* tokens, int count, int position, std::vector<float>* states, E embed, A angles, R remember, T attend, K keep, bool residuals) {
    require(!failed_, "an NPU run failed before: open the engine again");
    waited = 0;
    if (packed_ < position) ready(position);
    failed_ = true;                                                // until the end: after an error, runs may still use the buffers
    int start = position / 32 * 32, left = position % 32 + count;
    const int end = position + count, chunks = (left + kChunk - 1) / kChunk, units = std::max(std::min(chunks, 2), (chunks + 1) / 2);
    int twos = chunks - units, next = 0, step[kUnits];             // step: of 3 for each layer; -1: nothing left to do
    const auto load = [&](int u) {
      step[u] = -1;
      if (next == units) return;
      next++;
      units_[u].two = twos-- > 0;
      for (int i = 0; i <= units_[u].two; i++) {
        Chunk& c = chunks_[u * 2 + i];
        c.position = start, c.skip = std::max(0, position - start), c.count = std::min(kChunk, left), c.tokens = tokens;
        tokens += c.count - c.skip, start += kChunk, left -= kChunk;
        begin(c, embed, angles);
      }
      step[u] = 0;
      launch(u, 0, 0);
    };
    // If the last layer has attention, all units end with its keys and values. Otherwise it only needs the states behind the last 6 tokens, and the
    // layer before it is an attention layer: units without these tokens end with the keys and values of that one.
    const auto last_step = [&](int u) {
      if (attends(kLayers - 1)) return (kLayers - 1) * 3;
      const Chunk& c = chunks_[u * 2 + units_[u].two];
      return c.position + c.count > end - 6 ? (kLayers - 1) * 3 : (kLayers - 2) * 3 + (residuals ? 2 : 0);
    };
    int used = std::min(units, kUnits);
    while (used > 2 && units > used && units % used == 1) used--;  // a last unit alone would leave the NPU idle while the host works
    for (int u = 0; u < used; u++) load(u);
    for (bool started = false, busy = true; busy;) {
      const bool spread_out = !started;                            // at the start, a unit waits until it is one step behind the one before
      busy = false, started = true;
      for (int u = 0; u < used; u++) {
        const int at = step[u];
        if (at < 0) continue;
        busy = true;
        if (spread_out && u > 0 && step[u - 1] >= 0 && step[u - 1] < at + 2) {
          started = false;
          continue;
        }
        wait(u, at / 3, at % 3);
        for (int i = 0; i <= units_[u].two; i++) {
          Chunk& c = chunks_[u * 2 + i];
          host(c, at / 3, at % 3, states, remember);
        }
        const bool done = at == last_step(u);
        if (!done) {
          step[u] = at + 1;
          launch(u, (at + 1) / 3, (at + 1) % 3);
        }
        for (int i = 0; i <= units_[u].two; i++) {                 // while the NPU works: the next step does not write what this reads
          Chunk& c = chunks_[u * 2 + i];
          check(c, at / 3, at % 3, c.position + c.count == end, attend);
          if (at % 3 == 2) keep(at / 3, c.residual(), c.position, c.skip, c.count);
        }
        if (done) load(u);
      }
    }
    packed_ = end;
    failed_ = false;
  }

 private:
  static constexpr bool needed(int step) { return kConvolutions > 0 || (step != kConvolution && step != kOutput); }
  static int kind(const Layer& l, int step) {
    return step == 0 ? (l.attention ? kQueries : kConvolution) : step == 1 ? (l.attention ? kAttention : kOutput) : kFeedForward;
  }
  // argument: 0 weights, 1 inputs, 2 keys and values, 3 results
  xrt::bo buffer(size_t bytes, int argument) { return xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(3 + argument)); }
  xrt::bo code(const std::vector<uint32_t>& words) {
    xrt::bo b(device_, words.size() * 4, xrt::bo::flags::cacheable, kernel_.group_id(1));
    std::memcpy(b.map<char*>(), words.data(), words.size() * 4);
    b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return b;
  }
  // Set the distance of the heads, and find the lengths of the keys: they change with every run.
  void find_marks(int two) {
    auto& words = words_[two][kAttention];
    int heads = 0;
    for (size_t i = 0; i < words.size(); i++) {
      for (uint32_t h = 1; h < kKv; h++)
        if (words[i] == h * kHeadMark + kPieceBytes) {
          words[i] = static_cast<uint32_t>(h * places_.head + kPieceBytes);
          heads++;
          break;
        }
      for (int c = 0; c <= two; c++)
        if (words[i] == kLengthMark[c]) lengths_[two][c].push_back(i);
    }
    bool ok = heads == (kKv - 1) * kPairs / 2 / kKv * 2 * (two + 1);    // a descriptor and its address
    for (int c = 0; c <= two; c++) ok = ok && lengths_[two][c].size() == kPairs / 2;
    require(ok, std::string("the instruction stream does not match prefill.h: ") + steps[kAttention].name);
  }
  // The plans of pairs 0 to 7 are for one chunk, those of pairs 8 to 15 for two chunks: a pair then computes the rows of two pairs for its chunk.
  static Plan plan(int op, int passes, int blocks, int pair) {
    const bool two = pair >= kPairs / 2;
    return {op, op != kPlanAttention && two ? passes * 2 : passes, blocks, 0, 0, 0, !two};
  }
  void prepare_unit(int u) {
    Unit& unit = units_[u];
    for (int two = 0; two < 2; two++) unit.attention_code[two] = code(words_[two][kAttention]);
    for (int i = 0; i < kSteps; i++) {
      if (!needed(i)) continue;
      const Step& s = steps[i];
      const size_t bytes = size_t(kPairs) * s.pieces * kPieceBytes;
      unit.in[i] = buffer(bytes * 2, 1);
      unit.out[i] = buffer(s.bytes * 2, 3);
      for (int c = 0; c < 2; c++) {
        Chunk& chunk = chunks_[u * 2 + c];
        chunk.in[i] = unit.in[i].map<uint8_t*>() + c * bytes;
        chunk.out[i] = unit.out[i].map<uint8_t*>() + c * s.bytes;
        for (int pair = 0; pair < kPairs; pair++) {
          *reinterpret_cast<Plan*>(chunk.in[i] + size_t(pair) * s.pieces * kPieceBytes) = plan(s.op, s.passes, kGroups, pair);
          if (s.second) *reinterpret_cast<Plan*>(chunk.out[i] + size_t(pair) * s.plan_stride() * kPieceBytes) = plan(kPlanRows, kPasses, s.second, pair);
        }
      }
      unit.in[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      unit.out[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      for (int two = 0; two < 2; two++) {
        xrt::run run(kernel_);
        run.set_arg(0, 3u);
        run.set_arg(1, i == kAttention ? unit.attention_code[two] : code_[two][i]);
        run.set_arg(2, static_cast<uint32_t>(words_[two][i].size()));
        run.set_arg(4, unit.in[i]);
        run.set_arg(5, unit.in[i]);                                // only the attention reads this argument
        run.set_arg(6, unit.out[i]);
        unit.run[two][i] = run;
      }
    }
  }
  // Wait for all runs, also after an error.
  void settle() {
    for (auto& unit : units_)
      try {
        if (unit.running) unit.running->wait(std::chrono::milliseconds(2000));
      } catch (...) {
      }
  }

  // ---------------------------------------------------------------- weights
  // [pair][pass][512 columns][256 columns][2] pieces of 32 rows. One list of rows: a pass has 1,024 rows. Two lists: 512 rows of each one.
  void pack(std::vector<const Rows*> lists, int passes, int blocks, const std::vector<int>& columns, uint8_t* out) const {
    const int total = kPairs * passes * blocks * 4;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < total; i++) {
      const int g = i % 2, half = i / 2 % 2, block = i / 4 % blocks, pass = i / 4 / blocks % passes, pair = i / 4 / blocks / passes;
      const bool two = lists.size() == 2;
      pack_columns(*lists[two ? g : 0], two ? size_t(pass) * 512 + pair * 32 : size_t(pass) * 1024 + pair * 64 + g * 32, &columns[block * 16 + half * 8],
                   out + size_t(i) * kPieceBytes);
    }
  }
  xrt::bo pack(std::vector<const Rows*> lists, int passes, int blocks, const std::vector<int>& columns) {
    xrt::bo b = buffer(size_t(kPairs) * passes * blocks * 4 * kPieceBytes, 0);
    pack(lists, passes, blocks, columns, b.map<uint8_t*>());
    b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return b;
  }
  static void pack_columns(const Rows& rows, size_t first, const int* columns, uint8_t* out) {
    alignas(64) ColumnPiece piece{};
    for (int r = 0; r < kRows && first + r < rows.size(); r++)
      for (int b = 0; b < 8; b++) {
        const uint8_t* src = rows[first + r] + size_t(columns[b]) * 18;
        piece.scale[r / 16][b][r / 8 % 2][r % 8] = brain(half(src));
        for (int i = 0; i < 32; i++) {
          const int q = (i < 16 ? src[2 + i] & 15 : src[2 + i - 16] >> 4) ^ 8;
          piece.value[r / 16][b * 4 + i / 8][r / 8 % 2][i % 8][r % 8 / 2] |= static_cast<uint8_t>(q << (r % 2 * 4));
        }
      }
    std::memcpy(out, &piece, kPieceBytes);
  }

  // ---------------------------------------------------------------- numbers
  // Two rows of 8 floats as bfp16: the exponent of the largest one, then 8 mantissas.
  // Returns what is left of them.
  static __m512 put(uint8_t* p, __m512 v) {
    const __m512i size = _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7fffffff));
    __m512i top = _mm512_max_epi32(size, _mm512_shuffle_epi32(size, _MM_PERM_BADC));
    top = _mm512_max_epi32(top, _mm512_shuffle_epi32(top, _MM_PERM_CDAB));
    top = _mm512_max_epi32(top, _mm512_shuffle_i32x4(top, top, _MM_SHUFFLE(2, 3, 0, 1)));
    const __m512i e = _mm512_max_epi32(_mm512_srli_epi32(top, 23), _mm512_set1_epi32(7));  // so that a step is a normal number
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), e), 23));
    const __m512i n = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, scale)), _mm512_set1_epi32(127));
    const __m128i q = _mm512_cvtepi32_epi8(n);
    p[0] = static_cast<uint8_t>(_mm512_cvtsi512_si32(e));
    p[9] = static_cast<uint8_t>(_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(e, 2)));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 1), q);
    _mm_storeh_pi(reinterpret_cast<__m64*>(p + 10), _mm_castsi128_ps(q));
    return _mm512_fnmadd_ps(_mm512_cvtepi32_ps(n), _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(6)), 23)), v);
  }
  static void flush(const void* p, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 64) _mm_clflushopt(static_cast<const char*>(p) + i);
  }
  static __m512 wide(const uint8_t* p) {                       // 16 bfloat16 numbers
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(p))), 16));
  }
  static __m512 twice(const float* p) { return _mm512_broadcast_f32x8(_mm256_loadu_ps(p)); }
  static __m512 inverse_rms(__m512 squares) {                  // of two tokens
    const float a = _mm512_mask_reduce_add_ps(0x00ff, squares), b = _mm512_mask_reduce_add_ps(0xff00, squares);
    return _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(1.f / std::sqrt(a / kDim + kEps)), _mm512_set1_ps(1.f / std::sqrt(b / kDim + kEps)));
  }
  // The results of a product for 16 tokens (one of 8) and 8 rows: two tiles of bfloat16, 128 bytes each.
  static const uint8_t* rows_at(const uint8_t* rows, int passes, int sixteen, int r8) {
    const int pass = r8 >> 7, pair = r8 >> 3 & 15, g = r8 >> 2 & 1, core = sixteen >> 2, s = sixteen & 3;
    return rows + (size_t(pair) * passes * 8 + pass * 8 + (g * 2 + (s >> 1)) * 2 + core) * kResultBytes + (s & 1) * 1024 + (r8 & 3) * 256;
  }
  // The same place in the x of a product: a tile of bfp16, the one of the next 8 tokens is 4 tiles behind it.
  static uint8_t* x_at(uint8_t* in, int sixteen, int c8, int pieces = kGroups + 1) {
    const int block = c8 >> 6, pair = c8 >> 2 & 15, core = sixteen >> 2, s = sixteen & 3;
    return in + size_t(pair * pieces + 1 + block) * kPieceBytes + (core * 2 + (s >> 1)) * (4 * 4 * kTile) + ((s & 1) * 8 + (c8 & 3)) * kTile;
  }

  // ---------------------------------------------------------------- the host between two steps
  template <class E, class A> void begin(Chunk& s, E embed, A angles) {
    const float* norm = layers_[0].norm.data();
    uint8_t* const x = s.in[kind(layers_[0], 0)];
#pragma omp parallel for schedule(static)
    for (int i = 0; i < 8; i++) {
      alignas(64) float rows[16][kDim];
      for (int t = 0; t < 16; t++) {
        const int at = i * 16 + t;
        embed(s.tokens[std::clamp(at - s.skip, 0, s.count - s.skip - 1)], rows[t]);
        s.angles[at] = angles(s.position + at);
      }
      float* h = s.residual() + size_t(i) * 2 * kEights * 64;
      for (int z = 0; z < 2; z++)
        for (int r = 0; r < kEights; r++)
          for (int t = 0; t < 8; t++) std::memcpy(h + (z * kEights + r) * 64 + t * 8, rows[z * 8 + t] + r * 8, 32);
      normal(h, norm, x, i);
    }
  }
  // x = normal(h) of 16 tokens
  static void normal(const float* h, const float* norm, uint8_t* x, int sixteen) {
    __m512 sum[2][4];
    for (auto& a : sum) for (auto& b : a) b = _mm512_setzero_ps();
    for (int z = 0; z < 2; z++)
      for (int r = 0; r < kEights; r++)
        for (int q = 0; q < 4; q++) {
          const __m512 v = _mm512_load_ps(h + (z * kEights + r) * 64 + q * 16);
          sum[z][q] = _mm512_fmadd_ps(v, v, sum[z][q]);
        }
    write(h, norm, x, sixteen, sum);
  }
  static void write(const float* h, const float* norm, uint8_t* x, int sixteen, __m512 (&sum)[2][4]) {
    for (auto& a : sum) for (auto& b : a) b = inverse_rms(b);
    for (int r = 0; r < kEights; r++) {
      const __m512 w = twice(norm + r * 8);
      uint8_t* to = x_at(x, sixteen, r);
      for (int z = 0; z < 2; z++)
        for (int q = 0; q < 4; q++) put(to + z * 4 * kTile + q * 18, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(h + (z * kEights + r) * 64 + q * 16), sum[z][q]), w));
      if (r % 4 == 3) flush(to - 3 * kTile, 8 * kTile);
    }
  }
  // The sums of 32 inputs of the last product, for 16 tokens: the inputs for the offsets of the weights, see kShifts. sums: [4][32 columns][2 tokens][8 times]
  static void shift_inputs(uint8_t* from, int pieces, int sixteen, __m512 (*sums)[kFfn / 32]) {
    for (int i = 0; i < kFfn / 8; i++)
      for (int z = 0; z < 2; z++) flush(x_at(from, sixteen, i, pieces) + z * 4 * kTile, kTile);
    _mm_mfence();
    for (int b = 0; b < kFfn / 32; b++)
      for (int z = 0; z < 2; z++) {
        __m256 sum = _mm256_setzero_ps();                          // of 8 tokens
        for (int i = b * 4; i < b * 4 + 4; i++) {
          const uint8_t* p = x_at(from, sixteen, i, pieces) + z * 4 * kTile;
          alignas(32) int32_t add[8], exponent[8];
          for (int t = 0; t < 8; t++) {
            uint64_t bytes;
            std::memcpy(&bytes, p + t * 9 + 1, 8);
            // Signed bytes as unsigned ones: + 128 each
            add[t] = _mm_cvtsi128_si32(_mm_sad_epu8(_mm_cvtsi64_si128(static_cast<int64_t>(bytes ^ 0x8080808080808080ull)), _mm_setzero_si128())) - 1024;
            exponent[t] = p[t * 9] - 133;
          }
          sum = _mm256_add_ps(sum, _mm256_scalef_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(add))),
                                                    _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(exponent)))));
        }
        for (int q = 0; q < 4; q++) {
          alignas(32) float v[8];
          _mm256_store_ps(v, sum);
          sums[z * 4 + q][b] = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(v[q * 2]), _mm512_set1_ps(v[q * 2 + 1]));
        }
      }
  }
  // h += normal(rows), or rows without a post norm. x = normal(h)
  // offsets: of the weights of this product. Then `gated` has its inputs.
  void add(Chunk& s, const uint8_t* rows, const float* post, const float* norm, uint8_t* x, const std::vector<float>& offsets = {}, uint8_t* gated = nullptr, int pieces = 0) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < 8; i++) {
      float* h = s.residual() + size_t(i) * 2 * kEights * 64;
      __m512 k[2][4], sum[2][4];
      for (auto* a : {&k, &sum}) for (auto& b : *a) for (auto& c : b) c = _mm512_setzero_ps();
      for (int r = 0; r < kEights; r += 4) flush(rows_at(rows, kPasses, i, r), 1024);
      _mm_mfence();
      for (int r = 0; post && r < kEights; r++) {
        const uint8_t* from = rows_at(rows, kPasses, i, r);
        for (int z = 0; z < 2; z++)
          for (int q = 0; q < 4; q++) {
            const __m512 v = wide(from + z * 128 + q * 32);
            k[z][q] = _mm512_fmadd_ps(v, v, k[z][q]);
          }
      }
      for (auto& a : k) for (auto& b : a) b = inverse_rms(b);
      __m512 sums[8][kFfn / 32];
      if (!offsets.empty()) shift_inputs(gated, pieces, i, sums);
      for (int r = 0; r < kEights; r++) {
        __m512 shift[8];
        for (auto& v : shift) v = _mm512_setzero_ps();
        for (int b = 0; !offsets.empty() && b < kFfn / 32; b++) {
          const __m512 o = twice(&offsets[(size_t(r) * (kFfn / 32) + b) * 8]);
          for (int q = 0; q < 8; q++) shift[q] = _mm512_fmadd_ps(o, sums[q][b], shift[q]);
        }
        const uint8_t* from = rows_at(rows, kPasses, i, r);
        const __m512 w = post ? twice(post + r * 8) : _mm512_setzero_ps();
        for (int z = 0; z < 2; z++)
          for (int q = 0; q < 4; q++) {
            float* to = h + (z * kEights + r) * 64 + q * 16;
            const __m512 row = _mm512_add_ps(wide(from + z * 128 + q * 32), shift[z * 4 + q]);
            const __m512 v = post ? _mm512_fmadd_ps(_mm512_mul_ps(row, k[z][q]), w, _mm512_load_ps(to)) : _mm512_add_ps(row, _mm512_load_ps(to));
            _mm512_store_ps(to, v);
            sum[z][q] = _mm512_fmadd_ps(v, v, sum[z][q]);
          }
      }
      write(h, norm, x, i, sum);
    }
  }
  // B, C, x -> C * convolution(B * x)
  void convolve(Chunk& s, const uint8_t* rows, const float* conv, float* states, uint8_t* x) {
#pragma omp parallel for schedule(static, 4)
    for (int r = 0; r < kEights; r++) {
      alignas(64) float z[(kChunk + 16) * 8];                  // token t is at (t + 8) * 8
      if (r % 4 == 0) {
        for (int i = 0; i < 24; i++) flush(rows_at(rows, 3 * kPasses, i / 3, r + i % 3 * kEights), 1024);
        _mm_mfence();
      }
      float* const at = z + 64;
      for (int i = 0; i < 8; i++) {
        const uint8_t *b = rows_at(rows, 3 * kPasses, i, r), *v = rows_at(rows, 3 * kPasses, i, r + 2 * kEights);
        for (int q = 0; q < 8; q++) _mm512_store_ps(at + (i * 8 + q) * 16, _mm512_mul_ps(wide(b + q * 32), wide(v + q * 32)));
      }
      float* state = states + size_t(r) * 48;
      std::memcpy(at + (s.skip - 6) * 8, state, 48 * 4);
      std::memcpy(state, at + (s.count - 6) * 8, 48 * 4);
      __m512 w[kConv];
      for (int j = 0; j < kConv; j++) w[j] = twice(conv + j * kDim + r * 8);
      for (int i = 0; i < 8; i++) {
        const uint8_t* c = rows_at(rows, 3 * kPasses, i, r + kEights);
        uint8_t* to = x_at(x, i, r);
        for (int q = 0; q < 8; q++) {
          const float* from = at + (i * 8 + q) * 16 - 48;
          __m512 y = _mm512_mul_ps(_mm512_loadu_ps(from), w[0]);
          for (int j = 1; j < kConv; j++) y = _mm512_fmadd_ps(_mm512_loadu_ps(from + j * 8), w[j], y);
          put(to + (q / 4 * 4 * 4 + q % 4) * 18, _mm512_mul_ps(y, wide(c + q * 32)));
        }
        if (r % 4 == 3) flush(to - 3 * kTile, 8 * kTile);
      }
    }
  }
  // Queries, keys, values and gates -> the pieces of the attention. The keys and values also go to the memory of the host.
  template <class R> void prepare_attention(Chunk& s, int l, const uint8_t* rows, uint8_t* in, R remember) {
    Layer& layer = layers_[l];
    const int first = s.position / 8, blocks = (s.count + 7) / 8;
    for (int kv = 0; kv < kKv; kv++) clear_values(l, kv, s.position + s.count, (s.position + s.count + 7) / 8 * 8);
    const int early = kFirstApart && s.position == 0 ? 2 : 0;      // all queries need the keys of the first two tokens
    if (early) {
      alignas(64) float y[8][kInputs];
      input_rows(rows, 0, y);
      for (int t = s.skip; t < early; t++) remember(layer, y[t], t, s.angles[t]);
    }
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (int i = 0; i < 16; i++) {
        alignas(64) static thread_local float y[8][kInputs];
        input_rows(rows, i, y);
        const int pass = i >> 3, core = i >> 2 & 1;
        const __m512 scale = _mm512_set1_ps(0.127517432f);     // log2(e) / sqrt(128)
        for (int h = 0; h < kHeads; h++) {
          alignas(64) float q[8][kHead];
          uint8_t* piece = in + (size_t(h) * 7 + 1 + pass * 3) * kPieceBytes;
          for (int t = 0; t < 8; t++) {
            const Angles& a = s.angles[i * 8 + t];
            rms_norm(y[t] + h * kHead, layer.q_norm.data(), kHead, q[t]);
            rotate(q[t], a.cos[layer.sliding], a.sin[layer.sliding]);
            float gate = kGates ? 1.f / (1.f + std::exp(-y[t][kMixed + 2 * kKv * kHead + h])) : 1.f;
            if (kFirstApart) {                                     // the weight of the first token. The second one has the weight 1
              const float* key = &layer.keys[size_t(h / (kHeads / kKv)) * span_ * kHead];
              __m512 sum = _mm512_setzero_ps();
              for (int d = 0; d < kHead; d += 16) sum = _mm512_fmadd_ps(_mm512_loadu_ps(q[t] + d), _mm512_sub_ps(_mm512_loadu_ps(key + d), _mm512_loadu_ps(key + kHead + d)), sum);
              gate = s.position + i * 8 + t ? std::exp2(_mm512_reduce_add_ps(sum) * 0.127517432f) : 1 << 20;  // it sees only itself: any weight is right
              for (int d = 0; d < kHead; d += 16) _mm512_storeu_ps(q[t] + d, _mm512_mul_ps(_mm512_loadu_ps(q[t] + d), _mm512_loadu_ps(&layer.even[d])));
            }
            _mm256_storeu_ps(reinterpret_cast<float*>(piece) + ((i & 7) * 8 + t) * 8, _mm256_set1_ps(gate));
          }
          if (kFirstApart && (i & 7) == 0) {
            const float* value = &layer.values[size_t(h / (kHeads / kKv)) * span_ * kHead];
            for (int d = 0; d < 32; d++) _mm512_store_ps(reinterpret_cast<float*>(piece) + 512 + d * 16, twice(value + d / 2 * 8));
            flush(piece + 2048, 2048);
          }
          uint8_t* to = piece + (1 + core) * kPieceBytes + (i & 3) * 16 * kTile;
          for (int d = 0; d < 16; d++)
            for (int t = 0; t < 8; t += 2) put(to + d * kTile + t * 9, _mm512_mul_ps(pair_of(q[t] + d * 8, q[t + 1] + d * 8), scale));
          flush(to, 16 * kTile), flush(piece + (i & 7) * 256, 256);
        }
        for (int t = 0; t < 8; t++)
          if (i * 8 + t >= std::max(s.skip, early) && i * 8 + t < s.count) remember(layer, y[t], s.position + i * 8 + t, s.angles[i * 8 + t]);
      }
#pragma omp for schedule(static)
      for (int i = 0; i < kKv * blocks; i++) pack_keys(l, i % kKv, first + i / kKv);
#pragma omp for schedule(static)
      for (int i = 0; i < kKv * ((blocks + 3) / 4); i++) flush(key_block(l, i % kKv, first / 4 + i / kKv), kKeyPieces * kPieceBytes);
    }
  }
  // Queries to gates of the tokens 8 i to 8 i + 7, as the NPU has written them
  static void input_rows(const uint8_t* rows, int i, float (*y)[kInputs]) {
    for (int r = 0; r < kInputRows / 8; r++) flush(rows_at(rows, steps[kQueries].passes, i >> 1, r) + (i & 1) * 128, 128);
    _mm_mfence();
    for (int r = 0; r < kInputRows / 8; r++) {
      const uint8_t* from = rows_at(rows, steps[kQueries].passes, i >> 1, r) + (i & 1) * 128;
      for (int q = 0; q < 4; q++) {
        const __m512 v = wide(from + q * 32);
        _mm256_storeu_ps(y[q * 2] + r * 8, _mm512_castps512_ps256(v)), _mm256_storeu_ps(y[q * 2 + 1] + r * 8, _mm512_extractf32x8_ps(v, 1));
      }
    }
  }
  // 8 values of successive positions share an exponent: what an earlier text left behind the end would change the rounding.
  void clear_values(int l, int kv, int from, int to) {
    for (int t = from; t < to; t++) std::fill_n(&layers_[l].values[(size_t(kv) * span_ + t) * kHead], kHead, 0.f);
  }
  uint8_t* key_block(int l, int kv, int block) { return weights_[l].key_data + kv * places_.head + block * places_.block; }
  static __m512 pair_of(const float* a, const float* b) { return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(a)), _mm256_loadu_ps(b), 1); }
  // Keys and values of 8 positions: k [16 of 8 numbers][4 of 8 keys][8 keys][8], v [16 of 8 numbers][4 of 8 keys][8][8 keys]
  void pack_keys(int l, int kv, int eight) {
    const Layer& layer = layers_[l];
    const float *k = &layer.keys[(size_t(kv) * span_ + eight * 8) * kHead], *v = &layer.values[(size_t(kv) * span_ + eight * 8) * kHead];
    alignas(64) float even[8 * kHead], rest[kHead * 8];
    if (kFirstApart) {
      // Minus the key of the second token: that changes no attention, but the scores are smaller. Their rounding is relative to their size.
      const float* second = &layer.keys[(size_t(kv) * span_ + 1) * kHead];
      for (int i = 0; i < 8 * kHead; i += 16)
        _mm512_store_ps(even + i, _mm512_div_ps(_mm512_sub_ps(_mm512_loadu_ps(k + i), _mm512_loadu_ps(second + i % kHead)), _mm512_loadu_ps(&layer.even[i % kHead])));
      k = even;
      if (eight == 0) {
        std::fill_n(even, kHead, 0.f), std::fill_n(rest, kHead, 0.f), std::copy_n(v + kHead, 7 * kHead, rest + kHead);
        v = rest;
      }
    }
    uint8_t* to = key_block(l, kv, eight / 4) + kPieceBytes + eight % 4 * kTile;
    for (int d = 0; d < 16; d++, to += 4 * kTile) {
      for (int t = 0; t < 8; t += 2) {
        put(to - kPieceBytes + t * 9, put(to + t * 9, pair_of(k + t * kHead + d * 8, k + (t + 1) * kHead + d * 8)));
      }
      __m512 a[4], b[4];                                       // rows t and t + 4
      for (int t = 0; t < 4; t++) a[t] = pair_of(v + t * kHead + d * 8, v + (t + 4) * kHead + d * 8);
      b[0] = _mm512_unpacklo_ps(a[0], a[1]), b[1] = _mm512_unpackhi_ps(a[0], a[1]), b[2] = _mm512_unpacklo_ps(a[2], a[3]), b[3] = _mm512_unpackhi_ps(a[2], a[3]);
      const auto low = [](__m512 p, __m512 q) { return _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(p), _mm512_castps_pd(q))); };
      const auto high = [](__m512 p, __m512 q) { return _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(p), _mm512_castps_pd(q))); };
      const __m512 c[4] = {low(b[0], b[2]), high(b[0], b[2]), low(b[1], b[3]), high(b[1], b[3])};   // c[i]: numbers i and i + 4 of rows 0-3, of rows 4-7
      const __m512i one = _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27), two = _mm512_add_epi32(one, _mm512_set1_epi32(4));
      uint8_t* w = to + kPieceBytes;
      for (int i = 0; i < 4; i += 2) {
        const __m512 r = put(w + i * 9, _mm512_permutex2var_ps(c[i], one, c[i + 1])), s = put(w + (i + 4) * 9, _mm512_permutex2var_ps(c[i], two, c[i + 1]));
        if (kKeyPieces == 4) put(w + kPieceBytes + i * 9, r), put(w + kPieceBytes + (i + 4) * 9, s);
      }
    }
  }

  void wait(int u, int l, int step) {
    Unit& unit = units_[u];
    const double start = now();
    const auto state = unit.running->wait(std::chrono::milliseconds(2000));
    require(state == ERT_CMD_STATE_COMPLETED, std::string("NPU run failed: ") + steps[kind(layers_[l], step)].name + " state " + std::to_string(state));
    unit.running = nullptr;
    waited += now() - start;
  }
  // Compare a few results of a step with the CPU: see check.h. The buffers still hold its inputs. Every call takes another token and
  // other rows. last: this is the end of the prompt. Only there, all rows and the attention itself are compared.
  template <class T> void check(Chunk& c, int l, int step, bool last, T attend) {
    const Layer& layer = layers_[l];
    const int k = kind(layer, step), turn = checks_.next() & 0xffff, columns = k == kFeedForward ? kFfn : kDim;
    int t = 0;                                                     // the token
    const auto x_of = [&](uint8_t* from, int columns, int pieces, bool fresh, float* x) {
      const size_t in_tile = t % 8 * 9, tile = t / 8 % 2 * 4 * kTile;
      if (fresh) {                                                 // the NPU has written it
        for (int i = 0; i < columns / 8; i++) _mm_clflushopt(x_at(from, t / 16, i, pieces) + tile + in_tile), _mm_clflushopt(x_at(from, t / 16, i, pieces) + tile + in_tile + 8);
        _mm_mfence();
      }
      for (int i = 0; i < columns / 8; i++) {
        const uint8_t* p = x_at(from, t / 16, i, pieces) + tile + in_tile;
        const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 1))));
        _mm256_storeu_ps(x + i * 8, _mm256_scalef_ps(v, _mm256_set1_ps(p[0] - 133.f)));
      }
    };
    const auto rows_of = [&](int k) {
      return [&, k](size_t i) {
        const uint8_t* p = rows_at(c.out[k] + steps[k].rows_at, steps[k].second ? kPasses : steps[k].passes, t / 16, static_cast<int>(i)) + t / 8 % 2 * 128 + t % 8 * 16;
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(p))), 16));
      };
    };
    alignas(64) float x[kFfn];
    const RowSums& sums = step == 0 ? layer.in_sums : step == 1 ? layer.out_sums : layer.down_sums;
    const int kind = step == 0 ? Checks::kInput : step == 1 ? Checks::kOutput : Checks::kDown;
    RowSums::Errors errors;                                        // of 4 tokens: one sum of wrong numbers can be right by chance
    for (int i = last ? 3 : 0; i >= 0; i--) {                      // x and t are then those of i = 0
      t = i == 0 && last && k == kAttention ? c.count - 1 : c.skip + (turn / 16 + i * 37) % (c.count - c.skip);
      if (k == kAttention) {
        alignas(64) float mixed[kMixed];
        x_of(c.out[k], kMixed, steps[k].plan_stride(), true, mixed);
        for (int h = 0; h < kHeads; h++)
          for (int j = 0; j < 4; j++) std::memcpy(x + h * kHead + j * 32, mixed + (j * kHeads + h) * 32, 128);
      } else {
        x_of(k == kFeedForward ? c.out[k] : c.in[k], columns, k == kFeedForward ? steps[k].plan_stride() : steps[k].pieces, k == kFeedForward, x);
      }
      sums.add_errors(errors, last ? -1 : turn % RowSums::kGroups, x, rows_of(k));
    }
    checks_.note(kind, errors.worst());
    if (k == kFeedForward) {                                       // SiLU(gate) * up for a few channels
      alignas(64) float in[kDim];
      x_of(c.in[k], kDim, steps[k].pieces, false, in);
      double square = 0, worst = 0;
      for (int i = 0; i < kDim; i += 16) square += _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(in + i), _mm512_load_ps(in + i)));
      const double usual = std::sqrt(square);
      for (int p = last ? 0 : turn % 16; p < 16; p += last ? 1 : 16) {   // every pair, or one
        double wrong[kBlocks], size[kBlocks];
        for (int b = 0; b < kBlocks; b++) {
          const int i = b * 16 + p, at = static_cast<int>(sample(i));
          const float gate = product(&layer.samples[size_t(i) * 2 * kDim / 32 * 18], in), up = product(&layer.samples[size_t(i * 2 + 1) * kDim / 32 * 18], in);
          const double want = double(up) * gate / (1 + std::exp(-gate)), have = x[at];
          const double most = 0.05 * (std::abs(gate) + usual * layer.sample_size[i * 2]) * (std::abs(up) + usual * layer.sample_size[i * 2 + 1]);
          float largest = 0;                                       // eight values have one exponent: the smallest step is 1/64 of the largest or less
          for (int j = 0; j < 8; j++) largest = std::max(largest, std::abs(x[at / 8 * 8 + j]));
          const double d = std::max(std::abs(have - want) - largest / 64, 0.0);
          wrong[b] = d * d, size[b] = want * want + have * have + most * most;
        }
        constexpr int kPart = std::min(kBlocks, 8);
        for (int from : {0, kBlocks - kPart}) {                    // half of a pair: enough numbers to tell errors from rounding
          const double e = std::sqrt(std::accumulate(wrong + from, wrong + from + kPart, 0.0) / (std::accumulate(size + from, size + from + kPart, 0.0) + 1e-9));
          worst = std::max(worst, std::isfinite(e) ? e : INFINITY);
        }
      }
      checks_.note(Checks::kGated, worst);
    }
    if (k == kAttention && last) {
      alignas(64) float y[kInputs], want[kMixed];
      const auto rows = rows_of(kQueries);
      for (int i = 0; i < kInputRows / 8; i++) _mm256_storeu_ps(y + i * 8, rows(i));
      const int kv = turn % kKv;
      attend(layer, y, c.position + t, kv, c.angles[t], want);
      double wrong = 0, size = 0, all = 0;
      for (int i = kv * (kMixed / kKv); i < (kv + 1) * (kMixed / kKv); i++) wrong += (double(x[i]) - want[i]) * (double(x[i]) - want[i]), size += double(want[i]) * want[i];
      if (kFirstApart)                                             // heads that look only at the first token return next to nothing
        for (int i = 0; i < kMixed; i++) all += double(x[i]) * x[i] / kKv;
      checks_.note(Checks::kAttended, std::sqrt(wrong / (std::max(size, all) + 1e-9)));
    }
  }
  static float product(const uint8_t* row, const float* x) {       // of a Q4_0 row
    __m512 a = _mm512_setzero_ps();
    for (int b = 0; b < kDim; b += 32, row += 18) {
      alignas(64) float v[32];
      RowSums::unpack4(row, v);
      a = _mm512_fmadd_ps(_mm512_load_ps(v), _mm512_loadu_ps(x + b), _mm512_fmadd_ps(_mm512_load_ps(v + 16), _mm512_loadu_ps(x + b + 16), a));
    }
    return _mm512_reduce_add_ps(a);
  }
  // The work behind a step: prepare the next one.
  template <class R> void host(Chunk& c, int l, int step, std::vector<float>* states, R remember) {
    const Layer& layer = layers_[l];
    const int k = kind(layer, step);
    const uint8_t* rows = c.out[k] + steps[k].rows_at;
    if (step == 0 && layer.attention) prepare_attention(c, l, rows, c.in[kAttention], remember);
    else if (step == 0) convolve(c, rows, layer.conv.data(), states[l].data(), c.in[kOutput]);
    else if (step == 1) add(c, rows, kPostNorms ? layer.post_norm.data() : nullptr, layer.ffn_norm.data(), c.in[kFeedForward]);
    else add(c, rows, kPostNorms ? layer.post_ffn_norm.data() : nullptr, layers_[l + 1].norm.data(), c.in[kind(layers_[l + 1], 0)], layer.offsets, c.out[k], steps[k].plan_stride());
  }
  void launch(int u, int l, int step) {
    Unit& unit = units_[u];
    const Layer& layer = layers_[l];
    const int k = kind(layer, step);
    Weights& w = weights_[l];
    xrt::run& run = unit.run[unit.two][k];
    run.set_arg(3, step == 0 ? w.in : step == 1 ? w.out : w.forward);
    if (k == kAttention) {
      const int first = chunks_[u * 2].position, from = layer.sliding ? std::max(0, first - kWindow) / kChunk * kChunk : 0;  // a buffer starts at a page
      auto* words = unit.attention_code[unit.two].map<uint32_t*>();
      for (int i = 0; i <= unit.two; i++) {
        const Chunk& c = chunks_[u * 2 + i];
        const int pieces = (c.position + c.count + 31 - from) / 32;
        for (size_t at : lengths_[unit.two][i]) words[at] = static_cast<uint32_t>(pieces * kReadBytes / 4);
        for (int pair = 0; pair < kPairs; pair++) {
          auto* plan = reinterpret_cast<Plan*>(c.in[k] + size_t(pair) * steps[k].pieces * kPieceBytes);
          plan->keys = pieces, plan->first = from - c.position, plan->window = layer.sliding ? kWindow : 0;
          _mm_clflushopt(plan);
        }
      }
      unit.attention_code[unit.two].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      xrt::bo& keys = w.keys_from[from / kChunk];
      const size_t offset = w.key_data - keys_.map<uint8_t*>() + from / 32 * places_.block;
      if (!keys) keys = xrt::bo(keys_, keys_.size() - offset, offset);
      run.set_arg(5, keys);
    }
    _mm_mfence();
    run.start();
    unit.running = &run;
  }

  Checks& checks_;
  xrt::device& device_;
  Layer* layers_;
  int span_, packed_ = 0;                                          // the keys and values before packed_ are ready for the NPU
  int attentions_ = 0;                                             // while the layers are packed
  const KeyPlaces places_;
  xrt::bo keys_;
  bool failed_ = false;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  std::vector<uint32_t> words_[2][kSteps];                         // [one chunk, two chunks]
  std::vector<size_t> lengths_[2][2];                              // places in the words of the attention, for each chunk
  xrt::bo code_[2][kSteps];
  Chunk chunks_[2 * kUnits];
  Unit units_[kUnits];
  Weights weights_[kLayers];
};
