// The vision tower on the NPU: its buffers, which vision.py fills, and its runs. The pictures go in as bytes, the results of the merger come out as floats.
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <immintrin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace {
constexpr int kTimeout = 4000;                                     // ms for a run. A layer takes about 7
thread_local std::string error;

std::vector<char> read(const char* name) {                         // the name is UTF-8
  std::ifstream in(std::filesystem::path(reinterpret_cast<const char8_t*>(name)), std::ios::binary);
  std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
  if (data.empty()) throw std::runtime_error(std::string("cannot read ") + name);
  return data;
}

struct Tower {
  xrt::device device{0};
  xrt::hw_context context;
  xrt::kernel kernel;
  std::vector<xrt::bo> data, code;                                 // data: the arrays B and C of npu/vision/passes.py, then the weights of the runs
  std::vector<uint32_t> words;                                     // of the instructions

  Tower(const char* xclbin, size_t b, size_t c) {
    const xrt::xclbin bin(read(xclbin));
    context = xrt::hw_context(device, device.register_xclbin(bin)), kernel = xrt::kernel(context, bin.get_kernels().at(0).get_name());
    add(b, 4), add(c, 5);
  }
  int add(size_t bytes, int argument) {
    data.emplace_back(device, bytes, xrt::bo::flags::host_only, kernel.group_id(argument));
    std::memset(data.back().map<void*>(), 0, bytes);
    return int(data.size()) - 1;
  }
  int load(const char* name) {
    const auto bytes = read(name);
    code.emplace_back(device, bytes.size(), xrt::bo::flags::cacheable, kernel.group_id(1)), words.push_back(uint32_t(bytes.size() / 4));
    std::memcpy(code.back().map<void*>(), bytes.data(), bytes.size()), code.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return int(code.size()) - 1;
  }
  // Runs one after the other, each with its instructions and weights. Returns the ms
  double run(const int* instructions, const int* weights, int count) {
    std::vector<xrt::run> runs;
    for (int i = 0; i < count; i++) {
      auto& r = runs.emplace_back(kernel);
      r.set_arg(0, 3u), r.set_arg(1, code.at(instructions[i])), r.set_arg(2, words.at(instructions[i])), r.set_arg(3, data.at(weights[i])), r.set_arg(4, data[0]), r.set_arg(5, data[1]);
    }
    const auto from = std::chrono::steady_clock::now();
    for (auto& r : runs) r.start();
    for (int i = 0; i < count; i++) {
      const auto state = runs[i].wait(std::chrono::milliseconds(kTimeout));
      if (state != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("NPU run failed: vision " + std::to_string(i) + " state " + std::to_string(state));
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
  }
};
template <class F> auto guard(F f, decltype(f()) failed) -> decltype(f()) {
  try { return f(); } catch (const std::exception& e) { error = e.what(); return failed; }
}
}  // namespace

#define API extern "C" __declspec(dllexport)
API const char* vision_error() { return error.c_str(); }
API void* vision_open(const char* xclbin, size_t b, size_t c) { return guard([&]() -> void* { return new Tower(xclbin, b, c); }, nullptr); }
API void vision_close(void* t) { delete static_cast<Tower*>(t); }
API void* vision_data(void* t, int i) { return guard([&] { return static_cast<Tower*>(t)->data.at(i).map<void*>(); }, nullptr); }
API int vision_add(void* t, size_t bytes) { return guard([&] { return static_cast<Tower*>(t)->add(bytes, 3); }, -1); }
API int vision_load(void* t, const char* name) { return guard([&] { return static_cast<Tower*>(t)->load(name); }, -1); }
API int vision_sync(void* t, int i, int back) { return guard([&] { return static_cast<Tower*>(t)->data.at(i).sync(back ? XCL_BO_SYNC_BO_FROM_DEVICE : XCL_BO_SYNC_BO_TO_DEVICE), 0; }, -1); }
API double vision_run(void* t, const int* instructions, const int* weights, int count) { return guard([&] { return static_cast<Tower*>(t)->run(instructions, weights, count); }, -1.0); }

// A picture -> the numbers of its patches, (byte - 128) / 128, in bfp16: [unit][128 of 8 numbers][16 patches][9]. width: patches. order: of the patches, -1: none
API void vision_patches(uint8_t* to, const uint8_t* image, int width, const int* order, int units) {
  const int line = width * 48;
  for (int p = 0; p < units * 16; p++) {
    alignas(64) uint8_t v[1024] = {};                              // [3 colors][16 rows][16], 256 zeros
    if (const int o = order[p]; o >= 0) {
      const int token = o / 4, y = token / (width / 2) * 2 + o % 4 / 2, x = token % (width / 2) * 2 + o % 2;
      const uint8_t* from = image + size_t(y) * 16 * line + x * 48;
      for (int r = 0; r < 16; r++, from += line)
        for (int i = 0; i < 16; i++) for (int c = 0; c < 3; c++) v[c * 256 + r * 16 + i] = from[i * 3 + c] ^ 128;
    }
    uint8_t* at = to + size_t(p / 16) * 18432 + p % 16 * 9;
    for (int k = 0; k < 128; k++, at += 144) at[0] = 126, std::memcpy(at + 1, v + k * 8, 8);
  }
}
// The results of the merger, three arrays in bfloat16: [8 columns][unit][16 of 8 numbers][2 of 8 tokens][8 tokens][8 numbers] -> [token][2,560]
API void vision_rows(const uint16_t* const* arrays, int units, int tokens, float* to) {
  for (int a = 0; a < 3; a++)
    for (int c = 0; c < (a == 2 ? 4 : 8); c++)
      for (int u = 0; u < units; u++) {
        const uint16_t* from = arrays[a] + (size_t(c) * units + u) * 2048;
        for (int k = 0; k < 16; k++)
          for (int h = 0; h < 2; h++, from += 64)
            for (int i = 0, t = u * 16 + h * 8; i < 8 && t < tokens; i++, t++)
              _mm256_storeu_ps(to + size_t(t) * 2560 + a * 1024 + c * 128 + k * 8,
                               _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from + i * 8))), 16)));
      }
}
