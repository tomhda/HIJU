// What the engines share: GGUF files, vector helpers, the values of the weights. Include the layout of the model first.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr int kRows = 32, kLanes = 16;       // kLanes: floats in a vector
constexpr size_t kRow6 = kDim / 256 * 210;  // bytes of kDim values as Q6_K

double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
// Names of files are UTF-8. The functions of Windows and XRT that take a char* expect the code page of the system.
std::filesystem::path file_path(const std::string& name) { return std::filesystem::path(reinterpret_cast<const char8_t*>(name.c_str())); }
std::vector<char> read_file(const std::string& name) {
  std::ifstream in(file_path(name), std::ios::binary | std::ios::ate);
  require(in.good(), "cannot open " + name);
  std::vector<char> data(static_cast<size_t>(in.tellg()));
  in.seekg(0);
  in.read(data.data(), data.size());
  require(in.good(), "cannot read " + name);
  return data;
}

// ---------------------------------------------------------------- GGUF
struct Tensor {
  std::vector<uint64_t> shape;  // shape[0] is the row length
  uint32_t type = 0;            // 0 F32, 2 Q4_0, 3 Q4_1, 8 Q8_0, 13 Q5_K, 14 Q6_K
  const uint8_t* data = nullptr;
};

class Gguf {
 public:
  explicit Gguf(const std::string& path, const std::string& architecture = kArchitecture) {
    const HANDLE file = CreateFileW(file_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    require(file != INVALID_HANDLE_VALUE, "cannot open " + path);
    LARGE_INTEGER size;
    GetFileSizeEx(file, &size);
    end_ = size.QuadPart;
    const HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (map) view_.reset(static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0)));
    if (map) CloseHandle(map);  // the view keeps the file open
    CloseHandle(file);
    base_ = view_.get();
    require(base_ != nullptr, "cannot map " + path);
    require(get<uint32_t>() == 0x46554747 && get<uint32_t>() == 3, "not a GGUF v3 file");
    const auto tensors = get<uint64_t>(), pairs = get<uint64_t>();
    for (uint64_t i = 0; i < pairs; i++) {
      const auto key = text();
      const auto type = get<uint32_t>();
      if (key == "general.architecture") require(type == 8 && text() == architecture, "not a model for " + architecture);
      else skip(type);
    }
    std::vector<std::pair<Tensor*, uint64_t>> offsets;
    for (uint64_t i = 0; i < tensors; i++) {
      Tensor& t = tensors_[text()];
      t.shape.resize(get<uint32_t>());
      for (auto& d : t.shape) d = get<uint64_t>();
      while (t.shape.size() > 1 && t.shape.back() == 1) t.shape.pop_back();  // some files list four dimensions
      t.type = get<uint32_t>();
      offsets.emplace_back(&t, get<uint64_t>());
    }
    const uint64_t start = (at_ + 31) / 32 * 32;
    for (auto& [t, offset] : offsets) {
      require(start < end_ && offset < end_ - start, "truncated GGUF");
      t->data = base_ + start + offset;
    }
  }
  const Tensor& at(const std::string& name, uint32_t type, std::vector<uint64_t> shape) const {
    const auto it = tensors_.find(name);
    require(it != tensors_.end(), "missing tensor " + name);
    const Tensor& t = it->second;
    require(t.type == type && t.shape == shape, "unexpected type or shape: " + name);
    uint64_t bytes = type == 0 ? 4 : type == 2 ? 18 : type == 3 ? 20 : type == 8 ? 34 : type == 13 ? 176 : 210;  // of a value, of 32 values or of 256 values
    for (auto d : shape) bytes *= d;
    require(bytes / (type == 0 ? 1 : type >= 13 ? 256 : 32) <= uint64_t(base_ + end_ - t.data), "truncated GGUF: " + name);
    return t;
  }
  bool has(const std::string& name, uint32_t type) const {
    const auto it = tensors_.find(name);
    return it != tensors_.end() && it->second.type == type;
  }
  std::vector<float> floats(const std::string& name, std::vector<uint64_t> shape) const {
    const auto& t = at(name, 0, shape);
    size_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> out(n);
    std::memcpy(out.data(), t.data, n * 4);
    return out;
  }

 private:
  template <class T> T get() {
    require(at_ + sizeof(T) <= end_, "truncated GGUF");
    T v;
    std::memcpy(&v, base_ + at_, sizeof(T));
    at_ += sizeof(T);
    return v;
  }
  std::string text() {
    const auto n = get<uint64_t>();
    require(n <= end_ - at_, "truncated GGUF");
    std::string s(reinterpret_cast<const char*>(base_ + at_), n);
    at_ += n;
    return s;
  }
  void skip(uint32_t type) {
    static const int width[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) text();
    else if (type == 9) {
      const auto inner = get<uint32_t>();
      const auto n = get<uint64_t>();
      for (uint64_t i = 0; i < n; i++) skip(inner);
    } else {
      require(type < 13, "unknown GGUF value type");
      at_ += width[type];
    }
  }
  struct Unmap {
    void operator()(const uint8_t* p) const { UnmapViewOfFile(p); }
  };
  std::unique_ptr<const uint8_t, Unmap> view_;
  const uint8_t* base_ = nullptr;
  uint64_t at_ = 0, end_ = 0;
  std::unordered_map<std::string, Tensor> tensors_;
};

float half(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
uint16_t brain(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// ---------------------------------------------------------------- vector helpers
__m512 exp16(__m512 x) {
  x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.f)), _mm512_set1_ps(-87.f));
  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
  __m512 p = _mm512_set1_ps(1.f / 720);
  for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, n);
}
void rms_norm(const float* x, const float* weight, int n, float* y) {
  __m512 s = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    s = _mm512_fmadd_ps(v, v, s);
  }
  const __m512 k = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(s) / n + kEps));
  for (int i = 0; i < n; i += 16)
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), k), _mm512_loadu_ps(weight + i)));
}
// ---------------------------------------------------------------- weights
using Rows = std::vector<const uint8_t*>;  // one pointer per Q4_0 row

void unpack6(const uint8_t* p, int8_t* q) {  // 256 values of a Q6_K block
  for (int j = 0; j < 2; j++)
    for (int l = 0; l < 32; l++) {
      const uint8_t a = p[j * 64 + l], b = p[j * 64 + l + 32], h = p[128 + j * 32 + l];
      int8_t* o = q + j * 128 + l;
      o[0] = ((a & 15) | (h & 3) << 4) - 32;
      o[32] = ((b & 15) | (h >> 2 & 3) << 4) - 32;
      o[64] = ((a >> 4) | (h >> 4 & 3) << 4) - 32;
      o[96] = ((b >> 4) | (h >> 6 & 3) << 4) - 32;
    }
}
void row6(const uint8_t* p, float* y) {
  int8_t q[256];
  for (int b = 0; b < kDim / 256; b++, p += 210) {
    unpack6(p, q);
    for (int i = 0; i < 256; i++) y[b * 256 + i] = half(p + 208) * static_cast<int8_t>(p[192 + i / 16]) * q[i];
  }
}

float dot6(const uint8_t* p, const float* x) {  // a row of the output layer times x
  const __m512i low = _mm512_set1_epi8(15), two = _mm512_set1_epi8(48), middle = _mm512_set1_epi8(32);
  __m512 y = _mm512_setzero_ps();
  for (int b = 0; b < kDim / 256; b++, p += 210) {
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < 2; j++) {
      const __m512i a = _mm512_loadu_si512(p + j * 64);
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + j * 32));
      const __m512i high = _mm512_inserti64x4(_mm512_castsi256_si512(h), _mm256_srli_epi16(h, 2), 1);
      const __m512i q[2] = {_mm512_or_si512(_mm512_and_si512(a, low), _mm512_and_si512(_mm512_slli_epi16(high, 4), two)),
                            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(a, 4), low), _mm512_and_si512(high, two))};
      for (int k = 0; k < 2; k++) {
        alignas(64) int8_t v[64];
        _mm512_store_si512(v, _mm512_sub_epi8(q[k], middle));
        for (int i = 0; i < 4; i++, x += 16) {
          const __m512 value = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(v + i * 16))));
          sum = _mm512_fmadd_ps(_mm512_mul_ps(value, _mm512_loadu_ps(x)), _mm512_set1_ps(static_cast<int8_t>(p[192 + j * 8 + k * 4 + i])), sum);
        }
      }
    }
    y = _mm512_fmadd_ps(sum, _mm512_set1_ps(half(p + 208)), y);
  }
  return _mm512_reduce_add_ps(y);
}
// 64 values as (level - 1.5) * scale with levels from 0 to 3. The root mean square is about the best scale for normally distributed values.
float coarse(const float* v, uint8_t* level) {
  __m512 sum = _mm512_setzero_ps();
  for (int i = 0; i < 64; i += 16) sum = _mm512_fmadd_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(v + i), sum);
  const float scale = std::sqrt(_mm512_reduce_add_ps(sum) / 64);
  const __m512 k = _mm512_set1_ps(scale > 0 ? 1.f / scale : 0.f), low = _mm512_setzero_ps(), high = _mm512_set1_ps(3.f), two = _mm512_set1_ps(2.f);
  for (int i = 0; i < 64; i += 16) {
    const __m512 q = _mm512_roundscale_ps(_mm512_fmadd_ps(_mm512_loadu_ps(v + i), k, two), _MM_FROUND_TO_NEG_INF);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(level + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(q, low), high))));
  }
  return scale;
}
// 64 rows x 512 columns with 2 bits: 8 blocks of 64 bfloat16 scales and 64 columns. A byte holds the rows r, r + 32, r + 1 and r + 33.
void pack2(const float* rows, uint8_t* out) {
  alignas(64) uint8_t chunk[kChunkBytes], level[64][64];
  for (int b = 0; b < 8; b++) {
    uint8_t *scales = chunk + b * 1152, *q = scales + 128;
    for (int r = 0; r < 64; r++) {
      const uint16_t scale = brain(coarse(rows + r * kDim + b * 64, level[r]) / 4);
      std::memcpy(scales + r * 2, &scale, 2);
    }
    for (int r = 0; r < 32; r += 2)
      for (int i = 0; i < 64; i++) q[i * 16 + r / 2] = level[r][i] | level[r + 32][i] << 2 | level[r + 1][i] << 4 | level[r + 33][i] << 6;
  }
  std::memcpy(out, chunk, kChunkBytes);
}
}  // namespace
