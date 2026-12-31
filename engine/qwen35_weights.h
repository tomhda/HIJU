// Qwen3.5-4B: the values of the GGUF file in the formats of the NPU programs
#pragma once

// Values of a block of 256 in Q5_K
void block5(const uint8_t* p, float* y) {
  const float d = half(p), low = half(p + 2);
  uint32_t u[4];
  std::memcpy(u, p + 4, 12);
  u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
  const uint32_t aux = u[1] & 0x3f3f3f3f;
  u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
  u[2] = aux, u[0] &= 0x3f3f3f3f;
  const auto *scales = reinterpret_cast<const uint8_t*>(u), *mins = reinterpret_cast<const uint8_t*>(u + 2), *high = p + 16, *q = p + 48;
  for (int b = 0; b < 8; b++)
    for (int i = 0; i < 32; i++) {
      const int v = (q[b / 2 * 32 + i] >> (b & 1) * 4 & 15) + (high[i] >> b & 1) * 16;
      *y++ = d * scales[b] * v - low * mins[b];
    }
}
// The values of a Q5_K, Q4_1 or Q8_0 matrix
std::vector<float> values(const Tensor& t) {
  const size_t columns = t.shape[0], rows = t.shape[1];
  std::vector<float> y(columns * rows);
#pragma omp parallel for schedule(static)
  for (int r = 0; r < static_cast<int>(rows); r++) {
    float* to = &y[r * columns];
    if (t.type == 13)
      for (size_t b = 0; b < columns / 256; b++) block5(t.data + (r * (columns / 256) + b) * 176, to + b * 256);
    else
      for (size_t b = 0; b < columns / 32; b++, to += 32) {
        if (t.type == 3) {
          const uint8_t* p = t.data + (r * (columns / 32) + b) * 20;
          for (int i = 0; i < 16; i++) to[i] = half(p) * (p[4 + i] & 15) + half(p + 2), to[i + 16] = half(p) * (p[4 + i] >> 4) + half(p + 2);
        } else {
          require(t.type == 8, "a type without values()");
          const uint8_t* p = t.data + (r * (columns / 32) + b) * 34;
          for (int i = 0; i < 32; i++) to[i] = half(p) * static_cast<int8_t>(p[2 + i]);
        }
      }
  }
  return y;
}
struct Packed { uint16_t scale[kRows]; uint8_t value[kRows][32]; };  // a block of 32 columns
void put_block(const Packed& p, uint8_t* to) {
  std::memcpy(to, p.scale, 64);
  for (int i = 0; i < 32; i++)
    for (int r = 0; r < kRows; r += 2) to[64 + i * 16 + r / 2] = p.value[r][i] | p.value[r + 1][i] << 4;
}
// A chunk of the decoder, 32 rows x 512 columns, of a Q4_0 matrix. row(r): the data of a row, column(b): which block of 32 columns comes at place b
template <class R, class C> void pack(R row, C column, uint8_t* out) {
  for (int b = 0; b < 16; b++) {
    Packed p;
    for (int r = 0; r < kRows; r++) {
      const uint8_t* from = row(r) + column(b) * 18;
      p.scale[r] = brain(half(from));
      for (int i = 0; i < 16; i++) p.value[r][i] = from[2 + i] & 15, p.value[r][i + 16] = from[2 + i] >> 4;
    }
    put_block(p, out + b * 576);
  }
}
// The same for float values as a sum of matrices with 4 bits. Each one has 1/16 of the scale of the one before it. row(r) may be null
template <class R, class C> void pack_part(R row, C column, int part, uint8_t* out) {
  for (int b = 0; b < 16; b++) {
    Packed p;
    for (int r = 0; r < kRows; r++) {
      const float* from = row(r);
      if (!from) {
        p.scale[r] = 0, std::memset(p.value[r], 8, 32);
        continue;
      }
      float rest[32], most = 0;
      for (int i = 0; i < 32; i++) rest[i] = from[column(b) * 32 + i], most = std::max(most, std::abs(rest[i]));
      uint16_t scale = brain(most / 7.4f);
      for (int k = 0; k <= part; k++) {
        const uint32_t bits = uint32_t(scale) << 16;
        float s;
        std::memcpy(&s, &bits, 4);
        for (int i = 0; i < 32; i++) {
          const float q = s > 0 ? std::clamp(std::nearbyint(rest[i] / s), -8.f, 7.f) : 0.f;
          rest[i] -= q * s, p.value[r][i] = static_cast<uint8_t>(q + 8);
        }
        p.scale[r] = scale;
        scale = brain(s / 16);
      }
    }
    put_block(p, out + b * 576);
  }
}
// Float values as a sum of two matrices with 4 bits. For every 32 values, the best of some pairs of factors
template <class R, class C> void pack_two(R row, C column, uint8_t* first, uint8_t* second) {
  const auto rounded = [](float v) { const uint32_t bits = uint32_t(brain(v)) << 16; float y; std::memcpy(&y, &bits, 4); return y; };
  const __m512 lowest = _mm512_set1_ps(-8), highest = _mm512_set1_ps(7);
  const auto level = [&](__m512 v, __m512 k) { return _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(v, k), 8), lowest), highest); };
  for (int b = 0; b < 16; b++) {
    Packed p[2];
    for (int r = 0; r < kRows; r++) {
      const float* from = row(r) + column(b) * 32;
      const __m512 v[2] = {_mm512_loadu_ps(from), _mm512_loadu_ps(from + 16)};
      const float most = std::max(_mm512_reduce_max_ps(_mm512_abs_ps(v[0])), _mm512_reduce_max_ps(_mm512_abs_ps(v[1])));
      p[0].scale[r] = p[1].scale[r] = 0, std::memset(p[0].value[r], 8, 32), std::memset(p[1].value[r], 8, 32);
      if (most < 1e-20f) continue;
      float best = INFINITY, factor[2] = {};
      for (int i = 0; i < 15; i++) {
        const float s = rounded(most / (7.f + .1f * i));
        __m512 rest[2];
        for (int h = 0; h < 2; h++) rest[h] = _mm512_fnmadd_ps(level(v[h], _mm512_set1_ps(1 / s)), _mm512_set1_ps(s), v[h]);
        const float left = std::max(_mm512_reduce_max_ps(_mm512_abs_ps(rest[0])), _mm512_reduce_max_ps(_mm512_abs_ps(rest[1])));
        for (float top : {0.f, 6.5f, 7.f, 7.4f, 7.8f, 8.f}) {
          const float t = top == 0 ? s / 16 : rounded(left / top);
          if (t < 1e-30f) continue;
          __m512 e = _mm512_setzero_ps();
          for (int h = 0; h < 2; h++) {
            const __m512 d = _mm512_fnmadd_ps(level(rest[h], _mm512_set1_ps(1 / t)), _mm512_set1_ps(t), rest[h]);
            e = _mm512_fmadd_ps(d, d, e);
          }
          const float error = _mm512_reduce_add_ps(e);
          if (error < best) best = error, factor[0] = s, factor[1] = t;
        }
      }
      __m512 rest[2] = {v[0], v[1]};
      for (int k = 0; k < 2; k++) {
        p[k].scale[r] = brain(factor[k]);
        for (int h = 0; h < 2; h++) {
          const __m512 q = level(rest[h], _mm512_set1_ps(1 / factor[k]));
          rest[h] = _mm512_fnmadd_ps(q, _mm512_set1_ps(factor[k]), rest[h]);
          _mm_storeu_si128(reinterpret_cast<__m128i*>(p[k].value[r] + h * 16), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_add_ps(q, _mm512_set1_ps(8)))));
        }
      }
    }
    put_block(p[0], first + b * 576), put_block(p[1], second + b * 576);
  }
}
// Two rows of 8 floats as bfp16: the exponent of the largest one, then 8 mantissas. Returns what is left of them.
__m512 put(uint8_t* p, __m512 v) {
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
