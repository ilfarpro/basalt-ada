// src/kernels/cpu/kq_avx2.cpp - AVX-2 multi-token dot products for K-quant (Q2_K..Q6_K), Q5_0, Q5_1, and Q8_0 expert
// rows (kq_avx2_rows.inc), the BF16 router lookahead dot, and runtime dispatch to the AVX-VNNI build of the same rows.
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#define BASALT_KQ_VNNI 0
#define BASALT_KQ_EXPORT(name) name##_base
#include "kq_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool kq256_supported(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0;
}

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0) return;
    // each row is read once per chunk of up to kKqMaxT tokens: the router streams once per prediction
    for (int t0 = 0; t0 < nt; t0 += kKqMaxT) {
        const int m = nt - t0 < kKqMaxT ? nt - t0 : kKqMaxT;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 acc[kKqMaxT];
            for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                for (int t = 0; t < m; ++t)
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c), acc[t]);
            }
            for (int t = 0; t < m; ++t) {
                float s = hsum_float_8(acc[t]);
                for (int cc = c; cc < cols; ++cc) {
                    const uint32_t bits = (uint32_t) wr[cc] << 16;
                    float wf; std::memcpy(&wf, &bits, sizeof wf);
                    s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                }
                out[(size_t) (t0 + t) * (size_t) rows + r] = s;
            }
        }
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kTile = 64;
    float ub[kKqMaxT][kTile];
    for (int t0 = 0; t0 < nt; t0 += kKqMaxT) {
        const int m = nt - t0 < kKqMaxT ? nt - t0 : kKqMaxT;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kKqMaxT];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            kq256_rows(type, blob, gu_row, n, act + t0, m, ff + t0, a, b);
            kq256_rows(type, blob + up_off + (size_t) a * gu_row, gu_row, n, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) kq256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else kq256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
