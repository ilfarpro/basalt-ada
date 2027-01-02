// src/kernels/cuda/fitq_dequant.cu - 512-thread FITQ 2.0 original-basis FP16 dequantizer for prompt prefill.
// Modeled on exl3_dequant.cuh: register + warp-shuffle input Hadamard-128, 34,816 B SMEM (2 CTAs/SM),
// FP16 staging with coalesced 16-byte uint4 global stores.
#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kDqT = 512;          // 16 warps, 2 warps per 16-output-row group
constexpr int kDqBatch = 8;        // experts per launch
constexpr int kDqRowGrp = 17;      // 16 output rows + 1 float pad to eliminate bank conflicts
constexpr int kDqColStride = 8 * kDqRowGrp;   // 136 floats per input column
constexpr size_t kDqSmemF = (size_t) 64 * kDqColStride;   // 8,704 floats = 34,816 B
constexpr size_t kDqSmem = kDqSmemF * sizeof(float);
constexpr int kDqHalfRow = 72;     // 64 halfs + 8 half pad (16-byte aligned rows)
constexpr int kDqHalfK = 16 * kDqHalfRow;
static_assert(8 * kDqHalfK * sizeof(__half) <= kDqSmem, "FP16 staging layout must fit in SMEM tile");

struct FitqDqMat {
    const uint32_t* w;
    const float* s_row;
    const uint32_t* sign_in;
    const uint32_t* sign_out;
    const float* unit_ptr;   // device pointer (read in kernel; never dereferenced on host)
    uint16_t* dst;
    int n_in;
    int n_out;
    int row_mul;
    int row_add;
};

struct FitqDqArgs {
    FitqDqMat m[2 * kDqBatch];
};

template <int N>
__device__ __forceinline__ void dq_bfly(float* v) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1) {
#pragma unroll
        for (int m = 0; m < N; ++m) {
            if (!(m & h)) {
                const float a = v[m], c = v[m + h];
                v[m] = a + c;
                v[m + h] = a - c;
            }
        }
    }
}

// One CTA decodes and unrotates one 128x128 block: W = diag(s_out) H_128 diag(s_row * unit) Q H_128 diag(s_in).
// Grid: (n_in / 128, n_out / 128, n_mats), 512 threads, 2 CTAs/SM.
// 2 CTAs/SM (REG:64 cap) is essential for throughput: 1 CTA/SM drops 4080S from ~420-480 to ~300-345 GB/s
// and 5060 Ti from ~225-238 to ~155-160 GB/s.
template <int CodeIdx>
__global__ void __launch_bounds__(kDqT, 2) fitq_dequant_f16_kernel(FitqDqArgs args) {
    using T = fitq_dev::FitqTraits<CodeIdx>;
    using LaneDec = std::conditional_t<(CodeIdx < 5), fitq_dev::FitqLoLane<CodeIdx>, fitq_dev::FitqV4Lane<CodeIdx>>;

    __shared__ float sm[kDqSmemF];
    const FitqDqMat& M = args.m[blockIdx.z];
    const int kb = (int) blockIdx.x;
    const int nb = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int n8 = warp >> 1;
    const int b = warp & 1;
    const int g = lane >> 2;
    const int p = lane & 3;
    float v[8][4];
    {
        const int kt_n = M.n_in / 16;
        const LaneDec dec(lane);
        const size_t band_base = (size_t) (8 * nb + n8) * (size_t) kt_n;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t* tp = M.w + (band_base + (size_t) (8 * kb + kt)) * (size_t) T::W;
            const uint32_t pk = b ? dec.template decode_tile_half<1>(tp, lane)
                                  : dec.template decode_tile_half<0>(tp, lane);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[kt][e] = (float) ((pk >> (8 * e)) & 0xFFu) - T::centre;
            }
        }
    }

    // Input Hadamard-128 stages 1 & 2 within each thread's 4 contiguous columns.
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const float a0 = v[kt][0] + v[kt][1], a1 = v[kt][0] - v[kt][1];
        const float a2 = v[kt][2] + v[kt][3], a3 = v[kt][2] - v[kt][3];
        v[kt][0] = a0 + a2;
        v[kt][1] = a1 + a3;
        v[kt][2] = a0 - a2;
        v[kt][3] = a1 - a3;
    }
    // Input stages 4 & 8 across the 4 lanes p=0..3 of the same output row.
#pragma unroll
    for (int bit = 1; bit < 4; bit <<= 1) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float x = v[kt][e];
                const float o = __shfl_xor_sync(0xFFFFFFFFu, x, bit);
                v[kt][e] = (p & bit) ? (o - x) : (x + o);
            }
        }
    }
    // Input stages 16, 32, 64 across the 8 tiles in registers.
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (!(m & h)) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float a = v[m][e], c = v[m + h][e];
                    v[m][e] = a + c;
                    v[m + h][e] = a - c;
                }
            }
        }
    }

    const int c0 = kb * 128;
    const int r0 = nb * 128;
    const float sr = __ldg(M.s_row + r0 + 16 * n8 + 8 * b + g) * __ldg(M.unit_ptr) * 0.0078125f;
    const int wrow = n8 * kDqRowGrp + 8 * b + g;
    const bool vec = (((uintptr_t) M.dst & 15u) == 0) && ((M.n_in & 127) == 0);
    __half* __restrict__ sh = (__half*) sm;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int kl = 0; kl < 4; ++kl) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c = 16 * kl + 4 * p + e;
                sm[c * kDqColStride + wrow] = v[4 * h + kl][e] * sr;
            }
        }
        __syncthreads();

        const int cr = warp * 4 + (lane >> 3);
        const int kr = lane & 7;
        const int rbase = r0 + 16 * kr;
        const float* cp = sm + cr * kDqColStride + kr * kDqRowGrp;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) x[r] = cp[r];
        dq_bfly<16>(x);
#pragma unroll
        for (int bit = 1; bit < 8; bit <<= 1) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const float o = __shfl_xor_sync(0xFFFFFFFFu, x[r], bit);
                x[r] = (kr & bit) ? (o - x[r]) : (x[r] + o);
            }
        }
        const float sc = M.sign_in ? fitq_dev::sign_mul_dev(M.sign_in, c0 + 64 * h + cr) : 1.0f;
        const uint32_t so_bits = M.sign_out ? __ldg(M.sign_out + (rbase >> 5)) : 0u;
        const int so_sh = rbase & 31;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float so = ((so_bits >> (so_sh + r)) & 1u) ? -sc : sc;
            x[r] *= so;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int rp = (r + 2 * kr) & 15;
            sh[kr * kDqHalfK + rp * kDqHalfRow + cr] = __float2half_rn(x[r]);
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int R = 4 * (warp + 16 * it) + (lane >> 3);
            const int k = R >> 4;
            const int r = R & 15;
            const int q = lane & 7;
            const int rp = (r + 2 * k) & 15;
            const size_t roff = (size_t) ((r0 + R) * M.row_mul + M.row_add) * (size_t) M.n_in;
            const int col = c0 + 64 * h + 8 * q;
            const uint4 val = *(const uint4*) (sh + k * kDqHalfK + rp * kDqHalfRow + 8 * q);
            if (vec) {
                *(uint4*) (M.dst + roff + col) = val;
            } else {
                const __half* vp = (const __half*) &val;
                __half* dp = (__half*) (M.dst + roff + col);
#pragma unroll
                for (int e = 0; e < 8; ++e) dp[e] = vp[e];
            }
        }
        if (h == 0) __syncthreads();
    }
}

void launch_dequant(int type, dim3 grid, const FitqDqArgs& a, cudaStream_t s) {
    const int idx = type - cpu::kFitqTypeBase;
    switch (idx) {
#define CASE_DQ(I) case I: fitq_dequant_f16_kernel<I><<<grid, kDqT, 0, s>>>(a); break;
        CASE_DQ(0)  CASE_DQ(1)  CASE_DQ(2)  CASE_DQ(3)  CASE_DQ(4)
        CASE_DQ(5)  CASE_DQ(6)  CASE_DQ(7)  CASE_DQ(8)  CASE_DQ(9)
        CASE_DQ(10) CASE_DQ(11) CASE_DQ(12) CASE_DQ(13) CASE_DQ(14)
#undef CASE_DQ
        default:
            basalt::log::error("basalt", "fitq_dequant_f16: unsupported type %d", type);
            std::exit(1);
    }
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void fitq_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    fitq_dequant_gu_f16_multi(L, &blob, &dst, 1, stream);
}

void fitq_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t vec_off = L.bytes - cpu::fitq_expert_tail_bytes(ne, nf);
    const size_t gu_sr_off = 0;
    const size_t dn_sr_off = gu_sr_off + cpu::fitq_align16((size_t) (2 * nf) * 4u);
    const size_t gu_si_off = dn_sr_off + cpu::fitq_align16((size_t) ne * 4u);
    const size_t gu_so_off = gu_si_off + cpu::fitq_sign_bytes(ne);
    const size_t dn_si_off = gu_so_off + cpu::fitq_sign_bytes(2 * nf);
    const size_t dn_so_off = dn_si_off + cpu::fitq_sign_bytes(nf);
    const size_t units_off = dn_so_off + cpu::fitq_sign_bytes(ne);
    cudaStream_t s = (cudaStream_t) stream;
    for (int base = 0; base < n; base += kDqBatch) {
        const int cur = std::min(kDqBatch, n - base);
        FitqDqArgs a{};
        for (int i = 0; i < cur; ++i) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blobs[base + i]);
            const uint8_t* tail = b + vec_off;
            const float* gu_sr = reinterpret_cast<const float*>(tail + gu_sr_off);
            const uint32_t* gu_si = reinterpret_cast<const uint32_t*>(tail + gu_si_off);
            const uint32_t* gu_so = reinterpret_cast<const uint32_t*>(tail + gu_so_off);
            const float* unit_gu = reinterpret_cast<const float*>(tail + units_off);
            for (int mat = 0; mat < 2; ++mat) {   // row 2r = gate r, row 2r + 1 = up r
                FitqDqMat& M = a.m[2 * i + mat];
                M.w = reinterpret_cast<const uint32_t*>(b + (mat ? L.up_off : 0));
                M.s_row = mat ? (gu_sr + nf) : gu_sr;
                M.sign_in = gu_si;
                M.sign_out = mat ? (gu_so + (nf / 32)) : gu_so;
                M.unit_ptr = unit_gu;
                M.dst = dst[base + i];
                M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
            }
        }
        const dim3 grid((unsigned) (ne / 128), (unsigned) (nf / 128), (unsigned) (2 * cur));
        launch_dequant(L.gu_type, grid, a, s);
    }
    check_cuda("fitq_dequant_gu_f16_multi");
}

void fitq_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    fitq_dequant_down_f16_multi(L, &blob, &dst, 1, stream);
}

void fitq_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t vec_off = L.bytes - cpu::fitq_expert_tail_bytes(ne, nf);
    const size_t dn_sr_off = cpu::fitq_align16((size_t) (2 * nf) * 4u);
    const size_t gu_si_off = dn_sr_off + cpu::fitq_align16((size_t) ne * 4u);
    const size_t gu_so_off = gu_si_off + cpu::fitq_sign_bytes(ne);
    const size_t dn_si_off = gu_so_off + cpu::fitq_sign_bytes(2 * nf);
    const size_t dn_so_off = dn_si_off + cpu::fitq_sign_bytes(nf);
    const size_t units_off = dn_so_off + cpu::fitq_sign_bytes(ne);
    cudaStream_t s = (cudaStream_t) stream;
    for (int base = 0; base < n; base += kDqBatch) {
        const int cur = std::min(kDqBatch, n - base);
        FitqDqArgs a{};
        for (int i = 0; i < cur; ++i) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blobs[base + i]);
            const uint8_t* tail = b + vec_off;
            FitqDqMat& M = a.m[i];
            M.w = reinterpret_cast<const uint32_t*>(b + L.down_off);
            M.s_row = reinterpret_cast<const float*>(tail + dn_sr_off);
            M.sign_in = reinterpret_cast<const uint32_t*>(tail + dn_si_off);
            M.sign_out = reinterpret_cast<const uint32_t*>(tail + dn_so_off);
            M.unit_ptr = reinterpret_cast<const float*>(tail + units_off) + 1;
            M.dst = dst[base + i];
            M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
        }
        const dim3 grid((unsigned) (nf / 128), (unsigned) (ne / 128), (unsigned) cur);
        launch_dequant(L.d_type, grid, a, s);
    }
    check_cuda("fitq_dequant_down_f16_multi");
}

}  // namespace basalt::kernels
