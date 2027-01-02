// src/kernels/cuda/fitq_dense_tiled.cuh - Native sm_89 block-tiled INT8 MMA prefill GEMM for FITQ 2.0 dense & plain8.
// Uses cp.async double-buffered SMEM tiling (XOR-swizzled) + ldmatrix.m8n8.x4 + mma.sync.m16n8k32.s32.s8.s8.s32,
// with coalesced float4 output epilogue through reused sm_B.
// Preserves exact per-128-K-block FP32 epilogue order for bitwise parity with fitq_band_ws_warp.
#pragma once

#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace basalt::kernels::fitq_dev {

struct EmptyLane {
    __device__ __forceinline__ explicit EmptyLane(int) {}
};

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    if (valid) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(s), "l"(gmem_ptr));
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

enum class TiledMode { Fq, Plain8, PreSignedS8 };

// Decodes a FITQ 2.0 weight matrix once into signed INT8 [total_bands*16][n_in] for reuse across all BN CTAs.
// Grid: (n_in / 128, (total_bands + 3) / 4), 128 threads (1 warp per 16-row band).
template <int CodeIdx>
__global__ void __launch_bounds__(128, 4) fitq_decode_s8_kernel(const uint32_t* __restrict__ w,
                                                                 int8_t* __restrict__ dst,
                                                                 int n_in, int total_bands) {
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (threadIdx.x >> 5);
    const int band = (int) blockIdx.y * 4 + warp;
    if (band >= total_bands) return;
    const int lane = (int) (threadIdx.x & 31);
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blk = (int) blockIdx.x;
    const int kblk = blk * kHad;
    const int kt_n = n_in / 16;

    const FitqV4Lane<CodeIdx> v4(lane);
    const FitqLoLane<CodeIdx> lo(lane);
    const uint32_t* w_band = w + (size_t) band * (size_t) kt_n * (size_t) T::W;
    const int r0 = band * 16 + gid;
    const int r1 = r0 + 8;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kt0 = blk * 8 + p * 2;
        uint32_t af[4];
        if constexpr (CodeIdx >= 5) {
            v4.decode_pair(w_band + (size_t) kt0 * (size_t) T::W, lane, af);
        } else {
            lo.decode_pair(w_band + (size_t) kt0 * (size_t) T::W, lane, af);
        }
        const int c0 = kblk + p * 32 + tid * 4;
        const int c1 = c0 + 16;
        *reinterpret_cast<uint32_t*>(dst + (size_t) r0 * (size_t) n_in + c0) = af[0];
        *reinterpret_cast<uint32_t*>(dst + (size_t) r1 * (size_t) n_in + c0) = af[1];
        *reinterpret_cast<uint32_t*>(dst + (size_t) r0 * (size_t) n_in + c1) = af[2];
        *reinterpret_cast<uint32_t*>(dst + (size_t) r1 * (size_t) n_in + c1) = af[3];
    }
}

template <int CodeIdx, TiledMode Mode, int BN, int WarpN>
__device__ __forceinline__ void fitq_dense_tiled_stage(FitqDenseRowsArgs a) {
    // CTA tile: BM=64 (4 bands of 16 rows), BN in {64, 128}, BK=128 (8 kt16 tiles = 4 k32 MMA steps).
    // Warp layout: 2 warps in M (each handles WM_T=2 m16 bands = 32 rows) x WarpN warps in N (each handles WN_T=4 n8 = 32 tok).
    constexpr bool IsFq = (Mode == TiledMode::Fq);
    constexpr bool IsPlain8 = (Mode == TiledMode::Plain8);
    constexpr bool IsS8 = (Mode == TiledMode::PreSignedS8);
    constexpr int kBM = 64;
    constexpr int kBKVec = 8;   // 128 int8 bytes / 16 bytes per uint4
    constexpr int kWM = 2;
    constexpr int kWN = 4;
    constexpr int kWarps = 2 * WarpN;
    constexpr int kThreads = kWarps * 32;
    const float c_eff = IsPlain8 ? 0.0f : (IsS8 ? a.c_eff : FitqTraits<CodeIdx>::c_eff);
    constexpr int kW = IsFq ? FitqTraits<CodeIdx>::W : 0;

    static_assert(BN == WarpN * 32, "BN must equal WarpN * 32");

    __shared__ __align__(16) uint4 sm_A[2][kBM * kBKVec];
    __shared__ __align__(16) uint4 sm_B[2][BN * kBKVec];

    const int tx = (int) threadIdx.x;
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int wm = warp / WarpN;   // 0..1
    const int wn = warp % WarpN;   // 0..WarpN-1
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int bands_per_group = a.n_out / 16;
    const int m_blocks_per_group = (bands_per_group + 3) / 4;
    const int m_blk_global = (int) blockIdx.x;
    const int grp = m_blk_global / m_blocks_per_group;
    if (grp >= a.n_groups) return;
    const int m_blk_in_g = m_blk_global % m_blocks_per_group;
    const int band0 = grp * bands_per_group + m_blk_in_g * 4;
    const int band_in_g0 = m_blk_in_g * 4;
    const int t_base = (int) blockIdx.y * BN;
    if (t_base >= a.T) return;

    const int n_blocks = a.n_in / kHad;
    const int n_sc_blocks = a.act_stride_k / kHad;
    const int8_t* a_base = a.act.a + (size_t) grp * (size_t) a.n_in;
    const float* sc_base = a.act.scale + (size_t) (grp * a.n_in / kHad);
    const int32_t* sa_base = a.act.sum_a + (size_t) (grp * a.n_in / kHad);

    const uint32_t* w_band0 = (!IsFq) ? nullptr
                                      : (reinterpret_cast<const uint32_t*>(a.w) +
                                         (size_t) band0 * (size_t) (a.n_in / 16) * (size_t) kW);
    const uint8_t* p8_row0 = (!IsFq) ? (a.w + (size_t) band0 * 16u * (size_t) a.n_in) : nullptr;
    const size_t band_stride_w = (!IsFq) ? 0 : (size_t) (a.n_in / 16) * (size_t) kW;

    using V4Type = std::conditional_t<IsFq && CodeIdx >= 5, FitqV4Lane<CodeIdx>, EmptyLane>;
    using LoType = std::conditional_t<IsFq && CodeIdx < 5, FitqLoLane<CodeIdx>, EmptyLane>;
    const V4Type v4(lane);
    const LoType lo(lane);

    constexpr int kBLoads = (BN * kBKVec) / kThreads;
    constexpr int kALoads = (kBM * kBKVec) / kThreads;

    auto issue_load_B = [&](int stage, int blk) {
        const int kblk = blk * kHad;
#pragma unroll
        for (int i = 0; i < kBLoads; ++i) {
            const int idx = tx + i * kThreads;
            const int row = idx >> 3;          // 0..BN-1
            const int vec = idx & 7;           // 0..7
            const int tok = t_base + row;
            const bool ok = (tok < a.T);
            const uint4* gptr = ok ? reinterpret_cast<const uint4*>(a_base + (size_t) tok * (size_t) a.act_stride_k + kblk) + vec
                                   : reinterpret_cast<const uint4*>(a_base);
            cp_async_cg_16_z(&sm_B[stage][row * kBKVec + (vec ^ (row & 7))], gptr, ok);
        }
    };

    auto issue_load_A_plain8 = [&](int stage, int blk) {
        const int kblk = blk * kHad;
#pragma unroll
        for (int i = 0; i < kALoads; ++i) {
            const int idx = tx + i * kThreads;
            const int row = idx >> 3;          // 0..63
            const int vec = idx & 7;           // 0..7
            const bool ok = (band_in_g0 * 16 + row < a.n_out);
            const uint4* gptr = ok ? reinterpret_cast<const uint4*>(p8_row0 + (size_t) row * (size_t) a.n_in + kblk) + vec
                                   : reinterpret_cast<const uint4*>(p8_row0);
            cp_async_cg_16_z(&sm_A[stage][row * kBKVec + (vec ^ (row & 7))], gptr, ok);
        }
    };

    auto decode_A_fq = [&](int stage, int blk) {
        if constexpr (IsFq) {
            uint32_t* sm_u32 = reinterpret_cast<uint32_t*>(sm_A[stage]);
#pragma unroll
            for (int pair = warp; pair < 16; pair += kWarps) {
                const int bm_local = pair >> 2;   // 0..3
                const int p = pair & 3;           // 0..3
                uint32_t af[4] = {0u, 0u, 0u, 0u};
                if (band_in_g0 + bm_local < bands_per_group) {
                    const int kt0 = blk * 8 + p * 2;
                    const uint32_t* wptr = w_band0 + (size_t) bm_local * band_stride_w + (size_t) kt0 * (size_t) kW;
                    if constexpr (CodeIdx >= 5) {
                        v4.decode_pair(wptr, lane, af);
                    } else {
                        lo.decode_pair(wptr, lane, af);
                    }
                }
                const int r0 = bm_local * 16 + gid;
                const int r1 = r0 + 8;
                const int v0 = 2 * p;
                const int v1 = v0 + 1;
                const int sw0 = v0 ^ (r0 & 7);
                const int sw1 = v1 ^ (r0 & 7);
                sm_u32[(r0 * kBKVec + sw0) * 4 + tid] = af[0];
                sm_u32[(r1 * kBKVec + sw0) * 4 + tid] = af[1];
                sm_u32[(r0 * kBKVec + sw1) * 4 + tid] = af[2];
                sm_u32[(r1 * kBKVec + sw1) * 4 + tid] = af[3];
            }
        }
    };

    float acc[kWM][kWN][4];
#pragma unroll
    for (int m = 0; m < kWM; ++m)
#pragma unroll
        for (int n = 0; n < kWN; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int ld_a_row = lane & 15;
    const int ld_a_koff = lane >> 4;
    const int ld_b_row = (lane & 7) + ((lane >> 4) << 3);
    const int ld_b_koff = (lane >> 3) & 1;

    // Prologue: prefetch stage 0, wait, and barrier so stage 0 is fully visible to every warp.
    if (n_blocks > 0) {
        issue_load_B(0, 0);
        if constexpr (!IsFq) issue_load_A_plain8(0, 0);
        cp_async_commit();
        if constexpr (IsFq) decode_A_fq(0, 0);
        cp_async_wait_group<0>();
        __syncthreads();
    }

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        // Safe: the barrier at the end of blk-1 guarantees every warp finished reading nxt.
        if (blk + 1 < n_blocks) {
            issue_load_B(nxt, blk + 1);
            if constexpr (!IsFq) issue_load_A_plain8(nxt, blk + 1);
            cp_async_commit();
        }

        int32_t isum[kWM][kWN][4];
#pragma unroll
        for (int m = 0; m < kWM; ++m)
#pragma unroll
            for (int n = 0; n < kWN; ++n)
                isum[m][n][0] = isum[m][n][1] = isum[m][n][2] = isum[m][n][3] = 0;

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t af[kWM][4];
#pragma unroll
            for (int m = 0; m < kWM; ++m) {
                const int r = (wm * 2 + m) * 16 + ld_a_row;
                const int kv = (p * 2 + ld_a_koff) ^ (r & 7);
                ldmatrix_x4(af[m], &sm_A[cur][r * kBKVec + kv]);
                if constexpr (IsPlain8) {
                    af[m][0] ^= 0x80808080u;
                    af[m][1] ^= 0x80808080u;
                    af[m][2] ^= 0x80808080u;
                    af[m][3] ^= 0x80808080u;
                }
            }
            // Split n into two halves (2 n8-tiles per ldmatrix.x4) to overlap ldmatrix with MMA and cut live bf regs.
#pragma unroll
            for (int nh = 0; nh < kWN; nh += 2) {
                const int r = wn * 32 + nh * 8 + ld_b_row;
                const int kv = (p * 2 + ld_b_koff) ^ (r & 7);
                uint32_t bf[4];
                ldmatrix_x4(bf, &sm_B[cur][r * kBKVec + kv]);
#pragma unroll
                for (int m = 0; m < kWM; ++m) {
                    mma_s8_m16n8k32(isum[m][nh + 0], af[m], bf[0], bf[1]);
                    mma_s8_m16n8k32(isum[m][nh + 1], af[m], bf[2], bf[3]);
                }
            }
        }

        if constexpr (IsFq) {
            if (blk + 1 < n_blocks) decode_A_fq(nxt, blk + 1);
        }

        // Exact per-128-K-block epilogue order matching fitq_band_ws_warp.
#pragma unroll
        for (int n = 0; n < kWN; ++n) {
            const int tok0 = t_base + wn * 32 + n * 8 + tid * 2 + 0;
            const int tok1 = tok0 + 1;
            const bool c0 = (tok0 < a.T);
            const bool c1 = (tok1 < a.T);
            const float s0 = c0 ? __ldg(sc_base + (size_t) tok0 * (size_t) n_sc_blocks + blk) : 0.0f;
            const float s1 = c1 ? __ldg(sc_base + (size_t) tok1 * (size_t) n_sc_blocks + blk) : 0.0f;
            const float sa0 = (c0 && c_eff != 0.0f)
                                  ? (-c_eff * (float) __ldg(sa_base + (size_t) tok0 * (size_t) n_sc_blocks + blk))
                                  : 0.0f;
            const float sa1 = (c1 && c_eff != 0.0f)
                                  ? (-c_eff * (float) __ldg(sa_base + (size_t) tok1 * (size_t) n_sc_blocks + blk))
                                  : 0.0f;
#pragma unroll
            for (int m = 0; m < kWM; ++m) {
                acc[m][n][0] = fmaf((float) isum[m][n][0] + sa0, s0, acc[m][n][0]);
                acc[m][n][1] = fmaf((float) isum[m][n][1] + sa1, s1, acc[m][n][1]);
                acc[m][n][2] = fmaf((float) isum[m][n][2] + sa0, s0, acc[m][n][2]);
                acc[m][n][3] = fmaf((float) isum[m][n][3] + sa1, s1, acc[m][n][3]);
            }
        }

        if (blk + 1 < n_blocks) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    // Coalesced float4 output epilogue through reused sm_B.
    // sm_B holds 2*BN*128 bytes: 32,768 B for BN=128 (64-tok chunks: 64*68*4 = 17,408 B)
    // and 16,384 B for BN=64 (32-tok chunks: 32*68*4 = 8,704 B).
    constexpr int kOutTok = (BN == 128) ? 64 : 32;
    constexpr int kOutStride = 68;   // 64 floats + 4 float pad (16-byte aligned, bank-conflict free)
    constexpr int kOutChunks = BN / kOutTok;
    constexpr int kOutWarpPerChunk = kOutTok / 32;   // 2 for BN=128, 1 for BN=64
    constexpr int kOutVecs = (kOutTok * 16) / kThreads;
    static_assert((size_t) kOutTok * kOutStride * sizeof(float) <= sizeof(sm_B), "sm_out must fit in sm_B");

    const int ld_y = a.n_groups * a.n_out;
    const float unit = IsPlain8 ? 1.0f : a.unit;
    float sc_r0[kWM], sc_r1[kWM];
#pragma unroll
    for (int m = 0; m < kWM; ++m) {
        const int bm_local = wm * 2 + m;
        if (band_in_g0 + bm_local < bands_per_group) {
            sc_r0[m] = __ldg(a.s_row + (band0 + bm_local) * 16 + gid) * unit;
            sc_r1[m] = __ldg(a.s_row + (band0 + bm_local) * 16 + gid + 8) * unit;
        } else {
            sc_r0[m] = 0.0f;
            sc_r1[m] = 0.0f;
        }
    }

    float* sm_out = reinterpret_cast<float*>(sm_B);
    __syncthreads();

#pragma unroll
    for (int ch = 0; ch < kOutChunks; ++ch) {
        if (wn / kOutWarpPerChunk == ch) {
            const int tn_local = (wn % kOutWarpPerChunk) * 32;
#pragma unroll
            for (int m = 0; m < kWM; ++m) {
                const int r0 = (wm * 2 + m) * 16 + gid;
                const int r1 = r0 + 8;
#pragma unroll
                for (int n = 0; n < kWN; ++n) {
                    const int t0 = tn_local + n * 8 + tid * 2;
                    const int t1 = t0 + 1;
                    sm_out[t0 * kOutStride + r0] = sc_r0[m] * acc[m][n][0];
                    sm_out[t1 * kOutStride + r0] = sc_r0[m] * acc[m][n][1];
                    sm_out[t0 * kOutStride + r1] = sc_r1[m] * acc[m][n][2];
                    sm_out[t1 * kOutStride + r1] = sc_r1[m] * acc[m][n][3];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < kOutVecs; ++i) {
            const int idx = tx + i * kThreads;
            const int t_local = idx >> 4;   // 0..kOutTok-1
            const int r4 = idx & 15;        // 0..15 (float4 index along M)
            const int tok = t_base + ch * kOutTok + t_local;
            if (tok < a.T && band_in_g0 * 16 + r4 * 4 < a.n_out) {
                const float4 v = *reinterpret_cast<const float4*>(&sm_out[t_local * kOutStride + r4 * 4]);
                *reinterpret_cast<float4*>(a.y + (size_t) tok * (size_t) ld_y + grp * a.n_out + band_in_g0 * 16 + r4 * 4) = v;
            }
        }
        if (ch + 1 < kOutChunks) __syncthreads();
    }
}

}  // namespace basalt::kernels::fitq_dev
