// src/kernels/cuda/exl3_band_pair.cuh - fused band-pair cp.async.cg multi-rate PAIR1 kernel for exl3_kernels.cu.
// Processes contiguous even/odd band pairs (2k, 2k+1) in one block, streams 16-byte chunks into warp-private SMEM
// with a 2-stage cp.async.cg pipeline, overlaps activation loads with cp.async wait, and reuses transformed
// activations 2x across both bands for NARROW (nc <= 4) and 1-pass WIDE (nc = 5..8) paths.
#pragma once

#include "exl3_rows.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// 2-stage cp.async.cg band-pair inner loop (NARROW: nc <= 4, all 21 PAIR1 rates via KIND=1/2).
// Preloads h[0..3] before cp_async_wait to overlap activation latency with weight streaming.
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_narrow(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg band-pair inner loop (WIDE: nc = 5..8, 1-pass for all 21 PAIR1 rates via KIND=1/2).
// Preloads h[0..3] and l[0..3] before cp_async_wait and stashes band-1 running sums rh1/rl1 in part0/part1.
template<int KIND>
__device__ __forceinline__ void band_pair_cpasync_wide(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
        }
        auto issue_half = [&](int stage, int hidx) {
            const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = (uint4*) wsmem[stage];
            if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
        };
        if (!preloaded_stage0) issue_half(0, 2 * b0);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[stage];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
                    mma16816(dl0, a, l[i].x, l[i].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                    mma16816(dl1, a, l[i].x, l[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(x.inv + inv_off0 + b), s1 = __ldg(x.inv + inv_off1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

template<int NWARP>
__device__ __forceinline__ void band_pair_run_group(
    const uint32_t* __restrict__ tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& xm, float* __restrict__ om, int n_in, int n_out, int pb,
    int e0, int e1, bool more_groups, float (*part)[NWARP][8][16], uint32_t (*wsmem)[2][256],
    int warp, int lane, bool preloaded) {
    for (int e = e0; e < e1; e += 8) {
        const int nc = min(8, e1 - e);
        const bool pre = preloaded && (e == e0);
        if (nc <= 4) {
            if (n <= 42) band_pair_cpasync_narrow<1>(tiles, n, mult, mask0, mask1, b0, b1, xm, (size_t) e, nc, n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            else band_pair_cpasync_narrow<2>(tiles, n, mult, mask0, mask1, b0, b1, xm, (size_t) e, nc, n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
        } else {
            if (n <= 42) band_pair_cpasync_wide<1>(tiles, n, mult, mask0, mask1, b0, b1, xm, (size_t) e, nc, n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            else band_pair_cpasync_wide<2>(tiles, n, mult, mask0, mask1, b0, b1, xm, (size_t) e, nc, n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
        }
        __syncthreads();
        for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
            const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
            float v = part[s2][0][c][o16];
#pragma unroll
            for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
            om[(size_t) (e + c) * n_out + 32 * pb + o] = v;
        }
        if (e + 8 < e1 || more_groups) __syncthreads();
    }
}

// Band-pair multi-rate kernel: unrolled 2-stage cp.async.cg into warp-private SMEM, 2x activation reuse,
// 1-pass NARROW (nc <= 4) and WIDE (nc = 5..8) for all 21 PAIR1 rates. Preloads stage 0 ahead of pdl_wait().
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 3 ? 6 : (NWARP == 4 ? 6 : (NWARP == 5 ? 4 : 3)))
exl3_pair_bands_v8_kernel(PairV8Args a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const PairV8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int n0 = bk0.n;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                 (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
            const uint4* src4 = (const uint4*) t0;
            uint4* dst4 = (uint4*) wsmem[warp][0];
            if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
            if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
            cp_async_commit();
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        band_pair_run_group<NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, b0, b1, xm, om, a.n_in, a.n_out, pb,
                                   e0, e1, more_groups, part, wsmem, warp, lane, preloaded && (gi == (int) blockIdx.y));
    }
}

// Device-planned band-pair multi-rate kernel for exl3_expert_grouped_v8_dev (CUDA-graph-compatible).
template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 3 ? 6 : (NWARP == 4 ? 6 : (NWARP == 5 ? 4 : 3)))
exl3_pair_bands_v8_dev_kernel(PairV8DevArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    const int ng0 = *a.n_groups;
    if ((int) blockIdx.y < ng0 && b0 < b1) {
        const int e0 = a.grp_start[blockIdx.y];
        if (e0 < a.grp_start[blockIdx.y + 1]) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3ExpertDesc& d0 = a.descs[ex0];
                const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                const uint4* src4 = (const uint4*) t0;
                uint4* dst4 = (uint4*) wsmem[warp][0];
                if (lane < n0) cp_async_cg_16(dst4 + lane, src4 + lane);
                if (lane + 32 < n0) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
                cp_async_commit();
                preloaded = true;
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        band_pair_run_group<NWARP>(tiles, n, mult, mask0, mask1, b0, b1, xm, om, a.n_in, a.n_out, pb,
                                   e0, e1, more_groups, part, wsmem, warp, lane, preloaded && (g == (int) blockIdx.y));
    }
}

}  // namespace
}  // namespace basalt::kernels
