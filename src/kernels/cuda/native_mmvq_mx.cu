// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 16 weight rows, its 8 warps taking
// the rows' 32-value blocks u = warp + 8 j in turn; each block is two k16 MMAs from zero on exact operands (E4M3 codes
// and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to one of four
// fp32 chains (j mod 4). A warp's chains are added as (c0 + c2) + (c1 + c3), the warps as ((w0 + w4) + (w2 + w6)) +
// ((w1 + w5) + (w3 + w7)). The K order within a block (thread t takes values 4 t .. 4 t + 3 and 16 + 4 t .. 16 + 4 t + 3)
// is the same permutation for the weights and the activations, so each MMA is a plain dot product. An output's sums never
// meet another column's, so a column's bits are the same at any column count and in any pass of columns.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16, kWarps = 8, kThreads = 32 * kWarps;
// 128 words (512 B = 8 q32 blocks) of contiguous BF16 data plus 8 words of padding: 16 B aligned and 0-way bank conflicts.
constexpr int kBf16RowWords = 136;
constexpr int64_t kL2EvictFirstMinBytes = 64ll << 20;

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0;
#endif
}

template <bool EVICT_FIRST>
__device__ __forceinline__ void bf16_cp_async_16(void* smem_ptr, const void* glob_ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    if constexpr (EVICT_FIRST) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(glob_ptr), "l"(policy));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(glob_ptr));
    }
#else
    (void) policy;
    *static_cast<uint4*>(smem_ptr) = __ldg(static_cast<const uint4*>(glob_ptr));
#endif
}

__device__ __forceinline__ void bf16_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void bf16_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template <int CT>
union Bf16Smem {
    uint32_t w[2][kRowsPerBlock][kBf16RowWords];
    float part[8 * CT * kRowsPerBlock * 9];
};

template <int CT, bool GROUPED, bool EVICT_FIRST>
__device__ __forceinline__ void mx_bf16_mmvq_stage(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                   float* __restrict__ Y, int n_in, int n_out, int n_groups,
                                                   int ncols, int bx, int grp, int bz, Bf16Smem<CT>& smem,
                                                   uint32_t (&s_x)[2][8 * CT][8][9]) {
    pdl_launch_dependents();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32, row0 = bx * kRowsPerBlock, col0 = bz * 8 * CT;
    const int n_tiles = (nb + kWarps - 1) / kWarps;
    const int64_t rb = (int64_t) n_in * 2;
    const uint8_t* Wg = GROUPED ? W + (int64_t) grp * n_out * rb : W;
    const uint8_t* w_r0 = Wg + (int64_t) (row0 + 2 * wp) * rb;
    const uint8_t* w_r1 = w_r0 + rb;
    const uint64_t policy = EVICT_FIRST ? l2_evict_first_policy() : 0ull;

    const auto issue_w_tile = [&](int stage, int j) {
        const int u_base = j * kWarps;
        const int rem_u = nb - u_base;
        if (rem_u >= kWarps || lane < rem_u * 4) {
            const int64_t byte_off = (int64_t) u_base * 64 + (int64_t) lane * 16;
            bf16_cp_async_16<EVICT_FIRST>(&smem.w[stage][2 * wp][4 * lane], w_r0 + byte_off, policy);
            bf16_cp_async_16<EVICT_FIRST>(&smem.w[stage][2 * wp + 1][4 * lane], w_r1 + byte_off, policy);
        }
        bf16_cp_commit();
    };

    const auto load_x_tile = [&](int stage, int j) {
        const int u_base = j * kWarps;
        constexpr int kXWords = 8 * CT * 8 * 9;
        for (int idx = tid; idx < kXWords; idx += kThreads) {
            const int w = idx % 9;
            const int q = idx / 9;
            const int ul = q & 7;
            const int cl = q >> 3;
            const int u_load = u_base + ul;
            uint32_t val = 0u;
            if (col0 + cl < ncols && u_load < nb) {
                const int64_t gcol = GROUPED ? (int64_t) (col0 + cl) * n_groups + grp : (int64_t) (col0 + cl);
                val = __ldg(X + gcol * nb * 9 + 9 * u_load + w);
            }
            s_x[stage][cl][ul][w] = val;
        }
    };

    // Preload immutable weights for tile 0 before waiting on dependent launches.
    issue_w_tile(0, 0);
    pdl_wait();
    load_x_tile(0, 0);
    bf16_cp_wait<0>();
    __syncthreads();

    float acc[CT][4][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto step_tile = [&](int j, auto s_tag) {
        constexpr int S = decltype(s_tag)::value;
        constexpr int cur = S & 1;
        constexpr int nxt = cur ^ 1;
        if (j + 1 < n_tiles) {
            issue_w_tile(nxt, j + 1);
            load_x_tile(nxt, j + 1);
        }
        const int u = wp + kWarps * j;
        if (u < nb) {
            const uint32_t* wra_u = smem.w[cur][g] + 16 * wp;
            const uint32_t* wrb_u = smem.w[cur][g + 8] + 16 * wp;
            const uint2 va0 = *reinterpret_cast<const uint2*>(wra_u + 2 * t);
            const uint2 va1 = *reinterpret_cast<const uint2*>(wra_u + 8 + 2 * t);
            const uint2 vb0 = *reinterpret_cast<const uint2*>(wrb_u + 2 * t);
            const uint2 vb1 = *reinterpret_cast<const uint2*>(wrb_u + 8 + 2 * t);
            const uint32_t a0[4] = {va0.x, vb0.x, va0.y, vb0.y};
            const uint32_t a1[4] = {va1.x, vb1.x, va1.y, vb1.y};
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t* xg = s_x[cur][8 * ct + g][wp];
                const uint32_t q0 = xg[1 + t];
                const uint32_t q1 = xg[5 + t];
                const float d0 = __low2float(*reinterpret_cast<const half2*>(&s_x[cur][8 * ct + 2 * t][wp][0]));
                const float d1 = __low2float(*reinterpret_cast<const half2*>(&s_x[cur][8 * ct + 2 * t + 1][wp][0]));
                float c[4];
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][S][0] = __fmaf_rn(__fmul_rn(d0, 1.0f), c[0], acc[ct][S][0]);
                acc[ct][S][1] = __fmaf_rn(__fmul_rn(d1, 1.0f), c[1], acc[ct][S][1]);
                acc[ct][S][2] = __fmaf_rn(__fmul_rn(d0, 1.0f), c[2], acc[ct][S][2]);
                acc[ct][S][3] = __fmaf_rn(__fmul_rn(d1, 1.0f), c[3], acc[ct][S][3]);
            }
        }
        if (j + 1 < n_tiles) {
            bf16_cp_wait<0>();
            __syncthreads();
        }
    };
    for (int j0 = 0; j0 < n_tiles; j0 += 4) {
        step_tile(j0, std::integral_constant<int, 0>{});
        if (j0 + 1 < n_tiles) step_tile(j0 + 1, std::integral_constant<int, 1>{});
        if (j0 + 2 < n_tiles) step_tile(j0 + 2, std::integral_constant<int, 2>{});
        if (j0 + 3 < n_tiles) step_tile(j0 + 3, std::integral_constant<int, 3>{});
    }
    __syncthreads();
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = 8 * ct + 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]), u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
            smem.part[(col * kRowsPerBlock + row) * 9 + wp] = __fadd_rn(u0, u1);
        }
    __syncthreads();
    for (int idx = tid; idx < 8 * CT * kRowsPerBlock; idx += kThreads) {
        const int row = idx & (kRowsPerBlock - 1), col = idx / kRowsPerBlock;
        if (col0 + col >= ncols) continue;
        const float* p = smem.part + (col * kRowsPerBlock + row) * 9;
        const float r0 = __fadd_rn(__fadd_rn(p[0], p[4]), __fadd_rn(p[2], p[6]));
        const float r1 = __fadd_rn(__fadd_rn(p[1], p[5]), __fadd_rn(p[3], p[7]));
        const int64_t out_col = GROUPED ? (int64_t) (col0 + col) * n_groups + grp : (int64_t) (col0 + col);
        Y[out_col * n_out + row0 + row] = __fadd_rn(r0, r1);
    }
#else
    (void) W; (void) X; (void) Y; (void) n_in; (void) n_out; (void) n_groups; (void) ncols;
    (void) bx; (void) grp; (void) bz; (void) smem; (void) s_x;
    __trap();
#endif
}

template <int CT, bool EVICT_FIRST>
__global__ void __launch_bounds__(kThreads, CT == 1 ? 4 : 2)
mx_bf16_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, float* __restrict__ Y,
                    int n_in, int n_out, int ncols) {
    alignas(16) __shared__ Bf16Smem<CT> smem;
    __shared__ uint32_t s_x[2][8 * CT][8][9];
    mx_bf16_mmvq_stage<CT, false, EVICT_FIRST>(W, X, Y, n_in, n_out, 1, ncols, (int) blockIdx.x, 0, (int) blockIdx.y,
                                               smem, s_x);
}

template <int CT, bool EVICT_FIRST>
__global__ void __launch_bounds__(kThreads, CT == 1 ? 4 : 2)
mx_bf16_mmvq_grouped_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, float* __restrict__ Y,
                            int n_in, int n_out, int n_groups, int ncols) {
    alignas(16) __shared__ Bf16Smem<CT> smem;
    __shared__ uint32_t s_x[2][8 * CT][8][9];
    mx_bf16_mmvq_stage<CT, true, EVICT_FIRST>(W, X, Y, n_in, n_out, n_groups, ncols, (int) blockIdx.x,
                                              (int) blockIdx.y, (int) blockIdx.z, smem, s_x);
}

template <class KernelFn>
void prefer_max_shared(KernelFn fn) {
    static std::atomic<bool> set{false};
    if (!set.load(std::memory_order_relaxed)) {
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        set.store(true, std::memory_order_relaxed);
    }
}

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

/// Rows [16 bx, + 16) times columns [8 CT bz, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
/// When GROUPED is true, `grp` selects one of `n_groups` block-diagonal weight matrices and column c maps to (c * n_groups + grp).
template <int TY, int CT, bool GROUPED>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                              float* __restrict__ Y, int n_in, int n_out, int n_groups, int ncols,
                                              int bx, int grp, int bz, float* s_part) {
    pdl_launch_dependents();
    pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32, row0 = bx * kRowsPerBlock, col0 = bz * 8 * CT;
    const int64_t rb = row_bytes<TY>(n_in);
    const uint8_t* Wg = GROUPED ? W + (int64_t) grp * n_out * rb : W;
    const uint8_t* wra = Wg + (int64_t) (row0 + g) * rb;
    const uint8_t* wrb = wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        const int64_t cg_col = GROUPED ? (int64_t) cg * n_groups + grp : (int64_t) cg;
        const int64_t c0_col = GROUPED ? (int64_t) c0 * n_groups + grp : (int64_t) c0;
        const int64_t c1_col = GROUPED ? (int64_t) (c0 + 1) * n_groups + grp : (int64_t) (c0 + 1);
        xg[ct] = cg < ncols ? X + cg_col * nb * 9 : nullptr;
        x0[ct] = c0 < ncols ? X + c0_col * nb * 9 : nullptr;
        x1[ct] = c0 + 1 < ncols ? X + c1_col * nb * 9 : nullptr;
    }
    float acc[CT][4][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int j = 0; j < (nb + kWarps - 1) / kWarps; ++j) {
        const int u = wp + kWarps * j;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = j & 3;
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = __ldg(reinterpret_cast<const uint32_t*>(qa)), wa1 = __ldg(reinterpret_cast<const uint32_t*>(qa + 16));
            const uint32_t wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb)), wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
            a0[0] = mxmma::e4m3x2_half2(wa0); a0[1] = mxmma::e4m3x2_half2(wb0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16); a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1); a1[1] = mxmma::e4m3x2_half2(wb1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16); a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
            const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[1] = vb0.x; a0[2] = va0.y; a0[3] = vb0.y;
            a1[0] = va1.x; a1[1] = vb1.x; a1[2] = va1.y; a1[3] = vb1.y;
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = x0[ct] ? __low2float(*reinterpret_cast<const half2*>(x0[ct] + 9 * u)) : 0.0f;
            const float d1 = x1[ct] ? __low2float(*reinterpret_cast<const half2*>(x1[ct] + 9 * u)) : 0.0f;
            float c[4];
            if constexpr (TY == 46) {
                mxmma::mma_f16_k16(c, a0, mxmma::s8x2_half2(q0), mxmma::s8x2_half2(q0 >> 16), kZero);
                mxmma::mma_f16_k16(c, a1, mxmma::s8x2_half2(q1), mxmma::s8x2_half2(q1 >> 16), c);
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
            }
            acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
            acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
            acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
            acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = 8 * ct + 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]), u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
            s_part[(col * kRowsPerBlock + row) * 9 + wp] = __fadd_rn(u0, u1);
        }
    __syncthreads();
    for (int idx = tid; idx < 8 * CT * kRowsPerBlock; idx += kThreads) {
        const int row = idx & (kRowsPerBlock - 1), col = idx / kRowsPerBlock;
        if (col0 + col >= ncols) continue;
        const float* p = s_part + (col * kRowsPerBlock + row) * 9;
        const float r0 = __fadd_rn(__fadd_rn(p[0], p[4]), __fadd_rn(p[2], p[6]));
        const float r1 = __fadd_rn(__fadd_rn(p[1], p[5]), __fadd_rn(p[3], p[7]));
        const int64_t out_col = GROUPED ? (int64_t) (col0 + col) * n_groups + grp : (int64_t) (col0 + col);
        Y[out_col * n_out + row0 + row] = __fadd_rn(r0, r1);
    }
#else
    (void) W; (void) X; (void) Y; (void) n_in; (void) n_out; (void) n_groups; (void) ncols;
    (void) bx; (void) grp; (void) bz; (void) s_part;
    __trap();
#endif
}

template <int TY, int CT>
__global__ void __launch_bounds__(kThreads) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * CT * kRowsPerBlock * 9];
    mx_mmvq_stage<TY, CT, false>(W, X, Y, n_in, n_out, 1, ncols, (int) blockIdx.x, 0, (int) blockIdx.y, s_part);
}

template <int TY, int CT>
__global__ void __launch_bounds__(kThreads) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * CT * kRowsPerBlock * 9];
    mx_mmvq_stage<TY, CT, true>(W, X, Y, n_in, n_out, n_groups, ncols, (int) blockIdx.x, (int) blockIdx.y,
                                (int) blockIdx.z, s_part);
}

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0) throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) ((ncols + 8 * ct - 1) / (8 * ct))), threads(kThreads);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 30) {
        if ((ct == 1 || ct == 2) && (reinterpret_cast<uintptr_t>(weights) & 15) == 0) {
            const bool evict = (int64_t) n_out * row_bytes<30>(n_in) >= kL2EvictFirstMinBytes;
            if (ct == 1) {
                if (evict) {
                    prefer_max_shared(mx_bf16_mmvq_kernel<1, true>);
                    launch_pdl(mx_bf16_mmvq_kernel<1, true>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
                } else {
                    prefer_max_shared(mx_bf16_mmvq_kernel<1, false>);
                    launch_pdl(mx_bf16_mmvq_kernel<1, false>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
                }
            } else {
                if (evict) launch_pdl(mx_bf16_mmvq_kernel<2, true>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
                else launch_pdl(mx_bf16_mmvq_kernel<2, false>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) throw std::runtime_error(std::string("native BF16 MMVQ launch: ") + cudaGetErrorString(e));
            return;
        }
    }
    if (ct == 1) launch_pdl(mx_mmvq_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
    else launch_pdl(mx_mmvq_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native grouped MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native grouped BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native grouped MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0) throw std::invalid_argument("native grouped MMVQ requires n_groups > 0");
    if (ncols <= 0) throw std::invalid_argument("native grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native grouped MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(kThreads);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 30) {
        if ((ct == 1 || ct == 2) && (reinterpret_cast<uintptr_t>(weights) & 15) == 0) {
            const bool evict = (int64_t) n_groups * n_out * row_bytes<30>(n_in) >= kL2EvictFirstMinBytes;
            if (ct == 1) {
                if (evict) {
                    prefer_max_shared(mx_bf16_mmvq_grouped_kernel<1, true>);
                    launch_pdl(mx_bf16_mmvq_grouped_kernel<1, true>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
                } else {
                    prefer_max_shared(mx_bf16_mmvq_grouped_kernel<1, false>);
                    launch_pdl(mx_bf16_mmvq_grouped_kernel<1, false>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
                }
            } else {
                if (evict)
                    launch_pdl(mx_bf16_mmvq_grouped_kernel<2, true>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
                else
                    launch_pdl(mx_bf16_mmvq_grouped_kernel<2, false>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("native grouped BF16 MMVQ launch: ") + cudaGetErrorString(e));
            return;
        }
    }
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2)
        launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native grouped MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                               int n_groups, int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_bf16_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                              int n_groups, int ncols, void* stream) {
    launch_grouped<30>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

}  // namespace basalt::kernels
