// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - TMA + mbarrier pipeline: a 16-warp unified 128x128 double-buffered kernel for large shapes (70 KiB SMEM, 128 regs,
//   0 spills) and a 2-CTA/SM warp-specialized 64x64 kernel for the smaller / narrower ones (35 KiB SMEM, ldmatrix.x4 A & B).
// - cp.async pipeline: cooperative multi-stage tiles with swizzled shared memory, where TMA does not exist.
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int MAX_SEG = 3;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

#if BASALT_CUDA_CC >= 120

constexpr int BK = 128, ST = 2;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 3 * ST * 8;
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Seg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
    int zero;   // 0, unknown to the compiler: the persistent kernel's issue order (persist_stage)
};

__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(m), "r"(k), "r"(r), "r"(su(b)) : "memory");
}
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// a warp's accumulators into the segment's output (Store, Add or StoreBF16): the lane's tokens are tok0 + t_off + 16 mt
// + (0, 8), its row pairs row0 + r_off + 8 mr, as the m16n8 mma lays them out
template <int MT, int MR>
__device__ __forceinline__ void store_tile(const Args& p, const Seg& seg, const float (&acc)[MT][MR][4], int tok0,
                                           int row0, int t_off, int r_off) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld +
                                                           r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(160, 2)
void gemm_64x64_ws_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 64, BR = 64, WT = 2, WR = 2;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;
    unsigned long long* empty = full_sc + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 32);
            mb_init(empty + s, WT * WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    if (threadIdx.x < 32) {
        const int lane = (int) threadIdx.x;
        const int ks_a0 = lane >> 4, off_a0 = (lane & 15) * 4;
        const int ks_w = lane >> 3, off_w = (lane & 7) * 8;
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt & 1;
            mb_wait(empty + st, 1u ^ ((kt >> 1) & 1u));
            if (lane == 0) {
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            if (kt < full_kt) {
                cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            } else {
                if (kb + ks_a0 < p.k_blocks)
                    cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_a0 + 2 < p.k_blocks)
                    cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_w < p.k_blocks)
                    cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            }
            cp_mb_arrive(full_sc + st);
        }
        return;
    }

    const int tid = (int) threadIdx.x - 32;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};

    const auto stage = [&]<int NKS>(int st, unsigned ph) {
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    };

    for (int kt = 0; kt < full_kt; kt += 2) {
        const unsigned ph = (unsigned) ((kt / 2) & 1);
        stage.template operator()<4>(0, ph);
        if (kt + 1 < full_kt) stage.template operator()<4>(1, ph);
    }
    if (full_kt < p.k_tiles) {
        stage.template operator()<2>(full_kt & 1, (unsigned) ((full_kt / 2) & 1));
    }
    store_tile(p, seg, acc, tok0, row0, t_off, r_off);
}

// The large shapes: a persistent CTA an SM, looping over 128 x 128 output tiles (the token tiles of eight row tiles at
// a time). One producer warp streams 64-byte-swizzled TMA tiles of 64 K values (two Q8_0 blocks) of the activations and
// the weights through a PST-deep mbarrier ring and copies each stage's block scales beside them as fp32, laid out so a
// consumer lane reads its tokens' and its rows' scales of a block in four 16-byte loads. Eight consumer warps (2 token
// x 4 row warps, a 64 x 32 tile each) meet only the ring, never each other. A block's mma starts its int32 sums from
// kMmaBias (1.5 * 2^23), so a sum c lands in a float's mantissa and one FADD takes (float) c out exactly (|c| < 2^22: a
// block is at most 32 x 128 x 128). Every output still takes acc = fmaf((float) c, da * db, acc) block by block in K
// order from 0, as the 64 x 64 kernel does: the same bits wherever the tile lies. The scaling is several FP32
// instructions an mma, so a row of mmas waits for the scaling three rows back (Args::zero): the tensor pipe runs while
// the warp scales the rows before.
constexpr int PBK = 64, PST = 5, PBT = 128, PBR = 128;
constexpr int PWT = 2, PWR = 4, P_THREADS = PWT * PWR * 32 + 32;   // 2 x 4 consumer warps and the producer warp
constexpr int P_ACT = PBT * PBK, P_WGT = PBR * PBK;
constexpr int P_STAGE = P_ACT + P_WGT + 2 * (PBT + PBR) * (int) sizeof(float);   // codes, then two blocks' scales
constexpr int P_SMEM = PST * P_STAGE + 2 * PST * 8;
static_assert(P_STAGE % 1024 == 0, "every stage's TMA tiles start on the swizzle's period");
static_assert(P_SMEM <= 99 * 1024, "the ring fits one SM's shared memory");

constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits

__device__ __forceinline__ unsigned sreg_tid() {
    unsigned v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return v;
}

// the TMA 64-byte swizzle of a [rows][64] tile
__device__ __forceinline__ int sw64(int row, int byte) { return row * PBK + (byte ^ (((row >> 1) & 3) << 4)); }

// an mma of one block whose int32 sums start from kMmaBias: __int_as_float(c) - 1.5 * 2^23 is the sum, exactly
__device__ __forceinline__ void mma_s8_m(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMmaBias));
}
__device__ __forceinline__ float block_sum(int c) { return __int_as_float(c) - __int_as_float(kMmaBias); }

// CTA `cta` of `ncta` over the tiles cta, cta + ncta, ...; P_THREADS threads, `raw` the CTA's P_SMEM bytes of shared
// memory
__device__ __forceinline__ void persist_stage(const Args& p, int cta, int ncta, unsigned char* raw) {
    const int tid = (int) threadIdx.x;
    constexpr int WTOK = PBT / PWT, WROW = PBR / PWR, MT = WTOK / 16, MR = WROW / 8;
    constexpr int NJ = WTOK / 32, NJJ = WROW / 16;   // a lane's float4s of token scales, of row scales, a block
    static_assert(MT % 2 == 0 && MR % 2 == 0);

    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + PST * P_STAGE);
    unsigned long long* empty = full + PST;

    if (tid == 0) {
        for (int s = 0; s < PST; ++s) {
            mb_init(full + s, 1 + 32);   // the producer's expect_tx, then every producer lane once its scales are in
            mb_init(empty + s, PWT * PWR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int tiles = p.tok_tiles * p.total_tiles, ks = p.k_blocks >> 1;
    struct Tile {
        int si, row0, tok0;
    };
    // tile b: groups of eight row tiles, row tiles fastest inside a group, then its token tiles
    const auto tile_of = [&](int b) {
        constexpr int G = 8;
        const int gsz = G * p.tok_tiles, grp = b / gsz, rem = b - grp * gsz;
        const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
        const int rt = grp * G + rem % rg, tt = rem / rg;
        int si = 0;
        for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
        return Tile{si, (rt - p.seg[si].tile0) * PBR, tt * PBT};
    };

    if (tid < 32) {
        // the producer: stage n of the CTA's tiles in ring slot n % PST; a lane's scales of the next stage are loaded
        // while it waits for that slot
        const int lane = tid;
        float4 ra[2];
        uint2 rw[2];
        const auto fetch = [&](const Tile& t, int s) {
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int64_t k = 2 * s + kb;
                ra[kb] = *reinterpret_cast<const float4*>(p.a_scale + k * p.a_sc_ld + t.tok0 + 4 * lane);
                rw[kb] = *reinterpret_cast<const uint2*>(p.seg[t.si].w_scale + k * p.seg[t.si].w_sc_ld + t.row0 +
                                                         4 * lane);
            }
        };
        int b = cta, s = 0;
        Tile t{};
        if (b < tiles) {
            t = tile_of(b);
            fetch(t, 0);
        }
        for (int n = 0; b < tiles; ++n) {
            const int st = n % PST;
            unsigned char* stage = raw + st * P_STAGE;
            mb_wait(empty + st, 1u ^ ((unsigned) (n / PST) & 1u));
            if (lane == 0) {
                mb_expect(full + st, P_ACT + P_WGT);
                tma2d(stage, &p.tm[0], s * PBK, t.tok0, full + st);
                tma2d(stage + P_ACT, &p.tm[1 + t.si], s * PBK, t.row0, full + st);
            }
            // token tk of block kb at float ((((kb * PWT + tk / WTOK) * NJ + tk % WTOK / 32) * 8 + tk % 8) * 4 +
            // tk / 8 % 4): a consumer lane's tokens (g + 16 mt + 8 h) of a block are NJ float4s. Row r at float
            // ((((kb * PWR + r / WROW) * NJJ + r % WROW / 16) * 4 + r / 2 % 4) * 4 + r % 2 + 2 * (r / 8 % 2)): its rows
            // NJJ float4s.
            float* sa = reinterpret_cast<float*>(stage + P_ACT + P_WGT);
            float* swr = sa + 2 * PBT;
            const int t4 = 4 * lane;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int ab =
                    ((((kb * PWT + t4 / WTOK) * NJ + (t4 % WTOK) / 32) * 8 + (t4 & 7)) << 2) + ((t4 >> 3) & 3);
                sa[ab] = ra[kb].x;
                sa[ab + 4] = ra[kb].y;
                sa[ab + 8] = ra[kb].z;
                sa[ab + 12] = ra[kb].w;
                const int wb = ((((kb * PWR + t4 / WROW) * NJJ + (t4 % WROW) / 16) * 4 + ((t4 >> 1) & 3)) << 2) +
                               ((t4 >> 3) & 1) * 2;
                *reinterpret_cast<float2*>(swr + wb) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].x));
                *reinterpret_cast<float2*>(swr + wb + 4) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].y));
            }
            mb_arrive(full + st);
            if (++s == ks) {
                s = 0;
                b += ncta;
                if (b < tiles) t = tile_of(b);
            }
            if (b < tiles) fetch(t, s);
        }
        return;
    }

    const int ctid = tid - 32;
    const int lane = ctid & 31, warp = ctid >> 5;
    const int wtk = warp / PWR, wrw = warp % PWR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // ldsm4's four matrices of a pair of 8-row weight blocks: (block, k 0-15), (block, k 16-31), (block + 1, k 0-15),
    // (block + 1, k 16-31), so each block's B fragment is two adjacent registers
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, q = lane & 3;

    int n = 0;
    for (int b = cta; b < tiles; b += ncta) {
        float acc[MT][MR][4] = {};
        for (int s = 0; s < ks; ++s, ++n) {
            const int st = n % PST;
            mb_wait(full + st, (unsigned) (n / PST) & 1u);
            const unsigned char* as = raw + st * P_STAGE;
            const unsigned char* ws = as + P_ACT;
            const float4* sa4 = reinterpret_cast<const float4*>(ws + P_WGT);
            const float4* sw4 = sa4 + PBT / 2;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                unsigned af[MT][4], bf[MR][2];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          su(as + sw64(wtk * WTOK + mt * 16 + a_row, kb * 32 + a_col)));
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2)
                    ldsm4(bf[m2][0], bf[m2][1], bf[m2 + 1][0], bf[m2 + 1][1],
                          su(ws + sw64(wrw * WROW + m2 * 8 + b_row, kb * 32 + b_col)));
                // da[j]: tokens g + 32 j + (0, 8, 16, 24); db[j]: rows 2 q + 16 j + (0, 1, 8, 9)
                float4 da[NJ], db[NJJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) da[j] = sa4[((kb * PWT + wtk) * NJ + j) * 8 + g];
#pragma unroll
                for (int j = 0; j < NJJ; ++j) db[j] = sw4[((kb * PWR + wrw) * NJJ + j) * 4 + q];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float da0 = (mt & 1) ? da[mt >> 1].z : da[mt >> 1].x;
                    const float da1 = (mt & 1) ? da[mt >> 1].w : da[mt >> 1].y;
                    // the issue order: row mt's mmas wait for row mt - 3's last FMA (one IMAD by a zero the compiler
                    // cannot see), so a warp scales the last rows' sums while the next row's mmas run, rather than
                    // issuing every mma of the step first and then idling the tensor pipe through the scaling
                    unsigned a[4] = {af[mt][0], af[mt][1], af[mt][2], af[mt][3]};
                    a[0] += __float_as_uint(acc[(mt + MT - 3) % MT][MR - 1][3]) * (unsigned) p.zero;
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        const float dbx = (mr & 1) ? db[mr >> 1].z : db[mr >> 1].x;
                        const float dby = (mr & 1) ? db[mr >> 1].w : db[mr >> 1].y;
                        int c[4];
                        mma_s8_m(c, a, bf[mr][0], bf[mr][1]);
                        acc[mt][mr][0] = fmaf(block_sum(c[0]), da0 * dbx, acc[mt][mr][0]);
                        acc[mt][mr][1] = fmaf(block_sum(c[1]), da0 * dby, acc[mt][mr][1]);
                        acc[mt][mr][2] = fmaf(block_sum(c[2]), da1 * dbx, acc[mt][mr][2]);
                        acc[mt][mr][3] = fmaf(block_sum(c[3]), da1 * dby, acc[mt][mr][3]);
                    }
                }
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
        }
        // the lane's place in the tile from the thread index read afresh, so no register holds it across the stages
        const int el = (int) sreg_tid() - 32, ew = el >> 5;
        const Tile t = tile_of(b);
        store_tile(p, p.seg[t.si], acc, t.tok0, t.row0, (ew / PWR) * WTOK + ((el & 31) >> 2),
                   (ew % PWR) * WROW + 2 * (el & 3));
    }
}

__global__ __launch_bounds__(P_THREADS, 1)
void gemm_persist_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    persist_stage(p, (int) blockIdx.x, (int) gridDim.x, raw);
}

template <bool Pad>
__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if constexpr (Pad) store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
    else if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows, int box_k) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) box_k, (cuuint32_t) box_rows}, es[2] = {1, 1};
    // the swizzle spans the box's K bytes: 64 (the persistent kernel's stages) or 128
    const CUtensorMapSwizzle swz = box_k == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    const CUresult rc =
        f ? f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          : CUDA_ERROR_NOT_FOUND;
    if (rc != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill q8: tensor map for [%lld x %lld] failed (rc=%d)", (long long) rows,
                           (long long) cols, (int) rc);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

// the SMs of the card the kernel runs on, which a persistent grid is sized by (core::plan_sms gives the planning
// card's, for work whose bits depend on the split; the route and the grid here leave the bits as they are)
int sm_count(int dev) {
    static std::atomic<int> cached[64];
    int v = dev >= 0 && dev < 64 ? cached[dev].load(std::memory_order_relaxed) : 0;
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        if (dev >= 0 && dev < 64) cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}


#else  // BASALT_CUDA_CC < 120

// The cp.async path: every warp stages the tiles of codes and scales and runs the int8 MMA. A k32 step's integer sum
// is exact, converted to float exactly, scaled by the activation block scale times the weight block scale and added
// in K order, so a value's bits do not depend on the tile shape, the chunk's length or the segment grouping.
__device__ __forceinline__ void cp16_cg(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// 16-byte chunk swizzle of a [rows][BK] byte tile: ldmatrix's eight rows and cp.async's rows hit distinct banks
template <int BK>
__device__ __forceinline__ int sw_k(int row, int byte) {
    if constexpr (BK == 128) return row * 128 + (byte ^ ((row & 7) << 4));
    else return row * 64 + (byte ^ (((row >> 1) & 3) << 4));
}
// a quad's 4 x 4 words transposed: lane q's word j becomes lane j's word q
__device__ __forceinline__ void quad_transpose(unsigned (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1)
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const unsigned got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
}
// one m16n8k32 step: exact int32 dot products converted to float (same arithmetic as the TMA path)
__device__ __forceinline__ void mma_s8_f32(float (&f)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    int c0, c1, c2, c3;
    const int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
    f[0] = (float) c0;
    f[1] = (float) c1;
    f[2] = (float) c2;
    f[3] = (float) c3;
}

struct Seg {
    const int8_t* w;
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows, w_sc_ld, tile0, wide;
};

struct Args {
    Seg seg[MAX_SEG];
    const int8_t* act;
    const float* a_scale;
    int64_t w_cols;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
};

// A BT x BR output tile a CTA, WT x WR warps, BK values of K a stage, ST stages in flight, MB CTAs an SM
template <int BT_, int BR_, int BK_, int WT_, int WR_, int ST_, int MB_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, BK = BK_, WT = WT_, WR = WR_, ST = ST_, MB = MB_;
    static constexpr int NT = WT * WR * 32;
    static constexpr int KS = BK / 32;                          // k32 steps (and block scales) a stage
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int CH = BK / 16;                          // 16-byte chunks of a code row
    static constexpr int ROW_STEP = NT / CH;
    static constexpr int ASC_VEC = KS * BT / 4, WSC_VEC = KS * BR / 8;   // 16-byte chunks of a stage's scales
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int ASC = ST * KS * BT * 4, WSC = ST * KS * BR * 2;
    static constexpr int SMEM = ACT + WGT + ASC + WSC;
    static_assert(BK == 64 || BK == 128);
    static_assert(ST >= 2);
    static_assert(WTOK % 16 == 0 && WROW % 32 == 0, "whole ldmatrix pairs, and the wide stores' runs");
    static_assert(NT % CH == 0 && ROW_STEP % 16 == 0 && BT % ROW_STEP == 0 && BR % ROW_STEP == 0);
    static_assert(ASC_VEC + WSC_VEC <= NT && SMEM <= 99 * 1024);
};

template <class C>
__device__ __forceinline__ void gemm_tile(const Args& p, int blk) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* const act_sm = raw;
    unsigned char* const wt_sm = raw + C::ACT;
    const float* const asc_sm = reinterpret_cast<const float*>(raw + C::ACT + C::WGT);
    const __half* const wsc_sm = reinterpret_cast<const __half*>(raw + C::ACT + C::WGT + C::ASC);

    // the tile: C::BR rows of a segment (G row tiles a group, every token tile of a group in turn)
    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = blk / gsz;
    const int rem = blk - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : p.total_tiles - grp * G;
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const Seg& sg = p.seg[si];
    const int row0 = (rt - sg.tile0) * C::BR;
    const int tok0 = tt * C::BT;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / C::WR, wrw = warp % C::WR;
    const int g = lane >> 2, q = lane & 3, c2 = 2 * q;

    // staging: a thread's 16-byte chunk of every ROW_STEP-th row of the code tiles, and one chunk of the scales
    const int ch = tid % C::CH, r_ld = tid / C::CH;
    const unsigned act_s0 = su(act_sm), wt_s0 = su(wt_sm);
    const unsigned a_st = act_s0 + (unsigned) sw_k<C::BK>(r_ld, ch * 16);
    const unsigned w_st = wt_s0 + (unsigned) sw_k<C::BK>(r_ld, ch * 16);
    constexpr int A_ITERS = C::BT / C::ROW_STEP, W_ITERS = C::BR / C::ROW_STEP;
    const int8_t* a_g = p.act + (int64_t) (tok0 + r_ld) * p.w_cols + ch * 16;
    const int8_t* w_g = sg.w + (int64_t) (row0 + r_ld) * p.w_cols + ch * 16;
    const int64_t row_stride = (int64_t) C::ROW_STEP * p.w_cols;
    unsigned a_mask = 0, w_mask = 0;
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i)
        if (tok0 + r_ld + i * C::ROW_STEP < p.ntok) a_mask |= 1u << i;
#pragma unroll
    for (int i = 0; i < W_ITERS; ++i)
        if (row0 + r_ld + i * C::ROW_STEP < sg.rows) w_mask |= 1u << i;
    // threads [0, ASC_VEC) copy the activation scales [ks][token], the next WSC_VEC the weight scales [ks][row]
    const unsigned asc_s0 = su(asc_sm), wsc_s0 = su(wsc_sm);
    const bool sc_a = tid < C::ASC_VEC, sc_w = !sc_a && tid < C::ASC_VEC + C::WSC_VEC;
    int sc_ks = 0;
    unsigned sc_s = 0;
    unsigned sc_stage = 0;   // bytes between a stage's scales and the next's
    int64_t sc_step = 0;     // bytes a stage advances in global memory
    const char* sc_g = nullptr;
    bool sc_ok = false;
    if (sc_a) {
        sc_ks = tid / (C::BT / 4);
        const int off = (tid % (C::BT / 4)) * 4;
        sc_g = reinterpret_cast<const char*>(p.a_scale + (int64_t) sc_ks * p.a_sc_ld + tok0 + off);
        sc_s = asc_s0 + (unsigned) tid * 16;
        sc_stage = C::KS * C::BT * 4;
        sc_step = (int64_t) C::KS * p.a_sc_ld * 4;
        sc_ok = tok0 + off < p.a_sc_ld;
    } else if (sc_w) {
        const int j = tid - C::ASC_VEC;
        sc_ks = j / (C::BR / 8);
        const int off = (j % (C::BR / 8)) * 8;
        sc_g = reinterpret_cast<const char*>(sg.w_scale + (int64_t) sc_ks * sg.w_sc_ld + row0 + off);
        sc_s = wsc_s0 + (unsigned) j * 16;
        sc_stage = C::KS * C::BR * 2;
        sc_step = (int64_t) C::KS * sg.w_sc_ld * 2;
        sc_ok = row0 + off < sg.w_sc_ld;
    }
    const bool sc_on = (sc_a || sc_w) && sc_ok;

    const auto issue_stage = [&](int st, int kt) {
        if (kt < p.k_tiles) {
            bool codes = true;
            if constexpr (C::BK == 128) codes = (int64_t) kt * C::BK + ch * 16 < p.w_cols;   // a stage past the K tail
            if (codes) {
                const unsigned as_s = a_st + (unsigned) (st * C::BT * C::BK);
                const unsigned ws_s = w_st + (unsigned) (st * C::BR * C::BK);
#pragma unroll
                for (int i = 0; i < A_ITERS; ++i)
                    if (a_mask & (1u << i)) cp16_cg(as_s + (unsigned) (i * C::ROW_STEP * C::BK), a_g + i * row_stride);
#pragma unroll
                for (int i = 0; i < W_ITERS; ++i)
                    if (w_mask & (1u << i)) cp16_cg(ws_s + (unsigned) (i * C::ROW_STEP * C::BK), w_g + i * row_stride);
            }
            if (sc_on && kt * C::KS + sc_ks < p.k_blocks) cp16_cg(sc_s + (unsigned) st * sc_stage, sc_g);
            a_g += C::BK;
            w_g += C::BK;
            sc_g += sc_step;
        }
        cp_commit();
    };

    // ldmatrix addressing: A rows are tokens, B rows weight rows; a k32 step's byte offset folds in by xor
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const unsigned a_ld_off = (unsigned) sw_k<C::BK>(wtk * C::WTOK + a_row, a_col);
    const unsigned b_ld_off = (unsigned) sw_k<C::BK>(wrw * C::WROW + b_row, b_col);
    const auto load_k = [&](unsigned a_stg, unsigned b_stg, int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
        const unsigned a0 = a_stg + (a_ld_off ^ (unsigned) (ks * 32));
        const unsigned b0 = b_stg + (b_ld_off ^ (unsigned) (ks * 32));
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], a0 + (unsigned) (mt * 16 * C::BK));
#pragma unroll
        for (int mr = 0; mr < C::MR; mr += 2)
            ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], b0 + (unsigned) (mr * 8 * C::BK));
    };

    float acc[C::MT][C::MR][4] = {};
    unsigned af[2][C::MT][4], bf[2][C::MR][2];
    int cur_st = 0, wr_st = C::ST - 1;

#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) issue_stage(s, s);
    cp_wait<C::ST - 2>();
    __syncthreads();
    load_k(act_s0, wt_s0, 0, af[0], bf[0]);

    // one stage's NKS k32 steps. The stage's scale reads come before the barrier that retires it; the next stage's first
    // fragments load under this stage's last MMAs
    const auto step = [&]<int NKS>(int kt) {
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int slot = ks & 1;
            if (ks == 0) {
                issue_stage(wr_st, kt + C::ST - 1);
                if (++wr_st == C::ST) wr_st = 0;
            }
            float2 db[C::MR];
            const __half* wr = wsc_sm + (cur_st * C::KS + ks) * C::BR + wrw * C::WROW + c2;
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            float da0[C::MT], da1[C::MT];
            const float* ar = asc_sm + (cur_st * C::KS + ks) * C::BT + wtk * C::WTOK + g;
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                da0[mt] = ar[mt * 16];
                da1[mt] = ar[mt * 16 + 8];
            }
            if (ks + 1 < NKS) {
                load_k(act_s0 + (unsigned) (cur_st * C::BT * C::BK), wt_s0 + (unsigned) (cur_st * C::BR * C::BK), ks + 1,
                       af[slot ^ 1], bf[slot ^ 1]);
            } else if (kt + 1 < p.k_tiles) {
                if (++cur_st == C::ST) cur_st = 0;
                cp_wait<C::ST - 2>();
                __syncthreads();
                load_k(act_s0 + (unsigned) (cur_st * C::BT * C::BK), wt_s0 + (unsigned) (cur_st * C::BR * C::BK), 0,
                       af[slot ^ 1], bf[slot ^ 1]);
            }
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    float f[4];
                    mma_s8_f32(f, af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3], bf[slot][mr][0],
                               bf[slot][mr][1]);
                    acc[mt][mr][0] = fmaf(f[0], da0[mt] * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf(f[1], da0[mt] * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf(f[2], da1[mt] * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf(f[3], da1[mt] * db[mr].y, acc[mt][mr][3]);
                }
        }
    };
    const int full_kt = p.k_blocks / C::KS;
    for (int kt = 0; kt < full_kt; ++kt) step.template operator()<C::KS>(kt);
    if constexpr (C::KS == 4) {
        if (full_kt < p.k_tiles) step.template operator()<2>(full_kt);   // the last stage holds two blocks
    }
    cp_wait<0>();

    // the epilogue
    const bool bf16 = p.epi == (int) Epilogue::StoreBF16;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
            const int rw = row0 + wrw * C::WROW;
            if (sg.wide) {
                // 16-byte runs: the quad's pairs transposed so a lane stores 8 BF16 or 4 FP32 contiguous columns
                if (bf16) {
#pragma unroll
                    for (int j = 0; j < C::MR; j += 4) {
                        unsigned w[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const __nv_bfloat162 b = __floats2bfloat162_rn(acc[mt][j + i][2 * h], acc[mt][j + i][2 * h + 1]);
                            w[i] = *reinterpret_cast<const unsigned*>(&b);
                        }
                        quad_transpose(w, q);
                        const int r = rw + (j + q) * 8;
                        if (tk >= p.ntok || r >= sg.rows) continue;
                        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                            make_uint4(w[0], w[1], w[2], w[3]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < C::MR; j += 2) {
                        const bool odd = (q & 1) != 0;
                        const float2 v0 = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
                        const float2 v1 = make_float2(acc[mt][j + 1][2 * h], acc[mt][j + 1][2 * h + 1]);
                        const float2 send = odd ? v0 : v1;
                        const float2 got = make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1),
                                                       __shfl_xor_sync(0xffffffffu, send.y, 1));
                        const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                        const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                        if (tk >= p.ntok || r >= sg.rows) continue;
                        *reinterpret_cast<float4*>(sg.dst + (int64_t) tk * sg.ld + r) = o;
                    }
                }
                continue;
            }
            if (tk >= p.ntok) continue;
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int r = rw + mr * 8 + c2;
                if (r >= sg.rows) continue;
                const float x = acc[mt][mr][2 * h], y = acc[mt][mr][2 * h + 1];
                if (bf16) {
                    // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                        __floats2bfloat162_rn(x, y);
                    continue;
                }
                float2* d = reinterpret_cast<float2*>(sg.dst + (int64_t) tk * sg.ld + r);
                if (p.epi == (int) Epilogue::Add) {
                    float2 v = *d;
                    v.x += x;
                    v.y += y;
                    *d = v;
                } else {
                    *d = make_float2(x, y);
                }
            }
        }
}

template <class C>
__global__ void __launch_bounds__(C::NT, C::MB) gemm_kernel(const __grid_constant__ Args p) {
    gemm_tile<C>(p, (int) blockIdx.x);
}

// Two zero-spill Ada schedules: 128x128x128 (16 warps/SM, 70 KiB SMEM) for large products and 64x64x64 (3 CTAs/SM,
// 78.75 KiB SMEM) for short chunks and small matrices.
using Tile128 = Cfg<128, 128, 128, 4, 4, 2, 1>;
using Tile64 = Cfg<64, 64, 64, 2, 2, 3, 3>;

// the epilogue stores 16-byte runs: a Store or StoreBF16 output whose rows start 16-byte aligned and fill whole runs
bool wide_stores(const Segment& s, Epilogue epi) {
    const int64_t esz = epi == Epilogue::StoreBF16 ? 2 : 4;
    return epi != Epilogue::Add && ((uintptr_t) s.dst & 15) == 0 && (s.ld_dst * esz) % 16 == 0 && (s.rows * esz) % 16 == 0;
}

template <class C>
void launch(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, cudaStream_t stream) {
    static std::atomic<bool> ready[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "prefill q8: device %d out of range", dev);
        std::exit(1);
    }
    if (!ready[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "prefill q8: shared-memory opt-in failed");
            std::exit(1);
        }
        if constexpr (C::MB * C::SMEM > 65536) {   // CTAs an SM need the larger shared-memory carveout
            cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaGetLastError();
        }
        ready[dev].store(true, std::memory_order_release);
    }
    Args p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {s.w, reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles, wide_stores(s, epi) ? 1 : 0};
        tiles += (int) ((s.rows + C::BR - 1) / C::BR);
    }
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = act_scales(const_cast<void*>(act), rows, w_cols);
    p.w_cols = w_cols;
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + C::BT - 1) / C::BT);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + C::BK - 1) / C::BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    gemm_kernel<C><<<(unsigned) (p.tok_tiles * tiles), C::NT, C::SMEM, stream>>>(p);
    ck("gemm");
}

#endif  // BASALT_CUDA_CC >= 120

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        const auto kernel = rows == act_scale_ld(rows) ? quantize_q8_planes_vec4_kernel<false>
                                                       : quantize_q8_planes_vec4_kernel<true>;
        kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

#if BASALT_CUDA_CC >= 120

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols <= 0 || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    static std::atomic<bool> configured[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gemm_64x64_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<64, 64>());
        cudaFuncSetAttribute(gemm_persist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_SMEM);
        configured[dev].store(true, std::memory_order_release);
    }
    int tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const int sms = sm_count(dev);
    // the persistent kernel from 1024 tokens and 512 columns, where its 128 x 128 tiles give every SM one and fill the
    // SMs' rounds to at least three quarters (an SM idle in the last round waits for that round's tiles); the 64 x 64
    // kernel, two CTAs an SM over four times the tiles, otherwise
    const int tiles_p = tok_128 * tiles_128, rounds = (tiles_p + sms - 1) / sms;
    const bool use_128 = rows >= 1024 && w_cols >= 512 && tiles_p >= sms && 4 * tiles_p >= 3 * rounds * sms;
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    const int box_k = use_128 ? PBK : BK;
    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, bt, box_k);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, br, box_k);
        p.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    p.zero = 0;
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        gemm_persist_kernel<<<std::min<unsigned>(grid, (unsigned) sms), P_THREADS, P_SMEM, (cudaStream_t) stream>>>(p);
    } else {
        gemm_64x64_ws_kernel<<<grid, 160, smem_bytes<64, 64>(), (cudaStream_t) stream>>>(p);
    }
    ck("gemm");
}

#else  // BASALT_CUDA_CC < 120

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0 || ((uintptr_t) act & 15) != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    int tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 ||
            s.ld_dst % 2 != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const cudaStream_t st = (cudaStream_t) stream;
    if (rows >= 256 && tok_128 * tiles_128 >= 64) {
        launch<Tile128>(seg, nseg, w_cols, act, rows, epi, st);
    } else {
        launch<Tile64>(seg, nseg, w_cols, act, rows, epi, st);
    }
}

#endif  // BASALT_CUDA_CC >= 120

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::q8
