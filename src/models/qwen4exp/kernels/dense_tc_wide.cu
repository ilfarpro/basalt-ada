// src/models/qwen4exp/kernels/dense_tc_wide.cu - native sm_89 wide-window (ncols > 8) dense_tc kernels.
//
// Each CTA computes MT 16-row weight tiles against BN = 8 * NCG activation columns in 4 * MT warps (one warp per
// half super-block hb of each 16-row tile). Both the 512-value weight chunk and the BN x 16-block q8_1 activation
// chunk stream through a double-buffered cp.async.cg shared-memory ring (activations padded to a 592-byte column
// stride for bank-conflict-free warp reads and zero-filled for tail columns). Every weight block is unpacked once
// and reused across all NCG column groups, while the chunk traversal order replays dense_tc's exact per-layout
// floating-point reduction tree (tile/pair, one, split1, split2) bit for bit.
#include "dense_tc_wide.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kQ81 = 36;
constexpr int kXChunkBytes = 16 * kQ81;       // 576 bytes (36 x 16B) per column per 512-value chunk
constexpr int kXColStride = kXChunkBytes + 16; // 592 bytes (148 words; 148 % 32 == 20 -> 0 bank conflicts across 8 cols)

template<int TYPE> struct WideFmt;
template<> struct WideFmt<8> { static constexpr int SB = 272; };
template<> struct WideFmt<12> { static constexpr int SB = 144; };
template<> struct WideFmt<13> { static constexpr int SB = 176; };
template<> struct WideFmt<14> { static constexpr int SB = 210; };
template<> struct WideFmt<23> { static constexpr int SB = 136; };
template<> struct WideFmt<21> { static constexpr int SB = 110; };
template<> struct WideFmt<11> { static constexpr int SB = 110; };
template<> struct WideFmt<42> { static constexpr int SB = 72; };
template<> struct WideFmt<kNativeI8Row> { static constexpr int SB = 256; };

__host__ __device__ constexpr int w_row_stride(int sb) {
    const int r = (2 * sb + 15 + 15) & ~15;
    return ((r / 16) & 1) ? r : r + 16;
}

__device__ __align__(4) const int8_t dtc_w_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                        1,    13,   25,  38,  53,  69,  89,  113};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ int byte_of(uint32_t w, int b) { return (int) ((w >> (8 * b)) & 0xffu); }
__device__ __forceinline__ int sbyte_of(uint32_t w, int b) { return (int) (int8_t) (uint8_t) (w >> (8 * b)); }
__device__ __forceinline__ uint2 iq4_lookup(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    const uint32_t r0 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
    const uint32_t r1 = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
    return make_uint2(__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531));
}
__device__ __forceinline__ uint32_t iq3s_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}
__device__ __forceinline__ void cp16(unsigned dst_s, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst_s), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(unsigned dst_s, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(dst_s), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Read column group cg's q8_1 codes and scales for 32-value block k (0..15 within the 512-value chunk) from SMEM.
__device__ __forceinline__ void load_x_smem(const uint8_t* x_slot, int cg, int k, int g, int t, uint32_t& b0,
                                            uint32_t& b1, float (&d8)[2]) {
    const uint8_t* xg = x_slot + (cg * 8 + g) * kXColStride + k * kQ81;
    b0 = ld32(xg + 4 + 4 * t);
    b1 = ld32(xg + 20 + 4 * t);
    const uint8_t* xd0 = x_slot + (cg * 8 + 2 * t) * kXColStride + k * kQ81;
    d8[0] = __low2float(*reinterpret_cast<const half2*>(xd0));
    d8[1] = __low2float(*reinterpret_cast<const half2*>(xd0 + kXColStride));
}

// Half super-block n of rows p[0] (row g) and p[1] (row g + 8), unpacked once and applied to NCG column groups.
template<int TYPE, int NCG>
__device__ __forceinline__ void half_sb_terms_wide(float (&acc)[NCG][4], const uint8_t* const (&p)[2], int n, int hb,
                                                   int g, int t, const uint8_t* x_slot, uint32_t t0, uint32_t t1,
                                                   uint32_t t2, uint32_t t3, const uint32_t* grid) {
    if constexpr (TYPE == 12 || TYPE == 13) {
        uint32_t qw[2][4], hw[2][2], sw[2][3];
        float2 dm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qs = p[h] + (TYPE == 12 ? 16 : 48) + 64 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(qs + 16 * i + 4 * t);
            if constexpr (TYPE == 13) {
                hw[h][0] = ld32(p[h] + 16 + 4 * t);
                hw[h][1] = ld32(p[h] + 32 + 4 * t);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) sw[h][i] = ld32(p[h] + 4 + 4 * i);
            dm[h] = __half22float2(*reinterpret_cast<const half2*>(p[h]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i, pp = i >> 1, sh = 4 * (i & 1);
            uint32_t lo[2], hi[2];
            float f1[2], f2[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = (qw[h][2 * pp] >> sh) & 0x0f0f0f0fu;
                hi[h] = (qw[h][2 * pp + 1] >> sh) & 0x0f0f0f0fu;
                if constexpr (TYPE == 13) {
                    lo[h] |= ((hw[h][0] >> j) & 0x01010101u) << 4;
                    hi[h] |= ((hw[h][1] >> j) & 0x01010101u) << 4;
                }
                int sc, m;
                if (n == 0) {
                    sc = byte_of(sw[h][0], i) & 63;
                    m = byte_of(sw[h][1], i) & 63;
                } else {
                    sc = (byte_of(sw[h][2], i) & 0xF) | ((byte_of(sw[h][0], i) >> 6) << 4);
                    m = (byte_of(sw[h][2], i) >> 4) | ((byte_of(sw[h][1], i) >> 6) << 4);
                }
                f1[h] = dm[h].x * (float) sc;
                f2[h] = dm[h].y * (float) m;
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int d[4];
                mma_k32(d, lo[0], lo[1], hi[0], hi[1], b0, b1);
                int is = __dp4a(0x01010101, (int) b0, __dp4a(0x01010101, (int) b1, 0));
                is += __shfl_xor_sync(0xffffffffu, is, 1);
                is += __shfl_xor_sync(0xffffffffu, is, 2);
                const int isum[2] = {__shfl_sync(0xffffffffu, is, 8 * t), __shfl_sync(0xffffffffu, is, 8 * t + 4)};
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[cg][q] += d8[q & 1] * (f1[q >> 1] * (float) d[q] - f2[q >> 1] * (float) isum[q & 1]);
            }
        }
    } else if constexpr (TYPE == 14) {
        uint32_t lw[2][4], hw[2][2], sw[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = p[h] + 64 * n;
            const uint8_t* qh = p[h] + 128 + 32 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) lw[h][i] = ld32_b2(ql + 16 * i + 4 * t);
            hw[h][0] = ld32_b2(qh + 4 * t);
            hw[h][1] = ld32_b2(qh + 16 + 4 * t);
            sw[h][0] = ld32_b2(p[h] + 192 + 8 * n);
            sw[h][1] = ld32_b2(p[h] + 196 + 8 * n);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 208));
        }
        float part[NCG][4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sh = 4 * (i >> 1), sq = 2 * i, li = 2 * (i & 1);
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((lw[h][li] >> sh) & 0x0f0f0f0fu) | (((hw[h][0] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                hi[h] = __vsub4(((lw[h][li + 1] >> sh) & 0x0f0f0f0fu) | (((hw[h][1] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                sc0[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1));
                sc1[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1) + 1);
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int e0[4], e1[4];
                mma_k16(e0, lo[0], lo[1], b0);
                mma_k16(e1, hi[0], hi[1], b1);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    part[cg][q] += d8[q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
            }
        }
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[cg][q] += dd[q >> 1] * part[cg][q];
    } else if constexpr (TYPE == 11) {
        uint32_t qw[2][2], hw[2][2], sc[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            qw[h][0] = ld32_b2(p[h] + 32 + 32 * n + 4 * t);
            qw[h][1] = ld32_b2(p[h] + 48 + 32 * n + 4 * t);
            hw[h][0] = ld32_b2(p[h] + 4 * t);
            hw[h][1] = ld32_b2(p[h] + 16 + 4 * t);
            const uint32_t a0 = ld32_b2(p[h] + 96), a1 = ld32_b2(p[h] + 100), a2 = ld32_b2(p[h] + 104);
            sc[h][0] = ((n ? a0 >> 4 : a0) & 0x0f0f0f0fu) | (((a2 >> (4 * n)) & 0x03030303u) << 4);
            sc[h][1] = ((n ? a1 >> 4 : a1) & 0x0f0f0f0fu) | (((a2 >> (4 * n + 2)) & 0x03030303u) << 4);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 108));
        }
        float part[NCG][4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((qw[h][0] >> (2 * i)) & 0x03030303u) | (((hw[h][0] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                hi[h] = __vsub4(((qw[h][1] >> (2 * i)) & 0x03030303u) | (((hw[h][1] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                sc0[h] = byte_of(sc[h][i >> 1], 2 * (i & 1)) - 32;
                sc1[h] = byte_of(sc[h][i >> 1], 2 * (i & 1) + 1) - 32;
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int e0[4], e1[4];
                mma_k16(e0, lo[0], lo[1], b0);
                mma_k16(e1, hi[0], hi[1], b1);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    part[cg][q] += d8[q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
            }
        }
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[cg][q] += dd[q >> 1] * part[cg][q];
    } else if constexpr (TYPE == kNativeI8Row) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            const uint32_t a0 = ld32(p[0] + 32 * j + 4 * t), a1 = ld32(p[1] + 32 * j + 4 * t);
            const uint32_t a2 = ld32(p[0] + 32 * j + 16 + 4 * t), a3 = ld32(p[1] + 32 * j + 16 + 4 * t);
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int d[4];
                mma_k32(d, a0, a1, a2, a3, b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[cg][q] = fmaf(d8[q & 1], (float) d[q], acc[cg][q]);
            }
        }
    } else if constexpr (TYPE == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h] + 34 * j;
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
                lo[h] = (i & 1) ? ld32(bp + 2 + 4 * t) : ld32_b2(bp + 2 + 4 * t);
                hi[h] = (i & 1) ? ld32(bp + 18 + 4 * t) : ld32_b2(bp + 18 + 4 * t);
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int d[4];
                mma_k32(d, lo[0], lo[1], hi[0], hi[1], b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[cg][q] += d8[q & 1] * (dw[q >> 1] * (float) d[q]);
            }
        }
    } else if constexpr (TYPE == 42) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float dw[2];
            uint32_t qb[2][2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h] + 18 * (2 * n + b);
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    qb[h][k][0] = bp[2 + 8 * k + t];
                    qb[h][k][1] = bp[6 + 8 * k + t];
                }
            }
            float part[NCG][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = 2 * b + k;
                uint32_t v[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t q = qb[h][k][e];
                        v[h][e] = __vsub4((q | q << 6 | q << 12 | q << 18) & 0x03030303u, 0x01010101u);
                    }
                const int bk = 4 * hb + i;
#pragma unroll
                for (int cg = 0; cg < NCG; ++cg) {
                    uint32_t b0, b1;
                    float d8[2];
                    load_x_smem(x_slot, cg, bk, g, t, b0, b1, d8);
                    int d[4];
                    mma_k32(d, v[0][0], v[1][0], v[0][1], v[1][1], b0, b1);
#pragma unroll
                    for (int q = 0; q < 4; ++q) part[cg][q] += d8[q & 1] * (float) d[q];
                }
            }
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[cg][q] += dw[q >> 1] * part[cg][q];
        }
    } else if constexpr (TYPE == 21) {
        float part[NCG][4] = {};
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ib = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h];
                const uint32_t qh = bp[66 + ib];
                const uint32_t sg = ld32_b2(bp + 74 + 4 * ib);
                lo[h] = iq3s_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
                hi[h] = iq3s_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
                ls[h] = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int d[4];
                mma_k32(d, lo[0], lo[1], hi[0], hi[1], b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) part[cg][q] += d8[q & 1] * (float) (d[q] * ls[q >> 1]);
            }
        }
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[cg][q] += dw[q >> 1] * part[cg][q];
    } else {   // IQ4_XS
        uint32_t qw[2][4];
        int sl[2], shh[2];
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(p[h] + 8 + 16 * (4 * n + i) + 4 * t);
            sl[h] = *reinterpret_cast<const uint16_t*>(p[h] + 4 + 2 * n);
            shh[h] = *reinterpret_cast<const uint16_t*>(p[h] + 2);
            dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
        }
        float part[NCG][4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = iq4_lookup(qw[h][i], t0, t1, t2, t3);
                lo[h] = v.x;
                hi[h] = v.y;
                ls[h] = (((sl[h] >> (4 * i)) & 0xf) | (((shh[h] >> (2 * j)) & 3) << 4)) - 32;
            }
            const int k = 4 * hb + i;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                uint32_t b0, b1;
                float d8[2];
                load_x_smem(x_slot, cg, k, g, t, b0, b1, d8);
                int d[4];
                mma_k32(d, lo[0], lo[1], hi[0], hi[1], b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) part[cg][q] += d8[q & 1] * (float) (d[q] * ls[q >> 1]);
            }
        }
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[cg][q] += dw[q >> 1] * part[cg][q];
    }
}

__device__ __forceinline__ int step_chunk(int step, int nchunk, int k_groups) {
    if (k_groups == 1) return step;
    if (k_groups == 2) {
        const int n0 = (nchunk + 1) >> 1;
        return step < n0 ? 2 * step : 2 * (step - n0) + 1;
    }
    int j = step;
    for (int q = 0; q < k_groups; ++q) {
        const int len = q < nchunk ? (nchunk - 1 - q) / k_groups + 1 : 0;
        if (j < len) return q + j * k_groups;
        j -= len;
    }
    return 0;
}

template<int TYPE>
__device__ __forceinline__ float dtc_w_out(float v, const uint8_t* w, int n_out, size_t row_bytes, int row) {
    if constexpr (TYPE == kNativeI8Row)
        return __fmul_rn(v, __ldg(reinterpret_cast<const float*>(w + (size_t) n_out * row_bytes) + row));
    else
        return v;
}
#endif

struct WideMat {
    const uint8_t* w;
    float* y;
    int n_out;
};

template<int TYPE, int MT, int NCG, int ST>
constexpr size_t wide_smem_bytes() {
    constexpr int R = 16 * MT;
    constexpr int BN = 8 * NCG;
    constexpr int RS = w_row_stride(WideFmt<TYPE>::SB);
    constexpr size_t slot = (size_t) R * RS + (size_t) BN * kXColStride;
    constexpr size_t ring = (size_t) ST * slot;
    // Two reduction buffers overlaid on the ring for kDtcWideS2.
    constexpr size_t red2 = (size_t) 2 * MT * 4 * 16 * BN * sizeof(float);
    constexpr size_t base = ring > red2 ? ring : red2;
    return base + (TYPE == 21 ? 2048 : 0);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<int TYPE, int MT, int NCG, int ST>
__device__ __forceinline__ void dense_tc_wide_block(int bx, int by, uint8_t* smem, WideMat m0, WideMat m1,
                                                    const uint8_t* __restrict__ x, int n_in, int ncols, int tree) {
    constexpr int SB = WideFmt<TYPE>::SB, CB = 2 * SB, RS = w_row_stride(SB);
    constexpr int R = 16 * MT, BN = 8 * NCG, NU = RS / 16, NT = MT * 128;
    constexpr size_t W_SLOT = (size_t) R * RS;
    constexpr size_t X_SLOT = (size_t) BN * kXColStride;
    constexpr size_t SLOT = W_SLOT + X_SLOT;
    constexpr size_t RED_ELEMS = (size_t) MT * 4 * 16 * BN;
    constexpr size_t BASE_BYTES = (ST * SLOT > 2 * RED_ELEMS * sizeof(float)) ? (ST * SLOT) : (2 * RED_ELEMS * sizeof(float));

    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mt = wp >> 2, hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const size_t row_bytes = (size_t) (n_in / 256) * SB;
    const int nt0 = (m0.n_out + R - 1) / R;
    const bool second = bx >= nt0;
    const WideMat m = second ? m1 : m0;
    const int row0 = (second ? bx - nt0 : bx) * R;
    const int col0 = by * BN;
    const int nc = min(BN, ncols - col0);
    const int k_groups = (tree == kDtcWideOne) ? 6 : (tree == kDtcWideS1 ? 1 : 2);

    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {
        uint32_t* gw = reinterpret_cast<uint32_t*>(smem + BASE_BYTES);
        for (int i = tid; i < 512; i += NT) gw[i] = iq3s_grid[i];
        grid = gw;
    }

    const unsigned smem_base = (unsigned) __cvta_generic_to_shared(smem);
    auto issue_w = [&](int slot_idx, int c) {
        const unsigned w_dst = smem_base + (unsigned) ((size_t) slot_idx * SLOT);
        for (int q = tid; q < R * NU; q += NT) {
            const int r = q / NU, k = q - r * NU;
            const int row = min(row0 + r, m.n_out - 1);
            const uintptr_t src = (uintptr_t) (m.w + (size_t) row * row_bytes + (size_t) c * CB);
            const uintptr_t a0 = src & ~(uintptr_t) 15;
            if (k * 16 < (int) (src - a0) + CB) cp16(w_dst + (unsigned) (r * RS + 16 * k), (const void*) (a0 + 16 * k));
        }
    };
    auto issue_x = [&](int slot_idx, int c) {
        const unsigned x_dst = smem_base + (unsigned) ((size_t) slot_idx * SLOT + W_SLOT);
        constexpr int X_U16 = kXChunkBytes / 16;   // 36
        for (int q = tid; q < BN * X_U16; q += NT) {
            const int lc = q / X_U16, j = q - lc * X_U16;
            const bool valid = lc < nc;
            const uint8_t* src = x + ((size_t) (col0 + (valid ? lc : 0)) * nb32 + 16 * c) * kQ81 + 16 * j;
            cp16z(x_dst + (unsigned) (lc * kXColStride + 16 * j), src, valid);
        }
    };

    // Weights are independent of the previous kernel: issue them before pdl_wait.
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
        if (s < nchunk) issue_w(s, step_chunk(s, nchunk, k_groups));
    pdl_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < nchunk) issue_x(s, step_chunk(s, nchunk, k_groups));
        cp_commit();
    }

    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) {
        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_w_iq4nl);
        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
    }

    const int rA = min(row0 + 16 * mt + g, m.n_out - 1);
    const int rB = min(row0 + 16 * mt + g + 8, m.n_out - 1);
    float acc[NCG][4] = {};
    float vh[NCG][4] = {};

    for (int step = 0; step < nchunk; ++step) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (step + ST - 1 < nchunk) {
            const int c_next = step_chunk(step + ST - 1, nchunk, k_groups);
            const int st_next = (step + ST - 1) % ST;
            issue_w(st_next, c_next);
            issue_x(st_next, c_next);
        }
        cp_commit();

        const int c = step_chunk(step, nchunk, k_groups);
        if (c < k_groups) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[cg][e] = 0.0f;
        }
        const uint8_t* slot = smem + (size_t) (step % ST) * SLOT;
        const uint8_t* x_slot = slot + W_SLOT;
        const uint8_t* const p[2] = {
            slot + (16 * mt + g) * RS + ((uintptr_t) (m.w + (size_t) rA * row_bytes + (size_t) c * CB) & 15) + sbi * SB,
            slot + (16 * mt + g + 8) * RS + ((uintptr_t) (m.w + (size_t) rB * row_bytes + (size_t) c * CB) & 15) + sbi * SB};
        half_sb_terms_wide<TYPE, NCG>(acc, p, n, hb, g, t, x_slot, t0, t1, t2, t3, grid);

        if (c + k_groups >= nchunk) {
            const int q_idx = c % k_groups;
            if (tree == kDtcWideS2) {
                if (q_idx == 0) {
#pragma unroll
                    for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                        for (int e = 0; e < 4; ++e) vh[cg][e] = acc[cg][e];
                }
            } else {
                if (q_idx == 0) {
#pragma unroll
                    for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                        for (int e = 0; e < 4; ++e) vh[cg][e] = acc[cg][e];
                } else {
#pragma unroll
                    for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                        for (int e = 0; e < 4; ++e) vh[cg][e] += acc[cg][e];
                }
            }
        }
    }
    if ((tree == kDtcWideOne || tree == kDtcWideTile) && nchunk < k_groups) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int e = 0; e < 4; ++e) vh[cg][e] += 0.0f;
    }
    if (tree == kDtcWideS2 && nchunk < 2) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[cg][e] = 0.0f;
    }

    pdl_launch_dependents();
    cp_wait<0>();
    __syncthreads();

    float* red0 = reinterpret_cast<float*>(smem);
    float* rw0 = red0 + (mt * 4 + hb) * 16 * BN;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        rw0[g * BN + cg * 8 + 2 * t] = vh[cg][0];
        rw0[g * BN + cg * 8 + 2 * t + 1] = vh[cg][1];
        rw0[(g + 8) * BN + cg * 8 + 2 * t] = vh[cg][2];
        rw0[(g + 8) * BN + cg * 8 + 2 * t + 1] = vh[cg][3];
    }
    if (tree == kDtcWideS2) {
        float* rw1 = red0 + RED_ELEMS + (mt * 4 + hb) * 16 * BN;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            rw1[g * BN + cg * 8 + 2 * t] = acc[cg][0];
            rw1[g * BN + cg * 8 + 2 * t + 1] = acc[cg][1];
            rw1[(g + 8) * BN + cg * 8 + 2 * t] = acc[cg][2];
            rw1[(g + 8) * BN + cg * 8 + 2 * t + 1] = acc[cg][3];
        }
    }
    __syncthreads();

    constexpr int HS = 16 * BN;
    for (int idx = tid; idx < R * BN; idx += NT) {
        const int lrow = idx / BN, lcol = idx - lrow * BN;
        if (lcol < nc && row0 + lrow < m.n_out) {
            const int mti = lrow >> 4, r16 = lrow & 15;
            const float* rr0 = red0 + ((mti * 4) * 16 + r16) * BN + lcol;
            float v;
            if (tree == kDtcWideS1) {
                v = ((rr0[0] + rr0[HS]) + rr0[2 * HS]) + rr0[3 * HS];
            } else if (tree == kDtcWideS2) {
                const float* rr1 = rr0 + RED_ELEMS;
                const float v0 = ((rr0[0] + rr0[HS]) + rr0[2 * HS]) + rr0[3 * HS];
                const float v1 = ((rr1[0] + rr1[HS]) + rr1[2 * HS]) + rr1[3 * HS];
                v = v0 + v1;
            } else {
                v = (rr0[0] + rr0[HS]) + (rr0[2 * HS] + rr0[3 * HS]);
            }
            m.y[(size_t) (col0 + lcol) * m.n_out + row0 + lrow] = dtc_w_out<TYPE>(v, m.w, m.n_out, row_bytes, row0 + lrow);
        }
    }
}
#endif

template<int TYPE, int MT, int NCG, int ST>
__global__ void __launch_bounds__(MT * 128) dense_tc_wide_ada_kernel(WideMat m0, WideMat m1, const uint8_t* __restrict__ x,
                                                                     int n_in, int ncols, int tree) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_wide_block<TYPE, MT, NCG, ST>((int) blockIdx.x, (int) blockIdx.y, smem, m0, m1, x, n_in, ncols, tree);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int TYPE, int MT, int NCG, int ST>
void launch_wide_cfg(WideMat m0, WideMat m1, const void* x, int n_in, int ncols, int tree, cudaStream_t s) {
    constexpr size_t smem = wide_smem_bytes<TYPE, MT, NCG, ST>();
    static_assert(smem <= 99 * 1024, "wide dense_tc tile exceeds 99 KB opt-in shared memory");
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && smem > 48 * 1024 && !attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(dense_tc_wide_ada_kernel<TYPE, MT, NCG, ST>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
            basalt::log::error("basalt", "dense_tc_wide: shared-memory opt-in failed");
            std::abort();
        }
        attr[dev].store(true, std::memory_order_release);
    }
    constexpr int R = 16 * MT;
    constexpr int BN = 8 * NCG;
    const int ntiles = (m0.n_out + R - 1) / R + (m1.n_out > 0 ? (m1.n_out + R - 1) / R : 0);
    const int gy = (ncols + BN - 1) / BN;
    launch_pdl(dense_tc_wide_ada_kernel<TYPE, MT, NCG, ST>, dim3((unsigned) ntiles, (unsigned) gy), dim3(MT * 128), smem, s,
               m0, m1, (const uint8_t*) x, n_in, ncols, tree);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_tc_wide: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<int TYPE>
void dispatch_wide(WideMat m0, WideMat m1, const void* x, int n_in, int ncols, int tree, cudaStream_t s) {
    const int total_out = m0.n_out + m1.n_out;
    // Narrow outputs use MT=1 (16 rows/CTA) and narrower BN at T <= 32 to fill more SMs.
    if (total_out <= 1024) {
        if (ncols <= 32) launch_wide_cfg<TYPE, 1, 2, 2>(m0, m1, x, n_in, ncols, tree, s);
        else launch_wide_cfg<TYPE, 1, 4, 2>(m0, m1, x, n_in, ncols, tree, s);
        return;
    }
    if (ncols <= 16) {
        launch_wide_cfg<TYPE, 2, 2, 2>(m0, m1, x, n_in, ncols, tree, s);
    } else if (ncols <= 32) {
        launch_wide_cfg<TYPE, 2, 4, 2>(m0, m1, x, n_in, ncols, tree, s);
    } else if (ncols <= 64) {
        if constexpr (wide_smem_bytes<TYPE, 4, 4, 2>() <= 99 * 1024)
            launch_wide_cfg<TYPE, 4, 4, 2>(m0, m1, x, n_in, ncols, tree, s);
        else
            launch_wide_cfg<TYPE, 3, 4, 2>(m0, m1, x, n_in, ncols, tree, s);
    } else if constexpr (TYPE == 8 || TYPE == 14 || TYPE == kNativeI8Row) {
        launch_wide_cfg<TYPE, 2, 6, 2>(m0, m1, x, n_in, ncols, tree, s);
    } else {
        launch_wide_cfg<TYPE, 4, 4, 2>(m0, m1, x, n_in, ncols, tree, s);
    }
}

}  // namespace

bool dense_tc_wide_ada_ok(int type, const void* w, const void* x, int n_in) noexcept {
    if (n_in <= 0 || n_in % 512 != 0 || ((uintptr_t) w & 15) != 0 || ((uintptr_t) x & 15) != 0) return false;
    return type == 8 || type == 12 || type == 13 || type == 14 || type == 23 || type == 21 || type == 11 || type == 42 ||
           type == kNativeI8Row;
}

void dense_tc_wide_ada_pair(int type, int tree, const void* w0, float* y0, int n_out0, const void* w1, float* y1,
                            int n_out1, const void* x, int n_in, int ncols, cudaStream_t s) {
    const WideMat m0{(const uint8_t*) w0, y0, n_out0}, m1{(const uint8_t*) w1, y1, n_out1};
    switch (type) {
        case 8: dispatch_wide<8>(m0, m1, x, n_in, ncols, tree, s); break;
        case 12: dispatch_wide<12>(m0, m1, x, n_in, ncols, tree, s); break;
        case 13: dispatch_wide<13>(m0, m1, x, n_in, ncols, tree, s); break;
        case 14: dispatch_wide<14>(m0, m1, x, n_in, ncols, tree, s); break;
        case 23: dispatch_wide<23>(m0, m1, x, n_in, ncols, tree, s); break;
        case 21: dispatch_wide<21>(m0, m1, x, n_in, ncols, tree, s); break;
        case 11: dispatch_wide<11>(m0, m1, x, n_in, ncols, tree, s); break;
        case 42: dispatch_wide<42>(m0, m1, x, n_in, ncols, tree, s); break;
        case kNativeI8Row: dispatch_wide<kNativeI8Row>(m0, m1, x, n_in, ncols, tree, s); break;
        default:
            basalt::log::error("basalt", "dense_tc_wide: unsupported type %d", type);
            std::exit(1);
    }
}

void dense_tc_wide_ada(int type, int tree, const void* w, const void* x, float* y, int n_in, int n_out, int ncols,
                       cudaStream_t s) {
    dense_tc_wide_ada_pair(type, tree, w, y, n_out, w, y, 0, x, n_in, ncols, s);
}

}  // namespace basalt::kernels
