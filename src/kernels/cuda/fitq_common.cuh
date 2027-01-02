// src/kernels/cuda/fitq_common.cuh - header-only device helpers for FITQ 2.0 CUDA kernels (no __global__ definitions).
#pragma once

#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

constexpr int kHad = 128;

static __device__ __constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct FitqDevDesc {
    int mode_id, V, L, kS_c, f_bits, sc, delta, W;
    float centre;
};

static __device__ __constant__ FitqDevDesc kDevCodes[15] = {
    {19, 16, 32,  8, 0, 1, 0,  4,   1.5f},
    {17, 16, 32, 12, 0, 1, 0,  6,   1.0f},
    {16,  8, 32,  8, 0, 1, 0,  8,   7.5f},
    { 1,  8, 32, 10, 0, 1, 0, 10,  15.0f},
    { 1,  8, 32, 12, 0, 1, 0, 12,  15.0f},
    { 1,  4, 32,  7, 0, 1, 0, 14,  15.0f},
    { 2,  4, 32,  8, 0, 1, 0, 16,  22.5f},
    { 2,  4, 32, 10, 0, 1, 0, 20,  22.5f},
    { 1,  4, 32,  8, 1, 1, 8, 24,  19.0f},
    { 1,  4, 24,  6, 2, 1, 4, 28,  21.0f},
    { 2,  4, 32,  8, 2, 1, 4, 32,  28.5f},
    { 2,  4, 32, 10, 2, 1, 4, 36,  28.5f},
    { 2,  4, 32,  8, 3, 4, 7, 40, 114.5f},
    { 2,  4, 24,  6, 4, 3, 4, 44,  97.5f},
    { 3,  4, 32,  8, 4, 3, 4, 48, 120.0f},
};

struct FitqExpertTailDev {
    const float* gu_s_row;
    const float* dn_s_row;
    const uint32_t* gu_sign_in;
    const uint32_t* gu_sign_out;
    const uint32_t* dn_sign_in;
    const uint32_t* dn_sign_out;
    float unit_gu;
    float unit_d;
};

__device__ __forceinline__ size_t align16_dev(size_t n) { return (n + 15u) & ~size_t(15u); }
__device__ __forceinline__ size_t sign_bytes_dev(int n) { return align16_dev((size_t) ((n + 31) / 32) * 4u); }

__device__ __forceinline__ FitqExpertTailDev fitq_expert_tail_dev(const uint8_t* tail, int n_embd, int n_ff) {
    FitqExpertTailDev t{};
    size_t off = 0;
    t.gu_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) (2 * n_ff) * 4u);
    t.dn_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) n_embd * 4u);
    t.gu_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    t.gu_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(2 * n_ff);
    t.dn_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_ff);
    t.dn_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    const float* units = reinterpret_cast<const float*>(tail + off);
    t.unit_gu = units[0];
    t.unit_d = units[1];
    return t;
}

template <int CodeIdx>
struct FitqTraits;

#define DEF_FQ_TRAITS(IDX, MODE, VV, LL, KSC, FB, SC, DD, WW, CEN, XOR8) \
    template <> struct FitqTraits<IDX> {                                 \
        static constexpr int mode = MODE;                                \
        static constexpr int V = VV;                                     \
        static constexpr int L = LL;                                     \
        static constexpr int kS_c = KSC;                                 \
        static constexpr int f_bits = FB;                                \
        static constexpr int sc = SC;                                    \
        static constexpr int delta = DD;                                 \
        static constexpr int W = WW;                                     \
        static constexpr int n_steps = 256 / VV;                         \
        static constexpr int wc = (n_steps * KSC + 31) / 32;             \
        static constexpr int B = n_steps * KSC;                          \
        static constexpr float centre = CEN;                             \
        static constexpr bool xor_s8 = XOR8;                             \
        static constexpr float c_eff = XOR8 ? (CEN - 128.0f) : CEN;      \
    };

DEF_FQ_TRAITS(0,  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, false)
DEF_FQ_TRAITS(1,  17, 16, 32, 12, 0, 1, 0,  6,   1.0f, false)
DEF_FQ_TRAITS(2,  16,  8, 32,  8, 0, 1, 0,  8,   7.5f, false)
DEF_FQ_TRAITS(3,   1,  8, 32, 10, 0, 1, 0, 10,  15.0f, false)
DEF_FQ_TRAITS(4,   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, false)
DEF_FQ_TRAITS(5,   1,  4, 32,  7, 0, 1, 0, 14,  15.0f, false)
DEF_FQ_TRAITS(6,   2,  4, 32,  8, 0, 1, 0, 16,  22.5f, false)
DEF_FQ_TRAITS(7,   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, false)
DEF_FQ_TRAITS(8,   1,  4, 32,  8, 1, 1, 8, 24,  19.0f, false)
DEF_FQ_TRAITS(9,   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, false)
DEF_FQ_TRAITS(10,  2,  4, 32,  8, 2, 1, 4, 32,  28.5f, false)
DEF_FQ_TRAITS(11,  2,  4, 32, 10, 2, 1, 4, 36,  28.5f, false)
DEF_FQ_TRAITS(12,  2,  4, 32,  8, 3, 4, 7, 40, 114.5f, true)
DEF_FQ_TRAITS(13,  2,  4, 24,  6, 4, 3, 4, 44,  97.5f, true)
DEF_FQ_TRAITS(14,  3,  4, 32,  8, 4, 3, 4, 48, 120.0f, true)
#undef DEF_FQ_TRAITS

__device__ __forceinline__ float sign_mul_dev(const uint32_t* bits, int i) {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i(int32_t v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

// Normalized Sylvester Hadamard-128 split into warp-shuffle H_32 and cross-warp 4-way butterfly (1 barrier total).
__device__ __forceinline__ float hadamard128_h32(float v, int tx) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float b = __shfl_xor_sync(0xFFFFFFFFu, v, len);
        v = (tx & len) ? (b - v) : (v + b);
    }
    return v;
}

__device__ __forceinline__ float hadamard128_h4_from_sm(const float* sm, int tx) {
    const int lane = tx & 31;
    const float a0 = sm[lane], a1 = sm[lane + 32], a2 = sm[lane + 64], a3 = sm[lane + 96];
    const float u0 = (tx & 32) ? (a0 - a1) : (a0 + a1);
    const float u1 = (tx & 32) ? (a2 - a3) : (a2 + a3);
    const float res = (tx & 64) ? (u0 - u1) : (u0 + u1);
    return res * 0.08838834764831844f;   // 1.0f / sqrtf(128.0f)
}

__device__ __forceinline__ float hadamard128_reg(float v, float* sm, int tx) {
    sm[tx] = hadamard128_h32(v, tx);
    __syncthreads();
    return hadamard128_h4_from_sm(sm, tx);
}

// In-place normalized Sylvester Hadamard-128 (preserves sm[] output semantics for callers reading sm afterwards).
__device__ __forceinline__ void hadamard128_smem(float* sm, int tx) {
    const float r = hadamard128_reg(sm[tx], sm, tx);
    __syncthreads();
    sm[tx] = r;
    __syncthreads();
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q2_dev(uint32_t x) {
    return (x & 0x0F0F0F0Fu) + ((x >> 4) & 0x0F0F0F0Fu);
}

template <bool Enable>
struct FitqFine3Lane {
    __device__ __forceinline__ explicit FitqFine3Lane(int) {}
};

template <>
struct FitqFine3Lane<true> {
    int fa_src0, fb_src0, fa_sh, fb_sh;
    uint32_t fa_mask, fb_mask;

    __device__ __forceinline__ explicit FitqFine3Lane(int lane) {
        const int g = lane >> 3, s = lane & 7;
        fa_src0 = 3 * g + ((s < 6) ? (s >> 1) : (s - 6));
        fb_src0 = 3 * g + ((s == 6) ? 1 : 2);
        fa_sh = (s < 6) ? ((s & 1) * 3) : (s == 6 ? 6 : 7);
        fb_sh = (s == 6) ? 4 : 5;
        fa_mask = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
        fb_mask = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
    }
};

template <bool Separate>
struct FitqStep1Lane {
    __device__ __forceinline__ explicit FitqStep1Lane(int, int, int) {}
    __device__ __forceinline__ int get_wi1(int wi0) const { return wi0 ^ 8; }
    __device__ __forceinline__ int get_lwi1(int lwi0) const { return lwi0 ^ 8; }
    __device__ __forceinline__ int get_off1(int off0) const { return off0; }
};

template <>
struct FitqStep1Lane<true> {
    int wi1, lwi1, off1;

    __device__ __forceinline__ FitqStep1Lane(int w, int lw, int o) : wi1(w), lwi1(lw), off1(o) {}
    __device__ __forceinline__ int get_wi1(int) const { return wi1; }
    __device__ __forceinline__ int get_lwi1(int) const { return lwi1; }
    __device__ __forceinline__ int get_off1(int) const { return off1; }
};

// Per-lane precomputed indices for register-only warp-shuffle V=4 decoding (steps lane and lane+32).
template <int CodeIdx, bool Enable = (CodeIdx >= 5)>
struct FitqV4Lane {
    __device__ __forceinline__ explicit FitqV4Lane(int) {}
};

template <int CodeIdx>
struct FitqV4Lane<CodeIdx, true>
    : private FitqFine3Lane<FitqTraits<CodeIdx>::f_bits == 3>,
      private FitqStep1Lane<!(FitqTraits<CodeIdx>::kS_c == 8 && FitqTraits<CodeIdx>::L == 32 &&
                              FitqTraits<CodeIdx>::wc == 16)> {
    using T = FitqTraits<CodeIdx>;
    static constexpr bool kByteAlignedStep = (T::kS_c == 8 && T::L == 32 && T::wc == 16);
    using Fine3Base = FitqFine3Lane<T::f_bits == 3>;
    using Step1Base = FitqStep1Lane<!kByteAlignedStep>;

    int wi0, lwi0, off0;
    uint32_t k0, k1;

    __device__ __forceinline__ static int step_s(int step) {
        int s = (step + 1) * T::kS_c - T::L;
        if (s < 0) s += T::B;
        return s;
    }

    __device__ __forceinline__ explicit FitqV4Lane(int lane)
        : Fine3Base(lane),
          Step1Base(step_s(lane + 32) >> 5,
                    ((step_s(lane + 32) >> 5) + 1 < T::wc) ? ((step_s(lane + 32) >> 5) + 1) : 0,
                    step_s(lane + 32) & 31) {
        const int s0 = step_s(lane);
        wi0 = s0 >> 5;
        lwi0 = (wi0 + 1 < T::wc) ? (wi0 + 1) : 0;
        off0 = s0 & 31;
        const int ph = lane & 3;
        k0 = kK0[ph];
        k1 = kK1[ph];
    }

    // Direct index variant for W > 32 (separate wc/wf loads, wf_off == 0) to keep bcda09d36's CodeIdx 14 schedule.
    template <int Half>
    __device__ __forceinline__ uint32_t fine_step_direct(uint32_t wf_reg, int t) const {
        constexpr uint32_t M = 0xFFFFFFFFu;
        if constexpr (T::f_bits == 0) {
            return 0u;
        } else if constexpr (T::f_bits == 1) {
            return (__shfl_sync(M, wf_reg, t >> 3) >> (t & 7)) & 0x01010101u;
        } else if constexpr (T::f_bits == 2) {
            const uint32_t u = __shfl_sync(M, wf_reg, t >> 2);
            return __funnelshift_r(u, u, (uint32_t) ((2 * (t & 3) - 2) & 31)) & 0x0C0C0C0Cu;
        } else if constexpr (T::f_bits == 4) {
            return (__shfl_sync(M, wf_reg, t >> 1) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        } else {
            const uint32_t ua = __shfl_sync(M, wf_reg, this->fa_src0 + Half * 12);
            const uint32_t ub = __shfl_sync(M, wf_reg, this->fb_src0 + Half * 12);
            return ((ua >> this->fa_sh) & this->fa_mask) | ((ub >> this->fb_sh) & this->fb_mask);
        }
    }

    template <int Half>
    __device__ __forceinline__ uint32_t fine_step(uint32_t wf_reg, int lane, int wf_off = 0) const {
        constexpr uint32_t M = 0xFFFFFFFFu;
        const int t = lane + Half * 32;
        if constexpr (T::f_bits == 0) {
            return 0u;
        } else if constexpr (T::f_bits == 1) {
            return (__shfl_sync(M, wf_reg, wf_off + (t >> 3)) >> (lane & 7)) & 0x01010101u;
        } else if constexpr (T::f_bits == 2) {
            const uint32_t u = __shfl_sync(M, wf_reg, wf_off + (t >> 2));
            return __funnelshift_r(u, u, (uint32_t) ((2 * (lane & 3) - 2) & 31)) & 0x0C0C0C0Cu;
        } else if constexpr (T::f_bits == 4) {
            return (__shfl_sync(M, wf_reg, wf_off + (t >> 1)) >> (4 * (lane & 1))) & 0x0F0F0F0Fu;
        } else {
            const uint32_t ua = __shfl_sync(M, wf_reg, wf_off + this->fa_src0 + Half * 12);
            const uint32_t ub = __shfl_sync(M, wf_reg, wf_off + this->fb_src0 + Half * 12);
            return ((ua >> this->fa_sh) & this->fa_mask) | ((ub >> this->fb_sh) & this->fb_mask);
        }
    }

    template <bool ApplyXor = true>
    __device__ __forceinline__ uint32_t pack_step(uint32_t st, uint32_t fw) const {
        using T = FitqTraits<CodeIdx>;
        const uint32_t A = st * k0;
        uint32_t cw;
        if constexpr (T::mode == 1) {
            cw = q2_dev(A);
        } else if constexpr (T::mode == 2) {
            const uint32_t Bw = st * k1;
            cw = q2_dev(A) + (Bw & 0x0F0F0F0Fu);
        } else {
            const uint32_t Bw = st * k1;
            cw = q2_dev(A) + q2_dev(Bw);
        }
        uint32_t p;
        if constexpr (T::f_bits == 0) {
            p = cw;
        } else if constexpr (T::f_bits == 2 && T::sc == 1) {
            // f_bits == 2 (delta=4): fw is already scaled by 4 in fine_step.
            p = cw + fw;
        } else {
            p = (uint32_t) T::sc * cw + (uint32_t) T::delta * fw;
        }
        if constexpr (ApplyXor && T::xor_s8) p ^= 0x80808080u;
        return p;
    }

    // Decodes half of a 16x16 tile (rows 8*Half + (lane>>2), cols 4*(lane&3)+0..3) as unsigned packed bytes.
    template <int Half>
    __device__ __forceinline__ uint32_t decode_tile_half(const uint32_t* w, int lane) const {
        using T = FitqTraits<CodeIdx>;
        constexpr uint32_t M = 0xFFFFFFFFu;
        const int wi = (Half == 0) ? wi0 : this->get_wi1(wi0);
        const int lwi = (Half == 0) ? lwi0 : this->get_lwi1(lwi0);
        const int off = (Half == 0) ? off0 : this->get_off1(off0);
        if constexpr (T::W <= 32) {
            const uint32_t w_reg = (T::W == 32 || lane < T::W) ? __ldcs(w + lane) : 0u;
            uint32_t st = __funnelshift_l(__shfl_sync(M, w_reg, lwi), __shfl_sync(M, w_reg, wi), off);
            if constexpr (T::L == 24) st >>= 8;
            return pack_step<false>(st, fine_step<Half>(w_reg, lane, T::wc));
        } else {
            const uint32_t wc_reg = (lane < T::wc) ? __ldcs(w + lane) : 0u;
            uint32_t wf_reg = 0u;
            if constexpr (T::f_bits > 0) {
                wf_reg = (lane < (T::W - T::wc)) ? __ldcs(w + T::wc + lane) : 0u;
            }
            uint32_t st = __funnelshift_l(__shfl_sync(M, wc_reg, lwi), __shfl_sync(M, wc_reg, wi), off);
            if constexpr (T::L == 24) st >>= 8;
            return pack_step<false>(st, fine_step_direct<Half>(wf_reg, lane + Half * 32));
        }
    }

    __device__ __forceinline__ void decode_from_reg(uint32_t wc_reg, uint32_t wf_reg, int lane,
                                                    int base_off, int wf_off, uint32_t& out0, uint32_t& out1) const {
        using T = FitqTraits<CodeIdx>;
        constexpr uint32_t M = 0xFFFFFFFFu;
        // __funnelshift_l(lo, hi, shift) computes (hi << shift) | (lo >> (32 - shift)).
        uint32_t st0 = __funnelshift_l(__shfl_sync(M, wc_reg, base_off + lwi0),
                                       __shfl_sync(M, wc_reg, base_off + wi0), off0);
        uint32_t st1 = __funnelshift_l(__shfl_sync(M, wc_reg, base_off + this->get_lwi1(lwi0)),
                                       __shfl_sync(M, wc_reg, base_off + this->get_wi1(wi0)), this->get_off1(off0));
        if constexpr (T::L == 24) {
            st0 >>= 8;
            st1 >>= 8;
        }
        out0 = pack_step(st0, fine_step<0>(wf_reg, lane, wf_off));
        out1 = pack_step(st1, fine_step<1>(wf_reg, lane, wf_off));
    }

    __device__ __forceinline__ void decode_tile(const uint32_t* w, int lane, uint32_t& out0, uint32_t& out1) const {
        using T = FitqTraits<CodeIdx>;
        // Use streaming __ldcs on weights so single-pass tile reads do not evict reused activations.
        if constexpr (T::W <= 32) {
            const uint32_t w_reg = (T::W == 32 || lane < T::W) ? __ldcs(w + lane) : 0u;
            decode_from_reg(w_reg, w_reg, lane, 0, T::wc, out0, out1);
        } else {
            constexpr uint32_t M = 0xFFFFFFFFu;
            const uint32_t wc_reg = (lane < T::wc) ? __ldcs(w + lane) : 0u;
            uint32_t wf_reg = 0u;
            if constexpr (T::f_bits > 0) {
                wf_reg = (lane < (T::W - T::wc)) ? __ldcs(w + T::wc + lane) : 0u;
            }
            uint32_t st0 = __funnelshift_l(__shfl_sync(M, wc_reg, lwi0), __shfl_sync(M, wc_reg, wi0), off0);
            uint32_t st1 = __funnelshift_l(__shfl_sync(M, wc_reg, this->get_lwi1(lwi0)),
                                           __shfl_sync(M, wc_reg, this->get_wi1(wi0)), this->get_off1(off0));
            if constexpr (T::L == 24) {
                st0 >>= 8;
                st1 >>= 8;
            }
            out0 = pack_step(st0, fine_step_direct<0>(wf_reg, lane));
            out1 = pack_step(st1, fine_step_direct<1>(wf_reg, lane + 32));
        }
    }

    template <int Lo, int Hi>
    __device__ __forceinline__ static uint32_t shfl3(uint32_t w0, uint32_t w1, uint32_t w2, int idx) {
        constexpr uint32_t M = 0xFFFFFFFFu;
        if constexpr (Hi < 32) {
            return __shfl_sync(M, w0, idx);
        } else if constexpr (Lo >= 32 && Hi < 64) {
            return __shfl_sync(M, w1, idx - 32);
        } else if constexpr (Lo >= 64) {
            return __shfl_sync(M, w2, idx - 64);
        } else if constexpr (Hi < 64) {
            const uint32_t a = __shfl_sync(M, w0, idx & 31);
            const uint32_t b = __shfl_sync(M, w1, idx & 31);
            return (idx < 32) ? a : b;
        } else {
            const uint32_t a = __shfl_sync(M, w1, idx & 31);
            const uint32_t b = __shfl_sync(M, w2, idx & 31);
            return (idx < 64) ? a : b;
        }
    }

    template <int Base, int Half>
    __device__ __forceinline__ uint32_t fine_step_3reg(uint32_t w0, uint32_t w1, uint32_t w2, int lane) const {
        if constexpr (T::f_bits == 0) {
            return 0u;
        } else if constexpr (T::f_bits == 1) {
            constexpr int Lo = Base + Half * 4;
            constexpr int Hi = Lo + 3;
            return (shfl3<Lo, Hi>(w0, w1, w2, Lo + (lane >> 3)) >> (lane & 7)) & 0x01010101u;
        } else if constexpr (T::f_bits == 2) {
            constexpr int Lo = Base + Half * 8;
            constexpr int Hi = Lo + 7;
            const uint32_t u = shfl3<Lo, Hi>(w0, w1, w2, Lo + (lane >> 2));
            return __funnelshift_r(u, u, (uint32_t) ((2 * (lane & 3) - 2) & 31)) & 0x0C0C0C0Cu;
        } else if constexpr (T::f_bits == 4) {
            constexpr int Lo = Base + Half * 16;
            constexpr int Hi = Lo + 15;
            const int idx = Lo + (lane >> 1);
            return (shfl3<Lo, Hi>(w0, w1, w2, idx) >> (4 * (lane & 1))) & 0x0F0F0F0Fu;
        } else {
            constexpr int Lo = Base + Half * 12;
            constexpr int Hi = Lo + 11;
            const uint32_t ua = shfl3<Lo, Hi>(w0, w1, w2, Lo + this->fa_src0);
            const uint32_t ub = shfl3<Lo, Hi>(w0, w1, w2, Lo + this->fb_src0);
            return ((ua >> this->fa_sh) & this->fa_mask) | ((ub >> this->fb_sh) & this->fb_mask);
        }
    }

    template <int TileBase>
    __device__ __forceinline__ void decode_tile_from_3reg(uint32_t w0, uint32_t w1, uint32_t w2, int lane,
                                                          uint32_t& out0, uint32_t& out1) const {
        constexpr int c_hi = TileBase + T::wc - 1;
        uint32_t st0 = __funnelshift_l(shfl3<TileBase, c_hi>(w0, w1, w2, TileBase + lwi0),
                                       shfl3<TileBase, c_hi>(w0, w1, w2, TileBase + wi0), off0);
        uint32_t st1 = __funnelshift_l(shfl3<TileBase, c_hi>(w0, w1, w2, TileBase + this->get_lwi1(lwi0)),
                                       shfl3<TileBase, c_hi>(w0, w1, w2, TileBase + this->get_wi1(wi0)),
                                       this->get_off1(off0));
        if constexpr (T::L == 24) {
            st0 >>= 8;
            st1 >>= 8;
        }
        out0 = pack_step(st0, fine_step_3reg<TileBase + T::wc, 0>(w0, w1, w2, lane));
        out1 = pack_step(st1, fine_step_3reg<TileBase + T::wc, 1>(w0, w1, w2, lane));
    }

    __device__ __forceinline__ void decode_pair_from_3reg(uint32_t w0, uint32_t w1, uint32_t w2, int lane,
                                                          uint32_t (&a)[4]) const {
        decode_tile_from_3reg<0>(w0, w1, w2, lane, a[0], a[1]);
        decode_tile_from_3reg<T::W>(w0, w1, w2, lane, a[2], a[3]);
    }

    __device__ __forceinline__ void decode_pair(const uint32_t* w_kt0, int lane, uint32_t (&a)[4]) const {
        using T = FitqTraits<CodeIdx>;
        if constexpr (T::W <= 16) {
            const uint32_t w_both = (T::W == 16 || lane < 2 * T::W) ? __ldcs(w_kt0 + lane) : 0u;
            decode_from_reg(w_both, w_both, lane, 0, T::wc, a[0], a[1]);
            decode_from_reg(w_both, w_both, lane, T::W, T::W + T::wc, a[2], a[3]);
        } else if constexpr (T::W <= 32) {
            const uint32_t w0 = (T::W == 32 || lane < T::W) ? __ldcs(w_kt0 + lane) : 0u;
            const uint32_t w1 = (T::W == 32 || lane < T::W) ? __ldcs(w_kt0 + T::W + lane) : 0u;
            decode_from_reg(w0, w0, lane, 0, T::wc, a[0], a[1]);
            decode_from_reg(w1, w1, lane, 0, T::wc, a[2], a[3]);
        } else {
            decode_tile(w_kt0, lane, a[0], a[1]);
            decode_tile(w_kt0 + T::W, lane, a[2], a[3]);
        }
    }
};

template <int CodeIdx, bool Enable = (CodeIdx < 5)>
struct FitqLoLane {
    __device__ __forceinline__ explicit FitqLoLane(int) {}
};

// Register-only warp-shuffle decoder for V=16 (CodeIdx 0..1) and V=8 (CodeIdx 2..4), producing
// m16n8k32 A-fragments directly from 1 coalesced warp load of 2*T::W (<= 24) words with zero SMEM.
template <int CodeIdx>
struct FitqLoLane<CodeIdx, true> {
    uint32_t idx;   // packed: wi0[0..7], off0[8..15], wi1[16..23], off1[24..31]
    uint32_t K;
    uint32_t qi;

    __device__ __forceinline__ explicit FitqLoLane(int lane) {
        using T = FitqTraits<CodeIdx>;
        const int gid = lane >> 2, tid = lane & 3;
        const int t0 = (T::V == 16) ? gid : (2 * gid + (tid >> 1));
        const int t1 = (T::V == 16) ? (gid + 8) : (t0 + 16);
        qi = (uint32_t) ((T::V == 16) ? tid : (tid & 1));
        int s0 = (t0 + 1) * T::kS_c - T::L;
        if (s0 < 0) s0 += T::B;
        int s1 = (t1 + 1) * T::kS_c - T::L;
        if (s1 < 0) s1 += T::B;
        idx = (uint32_t) (s0 >> 5) | ((uint32_t) (s0 & 31) << 8) |
              ((uint32_t) (s1 >> 5) << 16) | ((uint32_t) (s1 & 31) << 24);
        const int ph = t0 & 3;
        K = (T::mode == 1 && qi != 0) ? kK1[ph] : kK0[ph];
    }

    __device__ __forceinline__ uint32_t pack_lo(uint32_t st) const {
        using T = FitqTraits<CodeIdx>;
        const uint32_t A = st * K;
        if constexpr (T::mode == 1) {
            return q2_dev(A);
        } else if constexpr (T::mode == 16) {
            return qi ? ((A >> 4) & 0x0F0F0F0Fu) : (A & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 17) {
            const uint32_t S = A - ((A >> 1) & 0x55555555u);
            return (S >> (2 * qi)) & 0x03030303u;
        } else {
            return (A >> (2 * qi)) & 0x03030303u;
        }
    }

    __device__ __forceinline__ void decode_from_reg(uint32_t w_both, int wbase, uint32_t& out0, uint32_t& out1) const {
        using T = FitqTraits<CodeIdx>;
        const int wi0 = (int) (idx & 0xFFu);
        const int off0 = (int) ((idx >> 8) & 0xFFu);
        const int wi1 = (int) ((idx >> 16) & 0xFFu);
        const int off1 = (int) (idx >> 24);
        const int lwi0 = (wi0 + 1 < T::wc) ? (wi0 + 1) : 0;
        const int lwi1 = (wi1 + 1 < T::wc) ? (wi1 + 1) : 0;
        const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, w_both, wbase + wi0);
        const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, w_both, wbase + lwi0);
        const uint32_t st0 = __funnelshift_l(lo0, hi0, off0);
        const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, w_both, wbase + wi1);
        const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, w_both, wbase + lwi1);
        const uint32_t st1 = __funnelshift_l(lo1, hi1, off1);
        out0 = pack_lo(st0);
        out1 = pack_lo(st1);
    }

    // Decodes half of a 16x16 tile (rows 8*Half + (lane>>2), cols 4*(lane&3)+0..3) as unsigned packed bytes.
    template <int Half>
    __device__ __forceinline__ uint32_t decode_tile_half(const uint32_t* w, int lane) const {
        using T = FitqTraits<CodeIdx>;
        const uint32_t w_reg = (lane < T::W) ? __ldcs(w + lane) : 0u;
        const int wi = (Half == 0) ? (int) (idx & 0xFFu) : (int) ((idx >> 16) & 0xFFu);
        const int off = (Half == 0) ? (int) ((idx >> 8) & 0xFFu) : (int) (idx >> 24);
        const int lwi = (wi + 1 < T::wc) ? (wi + 1) : 0;
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg, wi);
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg, lwi);
        const uint32_t st = __funnelshift_l(lo, hi, off);
        return pack_lo(st);
    }

    __device__ __forceinline__ void decode_pair(const uint32_t* w_kt0, int lane, uint32_t (&a)[4]) const {
        using T = FitqTraits<CodeIdx>;
        const uint32_t w_both = (lane < 2 * T::W) ? __ldcs(w_kt0 + lane) : 0u;
        decode_from_reg(w_both, 0, a[0], a[1]);
        decode_from_reg(w_both, T::W, a[2], a[3]);
    }
};

__device__ __forceinline__ int group_of_entry(const int32_t* grp_start, int ng, int e) {
    int lo = 0, hi = ng;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (grp_start[mid + 1] <= e) lo = mid + 1;
        else if (grp_start[mid] > e) hi = mid;
        else return mid;
    }
    return -1;
}

}  // namespace basalt::kernels::fitq_dev
