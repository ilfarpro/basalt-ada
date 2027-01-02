// src/models/deepseek41/dspark_markov.cu - fused Markov gather, confidence, bias and argmax kernels for the
// DSpark drafter (see dspark_kernels.hpp).
#include "basalt/throw.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMarkovRank = 256;
constexpr int kMaxMarkovBlocks = 512;
constexpr int kRescoreMarkovBlocks = 128;

constexpr size_t al256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct MarkovW2Q4View {
    const uint32_t* q4;
    const half2* gm;
    const float* err_norm;
};

struct MarkovW2Q4MutView {
    uint32_t* q4;
    half2* gm;
    float* err_norm;
};

inline size_t w2_q4_q_bytes(int n_vocab) { return al256((size_t) n_vocab * 32u * sizeof(uint32_t)); }
inline size_t w2_q4_gm_bytes(int n_vocab) { return al256((size_t) n_vocab * 4u * sizeof(half2)); }
inline size_t w2_q4_err_bytes(int n_vocab) { return al256((size_t) n_vocab * sizeof(float)); }

inline MarkovW2Q4View w2_q4_view(const void* buf, int n_vocab) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    const size_t qb = w2_q4_q_bytes(n_vocab);
    const size_t gb = w2_q4_gm_bytes(n_vocab);
    return {reinterpret_cast<const uint32_t*>(p),
            reinterpret_cast<const half2*>(p + qb),
            reinterpret_cast<const float*>(p + qb + gb)};
}

inline MarkovW2Q4MutView w2_q4_mut_view(void* buf, int n_vocab) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    const size_t qb = w2_q4_q_bytes(n_vocab);
    const size_t gb = w2_q4_gm_bytes(n_vocab);
    return {reinterpret_cast<uint32_t*>(p),
            reinterpret_cast<half2*>(p + qb),
            reinterpret_cast<float*>(p + qb + gb)};
}

__device__ __forceinline__ uint32_t f2ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ord2f(uint32_t o) {
    if (o == 0u) return -INFINITY;
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(u);
}

struct FusedMarkovWs {
    float val[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    int32_t idx[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    alignas(16) uint16_t w1_row[kDsparkMaxBatchSlots][kMarkovRank];
    unsigned done;
    unsigned lb_ord;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void stage_w1_row_warp(const uint16_t* __restrict__ w1, int32_t tok, int lane,
                                                  uint16_t* __restrict__ dst) {
    reinterpret_cast<uint4*>(dst)[lane] =
        *reinterpret_cast<const uint4*>(w1 + (size_t) tok * kMarkovRank + lane * 8);
}

__device__ __forceinline__ void load_staged_w1_lane(const uint16_t* __restrict__ row, int lane, float (&pr)[8]) {
    const uint4 w1q = *reinterpret_cast<const uint4*>(row + lane * 8);
    const uint32_t w1w[4] = {w1q.x, w1q.y, w1q.z, w1q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pr[2 * j] = __uint_as_float(w1w[j] << 16);
        pr[2 * j + 1] = __uint_as_float(w1w[j] & 0xffff0000u);
    }
}

__device__ __forceinline__ float dot_bf16_u4(const uint4& q, const float (&pr)[8]) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * pr[2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * pr[2 * j + 1];
    }
    return warp_sum(s);
}

__device__ __forceinline__ float dot_bf16_u4_ptr(const uint4& q, const float* __restrict__ p) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * p[2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * p[2 * j + 1];
    }
    return warp_sum(s);
}

__device__ __forceinline__ void unpack_bf16_u4(const uint4& q, float (&wv)[8]) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[2 * j] = __uint_as_float(words[j] << 16);
        wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
}

__device__ __forceinline__ void finalize_batch_argmax(const float (&sv)[kDsparkMaxBatchSlots][8],
                                                      const int32_t (&si)[kDsparkMaxBatchSlots][8], int n_slots,
                                                      int warp, int lane, const uint16_t* __restrict__ w1_next,
                                                      int32_t* __restrict__ dtok_batch, int tok_stride, int step_i,
                                                      FusedMarkovWs* __restrict__ ws, bool& last) {
    if (warp < n_slots) {
        const int s = warp;
        float bvs = lane < 8 ? sv[s][lane] : -INFINITY;
        int bis = lane < 8 ? si[s][lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
            const int oi = __shfl_down_sync(0xffffffffu, bis, o);
            if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
        }
        if (lane == 0) {
            ws->val[s][blockIdx.x] = bvs;
            ws->idx[s][blockIdx.x] = bis;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || warp >= n_slots) return;
    __threadfence();
    const int s = warp;
    float bvs = -INFINITY;
    int bis = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[s][b];
        const int i_b = *(volatile int32_t*) &ws->idx[s][b];
        if (argmax_better(v_b, i_b, bvs, bis)) bvs = v_b, bis = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
        const int oi = __shfl_down_sync(0xffffffffu, bis, o);
        if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bis == 0x7fffffff ? 0 : bis, 0);
    if (lane == 0) dtok_batch[(size_t) s * tok_stride + step_i + 1] = pick;
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[s]);
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

// Precomputes per-lane partial sums of conf_w[0..n_hidden) . hcout[s, i] so the fused Markov kernel completes
// confidence with the exact same floating-point accumulation order as k_conf / k_conf_batch.
__global__ void __launch_bounds__(256) k_conf_h(const float* __restrict__ w, const float* __restrict__ hcout,
                                                int h_rows_per_slot, int n_hidden, int conf_stride,
                                                float* __restrict__ conf_hp) {
    const int i = (int) blockIdx.x, s = (int) blockIdx.y;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + i) * n_hidden;
    float acc = 0.f;
    for (int j = (int) threadIdx.x; j < n_hidden; j += 256) acc += w[j] * h[j];
    conf_hp[((size_t) s * conf_stride + i) * kMarkovRank + threadIdx.x] = acc;
}

__global__ void __launch_bounds__(32) k_markov_stage_w1(const uint16_t* __restrict__ w1,
                                                        const int32_t* __restrict__ dtok, int tok_stride, int step_i,
                                                        FusedMarkovWs* __restrict__ ws) {
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int32_t tok = dtok[(size_t) s * tok_stride + step_i];
    stage_w1_row_warp(w1, tok, lane, ws->w1_row[s]);
}

__global__ void __launch_bounds__(256) k_build_w2_q4(const uint16_t* __restrict__ w2, int n_vocab,
                                                    uint32_t* __restrict__ q4_out, half2* __restrict__ gm_out,
                                                    float* __restrict__ err_out) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int v = (int) blockIdx.x * 8 + warp;
    if (v >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8);
    float vals[8];
    unpack_bf16_u4(q, vals);
    float mn = vals[0], mx = vals[0];
    bool all_fin = isfinite(vals[0]);
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mn = fminf(mn, vals[j]);
        mx = fmaxf(mx, vals[j]);
        all_fin = all_fin && isfinite(vals[j]);
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const float sc = (mx > mn) ? (mx - mn) * (1.0f / 15.0f) : 0.0f;
    const half2 hgm = __floats2half2_rn(sc, mn);
    const float h_sc = __low2float(hgm);
    const float h_mn = __high2float(hgm);
    const bool g_ok = all_fin && isfinite(h_sc) && isfinite(h_mn) && (mx <= mn || h_sc > 0.0f);
    uint32_t qw = 0u;
    float e2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qi = (h_sc > 0.0f) ? __float2int_rn((vals[j] - h_mn) / h_sc) : 0;
        qi = max(0, min(15, qi));
        qw |= ((uint32_t) qi) << (4 * j);
        const float dv = fmaf(h_sc, (float) qi, h_mn);
        const float d = vals[j] - dv;
        e2 = fmaf(d, d, e2);
    }
    q4_out[(size_t) v * 32 + lane] = qw;
    if ((lane & 7) == 0) gm_out[(size_t) v * 4 + (lane >> 3)] = hgm;
    const float e2_sum = warp_sum(e2);
    const int bad_row = __any_sync(0xffffffffu, !g_ok);
    if (lane == 0) {
        const float en = sqrtf(e2_sum) * 1.001f + 1e-4f;
        err_out[v] = (!bad_row && isfinite(en)) ? en : INFINITY;
    }
}

__global__ void __launch_bounds__(256) k_markov_screen_q4_greedy(const uint16_t* __restrict__ w2,
                                                                  const uint32_t* __restrict__ q4,
                                                                  const half2* __restrict__ gm,
                                                                  const float* __restrict__ err_norm,
                                                                  const float* __restrict__ logits,
                                                                  const float* __restrict__ conf_w_tail,
                                                                  const float* __restrict__ conf_hp_row, int n_vocab,
                                                                  bool aligned4, float* __restrict__ upper_ws,
                                                                  float* __restrict__ conf_out,
                                                                  FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float red[8];

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int g = lane >> 3, sl = lane & 7;

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(ws->w1_row[0][threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_staged_w1_lane(ws->w1_row[0], lane, pr);
    float pr_sum = 0.0f, pr_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        pr_sum += pr[j];
        pr_sq = fmaf(pr[j], pr[j], pr_sq);
    }
    float pr_grp_sum = pr_sum;
#pragma unroll
    for (int o = 4; o; o >>= 1) pr_grp_sum += __shfl_xor_sync(0xffffffffu, pr_grp_sum, o);
    const float w1_norm = sqrtf(warp_sum(pr_sq)) * 1.001f;
    const bool w1_fin = isfinite(w1_norm);

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    float bv = -INFINITY;
    int bi = 0x7fffffff;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint32_t qw[kUnroll];
        half2 gmv[kUnroll];
        float lv[kUnroll], env[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            qw[u] = __ldg(q4 + (size_t) (v + u) * 32 + lane);
            gmv[u] = __ldg(gm + (size_t) (v + u) * 4 + g);
        }
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(logits + v));
                lv[0] = f4.x; lv[1] = f4.y; lv[2] = f4.z; lv[3] = f4.w;
                const float4 e4 = __ldg(reinterpret_cast<const float4*>(err_norm + v));
                env[0] = e4.x; env[1] = e4.y; env[2] = e4.z; env[3] = e4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    lv[u] = __ldg(logits + v + u);
                    env[u] = __ldg(err_norm + v + u);
                }
            }
        }
        float upv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            float ldot = 0.0f;
            const uint32_t q = qw[u];
#pragma unroll
            for (int j = 0; j < 8; ++j) ldot = fmaf((float) ((q >> (4 * j)) & 0xFu), pr[j], ldot);
#pragma unroll
            for (int o = 4; o; o >>= 1) ldot += __shfl_xor_sync(0xffffffffu, ldot, o);
            const float2 gm2 = __half22float2(gmv[u]);
            float gdot = (sl == 0) ? fmaf(gm2.x, ldot, gm2.y * pr_grp_sum) : 0.0f;
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 8);
            gdot += __shfl_xor_sync(0xffffffffu, gdot, 16);
            if (lane == 0) {
                const float ap = lv[u] + gdot;
                const float en = env[u];
                const float up = (w1_fin && isfinite(en) && isfinite(ap)) ? fmaf(w1_norm, en, ap) : INFINITY;
                upv[u] = up;
                if (argmax_better(ap, v + u, bv, bi)) bv = ap, bi = v + u;
            }
        }
        if (lane == 0) {
            if (aligned4) {
                *reinterpret_cast<float4*>(upper_ws + v) = make_float4(upv[0], upv[1], upv[2], upv[3]);
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) upper_ws[v + u] = upv[u];
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint32_t q = __ldg(q4 + (size_t) v * 32 + lane);
        const half2 gmv = __ldg(gm + (size_t) v * 4 + g);
        float ldot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ldot = fmaf((float) ((q >> (4 * j)) & 0xFu), pr[j], ldot);
#pragma unroll
        for (int o = 4; o; o >>= 1) ldot += __shfl_xor_sync(0xffffffffu, ldot, o);
        const float2 gm2 = __half22float2(gmv);
        float gdot = (sl == 0) ? fmaf(gm2.x, ldot, gm2.y * pr_grp_sum) : 0.0f;
        gdot += __shfl_xor_sync(0xffffffffu, gdot, 8);
        gdot += __shfl_xor_sync(0xffffffffu, gdot, 16);
        if (lane == 0) {
            const float ap = __ldg(logits + v) + gdot;
            const float en = __ldg(err_norm + v);
            upper_ws[v] = (w1_fin && isfinite(en) && isfinite(ap)) ? fmaf(w1_norm, en, ap) : INFINITY;
            if (argmax_better(ap, v, bv, bi)) bv = ap, bi = v;
        }
    }

    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    const int win_v = __shfl_sync(0xffffffffu, bi, 0);
    if (win_v >= 0 && win_v < n_vocab) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) win_v * kMarkovRank + lane * 8));
        const float s = dot_bf16_u4(q, pr);
        if (lane == 0) {
            const float val = __ldg(logits + win_v) + s;
            if (!isnan(val)) atomicMax(&ws->lb_ord, f2ord(val));
        }
    }
}

__global__ void __launch_bounds__(256) k_markov_rescore_bf16_greedy(const uint16_t* __restrict__ w1_next,
                                                                     const uint16_t* __restrict__ w2,
                                                                     const float* __restrict__ logits,
                                                                     const float* __restrict__ upper_ws, int n_vocab,
                                                                     bool upper_aligned4, int32_t* __restrict__ tok_out,
                                                                     FusedMarkovWs* __restrict__ ws) {
    constexpr int kStep = 1024;
    __shared__ uint32_t cand[kStep];
    __shared__ unsigned n_cand;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ bool last;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float lb = ord2f(ws->lb_ord);
    float pr[8];
    load_staged_w1_lane(ws->w1_row[0], lane, pr);

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int base = (int) blockIdx.x * kStep; base < n_vocab; base += (int) gridDim.x * kStep) {
        if (tid == 0) n_cand = 0u;
        __syncthreads();
        const int v0 = base + tid * 4;
        uint32_t m = 0u;
        if (v0 < n_vocab) {
            if (upper_aligned4 && v0 + 3 < n_vocab) {
                const float4 u4 = __ldg(reinterpret_cast<const float4*>(upper_ws + v0));
                if (!(u4.x < lb)) m |= 1u;
                if (!(u4.y < lb)) m |= 2u;
                if (!(u4.z < lb)) m |= 4u;
                if (!(u4.w < lb)) m |= 8u;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (v0 + j < n_vocab && !(__ldg(upper_ws + v0 + j) < lb)) m |= (1u << j);
                }
            }
        }
        const int cnt = __popc(m);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        if (wtot > 0) {
            unsigned cbase = 0u;
            if (lane == 31) cbase = atomicAdd(&n_cand, (unsigned) wtot);
            cbase = __shfl_sync(0xffffffffu, cbase, 31) + (unsigned) (pre - cnt);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (m & (1u << j)) cand[cbase++] = (uint32_t) (v0 + j);
            }
        }
        __syncthreads();
        const unsigned nc = n_cand;
        for (unsigned idx = (unsigned) warp; idx < nc; idx += 8u) {
            const int v = (int) cand[idx];
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
            const float s = dot_bf16_u4(q, pr);
            if (lane == 0) {
                const float val = __ldg(logits + v) + s;
                if (argmax_better(val, v, bv, bi)) bv = val, bi = v;
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : -INFINITY;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) {
            ws->val[0][blockIdx.x] = bv;
            ws->idx[0][blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || warp != 0) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[0][b];
        const int i_b = *(volatile int32_t*) &ws->idx[0][b];
        if (argmax_better(v_b, i_b, bv, bi)) bv = v_b, bi = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bi == 0x7fffffff ? 0 : bi, 0);
    if (lane == 0) {
        *tok_out = pick;
        ws->lb_ord = 0u;
    }
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[0]);
}

// Register-accumulated batched fused Markov + conf + argmax for small slot counts (NSLOTS in 2..4).
template <int NSLOTS>
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_reg(
    const uint16_t* __restrict__ w1_next, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int slot_logit_rows, int conf_stride, float* __restrict__ dconf_batch,
    FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sp[NSLOTS][kMarkovRank];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < NSLOTS && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float bv[NSLOTS];
    int bi[NSLOTS];
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) {
        bv[s] = -INFINITY;
        bi[s] = 0x7fffffff;
    }

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            float wv[8];
            unpack_bf16_u4(qs[u], wv);
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
#pragma unroll
            for (int s = 0; s < NSLOTS; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                    acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
                }
                acc = warp_sum(acc);
                if (lane == 0) {
                    const float val = __ldg(log_p) + acc;
                    if (argmax_better(val, v + u, bv[s], bi[s])) bv[s] = val, bi[s] = v + u;
                }
                log_p += log_stride;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        float wv[8];
        unpack_bf16_u4(q, wv);
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                const float val = __ldg(log_p) + acc;
                if (argmax_better(val, v, bv[s], bi[s])) bv[s] = val, bi[s] = v;
            }
            log_p += log_stride;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            sv[s][warp] = bv[s];
            si[s][warp] = bi[s];
        }
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, NSLOTS, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Lane-owned batched fused Markov + conf + argmax for n_slots in 5..8 (also handles 1..8): lane s holds (my_bv, my_bi)
// for slot s, keeping register usage low and loading all slots' logits in parallel.
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_lane(
    const uint16_t* __restrict__ w1_next, const uint16_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride, bool aligned4,
    float* __restrict__ dconf_batch, FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int s = 0; s < n_slots; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float my_bv = -INFINITY;
    int my_bi = 0x7fffffff;
    const float* my_log_base =
        lane < n_slots ? (logits + ((size_t) lane * slot_logit_rows + step_i) * n_vocab) : nullptr;

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
        float lv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
        if (my_log_base) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(my_log_base + v));
                lv[0] = f4.x;
                lv[1] = f4.y;
                lv[2] = f4.z;
                lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(my_log_base + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            float wv[8];
            unpack_bf16_u4(qs[u], wv);
            for (int s = 0; s < n_slots; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                    acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
                }
                acc = warp_sum(acc);
                if (lane == s) {
                    const float val = lv[u] + acc;
                    if (argmax_better(val, v + u, my_bv, my_bi)) my_bv = val, my_bi = v + u;
                }
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float lv0 = my_log_base ? __ldg(my_log_base + v) : 0.f;
        float wv[8];
        unpack_bf16_u4(q, wv);
        for (int s = 0; s < n_slots; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += wv[2 * j] * sp[s][lane * 8 + 2 * j];
                acc += wv[2 * j + 1] * sp[s][lane * 8 + 2 * j + 1];
            }
            acc = warp_sum(acc);
            if (lane == s) {
                const float val = lv0 + acc;
                if (argmax_better(val, v, my_bv, my_bi)) my_bv = val, my_bi = v;
            }
        }
    }

    if (lane < n_slots) {
        sv[lane][warp] = my_bv;
        si[lane][warp] = my_bi;
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, n_slots, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Fused confidence + Markov bias writing `col` for stochastic sampling (solo), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf(const uint16_t* __restrict__ w2,
                                                          const float* __restrict__ logits,
                                                          const float* __restrict__ conf_w_tail,
                                                          const float* __restrict__ conf_hp_row, int n_vocab,
                                                          bool aligned4, float* __restrict__ col,
                                                          float* __restrict__ conf_out,
                                                          const FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 4;
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    if (blockIdx.x == 0 && conf_out) {
        const float pt = bf16f(ws->w1_row[0][threadIdx.x]);
        float cs = conf_hp_row[threadIdx.x] + conf_w_tail[threadIdx.x] * pt;
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float pr[8];
    load_staged_w1_lane(ws->w1_row[0], lane, pr);

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
        float lv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
        if (lane == 0) {
            if (aligned4) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(logits + v));
                lv[0] = f4.x;
                lv[1] = f4.y;
                lv[2] = f4.z;
                lv[3] = f4.w;
            } else {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) lv[u] = __ldg(logits + v + u);
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float s = dot_bf16_u4(qs[u], pr);
            if (lane == 0) col[v + u] = lv[u] + s;
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float s = dot_bf16_u4(q, pr);
        if (lane == 0) col[v] = __ldg(logits + v) + s;
    }
}

// Fused confidence + Markov bias writing `col_batch` for stochastic sampling (batched), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf_batch(
    const uint16_t* __restrict__ w2, const float* __restrict__ logits, const float* __restrict__ conf_w_tail,
    const float* __restrict__ conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride,
    float* __restrict__ col_batch, float* __restrict__ dconf_batch, const FusedMarkovWs* __restrict__ ws) {
    constexpr int kUnroll = 2;
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ float red[8];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);

    for (int s = 0; s < n_slots; ++s) sp[s][threadIdx.x] = bf16f(ws->w1_row[s][threadIdx.x]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[threadIdx.x] + conf_w_tail[threadIdx.x] * sp[s][threadIdx.x];
        cs = block_sum(cs, red);
        if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    const int warp_id = (int) blockIdx.x * 8 + warp;
    const int total_warps = (int) gridDim.x * 8;
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;

    int v = warp_id * kUnroll;
    const int step_v = total_warps * kUnroll;
    const int limit_u = n_vocab - (kUnroll - 1);
    for (; v < limit_u; v += step_v) {
        uint4 qs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            qs[u] = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) (v + u) * kMarkovRank + lane * 8));
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float* log_p = logits + ((size_t) step_i * n_vocab + v + u);
            float* col_p = col_batch + (v + u);
            for (int s = 0; s < n_slots; ++s) {
                const float acc = dot_bf16_u4_ptr(qs[u], &sp[s][lane * 8]);
                if (lane == 0) *col_p = __ldg(log_p) + acc;
                log_p += log_stride;
                col_p += (size_t) n_vocab;
            }
        }
    }
    for (; v < n_vocab; ++v) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8));
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
        for (int s = 0; s < n_slots; ++s) {
            const float acc = dot_bf16_u4_ptr(q, &sp[s][lane * 8]);
            if (lane == 0) *col_p = __ldg(log_p) + acc;
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
    }
}

}  // namespace

size_t dspark_markov_workspace_bytes() { return sizeof(FusedMarkovWs); }

size_t dspark_markov_w2_q4_bytes(int n_vocab) {
    if (n_vocab <= 0) return 0;
    return w2_q4_q_bytes(n_vocab) + w2_q4_gm_bytes(n_vocab) + w2_q4_err_bytes(n_vocab);
}

void dspark_markov_build_w2_q4(const uint16_t* w2, int n_vocab, void* buf, void* stream) {
    if (!w2 || !buf || n_vocab <= 0) basalt::throw_invalid("dspark_markov_build_w2_q4: invalid args");
    const MarkovW2Q4MutView v = w2_q4_mut_view(buf, n_vocab);
    const int blocks = (n_vocab + 7) / 8;
    k_build_w2_q4<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(w2, n_vocab, v.q4, v.gm, v.err_norm);
    check_cuda("dspark_markov_build_w2_q4");
}

void dspark_conf_h(const float* w, const float* hcout, int h_rows_per_slot, int n_steps, int n_hidden, int n_slots,
                   int conf_stride, float* conf_hp, void* stream) {
    if (n_steps <= 0 || n_slots <= 0) return;
    k_conf_h<<<dim3((unsigned) n_steps, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        w, hcout, h_rows_per_slot, n_hidden, conf_stride, conf_hp);
    check_cuda("dspark_conf_h");
}

void dspark_markov_stage_w1(const uint16_t* w1, const int32_t* dtok, int tok_stride, int step_i, int n_slots,
                            void* workspace, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_stage_w1: n_slots");
    k_markov_stage_w1<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        w1, dtok, tok_stride, step_i, static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_stage_w1");
}

void dspark_markov_step_greedy(const uint16_t* w1_next, const uint16_t* w2, const void* w2_q4, const float* logits,
                               const float* conf_w_tail, const float* conf_hp_row, int n_vocab, int32_t* tok_out,
                               float* conf_out, float* upper_ws, void* workspace, void* stream) {
    if (n_vocab <= 0 || !w2_q4 || !upper_ws)
        basalt::throw_invalid("dspark_markov_step_greedy: invalid args");
    const MarkovW2Q4View qv = w2_q4_view(w2_q4, n_vocab);
    const int sblocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const int rblocks = std::min(kRescoreMarkovBlocks, std::max(1, (n_vocab + 1023) / 1024));
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(upper_ws) & 15u) == 0u);
    const bool upper_aligned4 = (reinterpret_cast<uintptr_t>(upper_ws) & 15u) == 0u;
    auto* ws = static_cast<FusedMarkovWs*>(workspace);
    auto st = (cudaStream_t) stream;
    k_markov_screen_q4_greedy<<<(unsigned) sblocks, 256, 0, st>>>(
        w2, qv.q4, qv.gm, qv.err_norm, logits, conf_w_tail, conf_hp_row, n_vocab, aligned4, upper_ws, conf_out, ws);
    k_markov_rescore_bf16_greedy<<<(unsigned) rblocks, 256, 0, st>>>(
        w1_next, w2, logits, upper_ws, n_vocab, upper_aligned4, tok_out, ws);
    check_cuda("dspark_markov_step_greedy");
}

void dspark_markov_step_greedy_batch(const uint16_t* w1_next, const uint16_t* w2, const float* logits,
                                     const float* conf_w_tail, const float* conf_hp, int32_t* dtok_batch,
                                     int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                     int conf_stride, float* dconf_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_step_greedy_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    auto* ws = static_cast<FusedMarkovWs*>(workspace);
    auto st = (cudaStream_t) stream;
    if (n_slots == 2) {
        k_markov_step_greedy_batch_reg<2><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 3) {
        k_markov_step_greedy_batch_reg<3><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else if (n_slots == 4) {
        k_markov_step_greedy_batch_reg<4><<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
            conf_stride, dconf_batch, ws);
    } else {
        const bool aligned4 = (n_vocab % 4 == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
        k_markov_step_greedy_batch_lane<<<(unsigned) blocks, 256, 0, st>>>(
            w1_next, w2, logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, n_slots,
            slot_logit_rows, conf_stride, aligned4, dconf_batch, ws);
    }
    check_cuda("dspark_markov_step_greedy_batch");
}

void dspark_markov_bias_conf(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                             const float* conf_hp_row, int n_vocab, float* col, float* conf_out,
                             const void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_markov_bias_conf: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + 31) / 32));
    const bool aligned4 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    k_markov_bias_conf<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w2, logits, conf_w_tail, conf_hp_row, n_vocab, aligned4, col, conf_out,
        static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf");
}

void dspark_markov_bias_conf_batch(const uint16_t* w2, const float* logits, const float* conf_w_tail,
                                   const float* conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                   int conf_stride, float* col_batch, float* dconf_batch, const void* workspace,
                                   void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_bias_conf_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + 31) / 32));
    k_markov_bias_conf_batch<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        w2, logits, conf_w_tail, conf_hp, step_i, n_vocab, n_slots, slot_logit_rows, conf_stride, col_batch,
        dconf_batch, static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf_batch");
}

}  // namespace basalt::models::deepseek41
