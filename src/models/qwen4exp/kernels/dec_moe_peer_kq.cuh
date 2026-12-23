// src/models/qwen4exp/kernels/dec_moe_peer_kq.cuh - dedicated K-quant peer window kernel on dec_moe.cuh's device code.
// Uses compact aliased shared memory (no IQ codebook grid or per-block hq), two grid barriers, and one global SwiGLU
// pass so gate/up and down avoid per-item atomics and redundant SwiGLU recomputation.
#pragma once

namespace basalt::kernels {
namespace {

// Compact shared memory for the K-quant peer kernel: grouping scratch, down output staging, and L2 warm-up scratch
// have disjoint lifetimes and share a union.
struct alignas(16) DmKqShared {
    unsigned long long gptr[kDmCap];
    alignas(16) int32_t start[kDmCap + 1];
    alignas(16) int32_t tok[kDmCap];   // also holds dm_group_keys input during grouping
    alignas(16) int32_t dst[kDmCap];
    int32_t ng, ne;
    union alignas(16) {
        struct {
            int32_t ids[kDmCap];
            int32_t kind[kDmCap];
            int32_t first[kDmCap];
            int32_t cnt[kDmCap];
            int32_t gstart[kDmCap];
            int32_t gidx[kDmCap];
        } grp;
        struct {
            int32_t first[kDmPredExperts];
            int32_t ids[kDmCap];
        } warm;
        float out[kDmTileEnt * kDmSpan];
        uint8_t warm_pad[6368];   // stages 4 warm-up tokens at n_embd=2560 (5 at 2048) within 48 KB / 4 blocks
    } u;
};
static_assert(sizeof(DmKqShared) >= 4 * (2560 + 80 * 4), "DmKqShared stages 4 warm-up tokens at n_embd=2560");
static_assert(sizeof(DmKqShared) <= 12000, "DmKqShared fits 4 blocks/SM under 48 KB static shared memory");

template<bool MIX>
union DmPeerKqShared {
    DmKqShared d;
    RecSmem<10> r;
};
template<>
union DmPeerKqShared<false> {
    DmKqShared d;
};

#define DM_KQ_GU_FMTS(X) X(12) X(13) X(14) X(8)
#define DM_KQ_D_FMTS(X)  X(6) X(7) X(8) X(13) X(14)

__device__ __forceinline__ bool dm_kq_formats_built(const NativeExpertLayout& L) {
    if (!dm_formats_built(L) || L.up_type != L.gu_type) return false;
    const bool gu = L.gu_type == 12 || L.gu_type == 13 || L.gu_type == 14 || L.gu_type == 8;
    const bool d = L.d_type == 6 || L.d_type == 7 || L.d_type == 8 || L.d_type == 13 || L.d_type == 14;
    return gu && d;
}

template<int TG>
__device__ __forceinline__ void dm_kq_gu(const DmKqShared& sm, const block_q8_1* __restrict__ xq,
                                         const NativeExpertLayout& L, float* __restrict__ gate,
                                         float* __restrict__ up, int b, int nb) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ng = sm.ng;
    const int nrb = (int) ((2 * L.n_ff + GU_ROWS - 1) / GU_ROWS);
    for (int it = b; it < ng * nrb; it += nb) {
        const int g = it / nrb, rb = it - g * nrb;
        dm_gu_item<TG, false>((const uint8_t*) sm.gptr[g], sm.start[g], sm.start[g + 1], sm.tok, xq, L, rb,
                              gate, up, nullptr, warp, lane);
    }
}

// One global SwiGLU + q8_1 pass across all active peer entries [0, ne), matching swiglu_q8_1_entries_kernel bit for bit.
__device__ __forceinline__ void dm_kq_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                             int ne, int n_ff, block_q8_1* __restrict__ hq,
                                             int b, int nb, int tid) {
    const int nv = ne * n_ff;
    const int stride = nb * kDmThreads;
    for (int i = b * kDmThreads + tid; i < nv; i += stride) {
        const float g = __ldcg(gate + i);
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), __ldcg(up + i));
        q8_1_store(h, hq, i);
    }
}

template<int TD>
__device__ __forceinline__ void dm_kq_down(DmKqShared& sm, const NativeExpertLayout& L,
                                           const block_q8_1* __restrict__ hq, float* __restrict__ out,
                                           int b, int nb) {
    const int tid = threadIdx.x;
    const int ng = sm.ng;
    constexpr int R = dm_down_rows<TD>(), SUB = kDmSpan / R;
    const int nsp = (int) ((L.n_embd + kDmSpan - 1) / kDmSpan);
    const int hb = (int) (L.n_ff / 32);
    for (int it = b; it < ng * nsp; it += nb) {
        const int g = it / nsp, sp = it - g * nsp;
        const int e0 = sm.start[g], e1 = sm.start[g + 1];
        for (int t0 = e0; t0 < e1; t0 += kDmTileEnt) {
            const int t1 = min(t0 + kDmTileEnt, e1);
            if (it != b || t0 != e0) __syncthreads();   // previous item's or tile's reads of sm.u.out are done
            const block_q8_1* hq_t = hq + (size_t) t0 * hb;
            for (int sb = 0; sb < SUB; ++sb)
                dm_down_item<TD>((const uint8_t*) sm.gptr[g] + L.down_off + (size_t) ((sp * SUB + sb) * R) * L.d_row,
                                 t0, t1, hq_t, L, sp * SUB + sb, sm.u.out + sb * R, tid, kDmSpan, sm.gptr[g]);
            __syncthreads();
            constexpr int q = kDmSpan / 4;   // kDmSpan floats per entry, 16 bytes per thread
            const int nq = (t1 - t0) * q;
            for (int i = tid; i < nq; i += kDmThreads) {
                const int e = i / q, c = i - e * q;
                const int r0 = sp * kDmSpan + c * 4;
                if (r0 < L.n_embd)
                    *(float4*) (out + (size_t) sm.dst[t0 + e] * L.n_embd + r0) = *(const float4*) &sm.u.out[e * kDmSpan + c * 4];
            }
        }
    }
}

__device__ __forceinline__ void dm_warm_kq(const DmPeerArgs& a, DmKqShared& sm, const block_q8_1* xq, int n_tok,
                                           int layer, uint32_t next, float* logits, unsigned long long* list,
                                           unsigned int ring_arrivals) {
    dm_warm_impl<false>(a.arrive, a.rq, a.rs, a.ptr, a.lay, a.n_expert, a.n_embd, a.k, &sm, (int) sizeof(sm),
                        sm.u.warm.first, sm.u.warm.ids, sm.gptr, (const uint8_t*) xq, n_tok, layer, next, logits, list, ring_arrivals);
}

// Dedicated K-quant peer window kernel (Q4_K / Q5_K / Q6_K / Q8_0 gate/up; Q5_0 / Q5_1 / Q8_0 / Q5_K / Q6_K down).
// One TU per MIX variant (dec_moe_peer_kq_m0.cu, dec_moe_peer_kq_m1.cu).
template<bool MIX>
__global__ void __launch_bounds__(kDmThreads, 4) dm_peer_kq_kernel(DmPeerArgs a) {
    __shared__ DmPeerKqShared<MIX> su;
    DmKqShared& sm = su.d;
    __shared__ uint32_t s_seq;
    __shared__ int32_t s_ok;
    __shared__ float s_part[MIX ? kDmMixMaxT : 1][kDmThreads / 32];
    const int tid = threadIdx.x;
    const int nb = gridDim.x;
    // Derive scratch pointers on demand from constant-memory `a` so they do not stay live in registers across the ring loop.
    auto p_gate = [&]() -> float* { return (float*) a.scratch; };
    auto p_up = [&]() -> float* { return p_gate() + (size_t) kDmCap * a.n_ff; };
    auto p_xq0 = [&]() -> block_q8_1* { return (block_q8_1*) (p_up() + (size_t) kDmCap * a.n_ff); };
    auto p_hdr = [&]() -> DmRing* { return (DmRing*) (p_xq0() + (size_t) kVerifyDmMaxRows * (a.n_embd / 32)); };
    auto p_wlog = [&]() -> float* { return (float*) ((unsigned int*) (p_hdr() + 1) + kDmCap + 4); };
    auto p_wlist = [&]() -> unsigned long long* { return (unsigned long long*) (p_wlog() + kVerifyDmMaxRows * kDmPredExperts); };
    auto p_xq2 = [&]() -> block_q8_1* { return (block_q8_1*) (p_wlist() + kDmCap); };
    auto p_hq = [&]() -> block_q8_1* { return p_xq2() + (size_t) kVerifyDmMaxRows * (a.n_embd / 32); };
    const bool warm = a.rq != nullptr && a.rs != nullptr && nb > 1;
    auto make_watch = [&](uint32_t ring, int layer, int n_tok, int n) {
        DmWatch w;
        w.abort = a.arrive + 2;
        w.diag_m = a.diag_m;
        w.seq_m = a.seq_m;
        w.done_m = a.done_m;
        w.hdr_ids = p_hdr()->ids;
        w.mdone_m = a.mix != nullptr ? a.mdone_m : nullptr;
        w.ring = ring; w.layer = layer; w.n_tok = n_tok; w.n = n;
        return w;
    };
    auto grid_sync = [&](uint32_t ring, int layer, int n_tok, int n, unsigned int& bars) {
        const DmWatch w = make_watch(ring, layer, n_tok, n);
        return dm_grid_sync(w, a.arrive + 1, ++bars * (unsigned int) nb, &s_ok);
    };
    auto stamp = [&](int s, int i) {
        if (a.stamps_m != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            a.stamps_m[s * 8 + i] = t;
        }
    };
    unsigned int served = 0, bars = 0;
    for (int s = 0; s < a.steps; ++s) {
        const uint32_t ring = (uint32_t) s + 1u;
        block_q8_1* xq = warm && (s & 1) ? p_xq2() : p_xq0();
        if (a.mix != nullptr && a.mix[s]) {   // the layer's mixer doorbell, ahead of its MoE ring
            if (blockIdx.x == 0) {
                if (tid == 0) {
                    uint32_t v = 0xffffffffu;
                    if (*(volatile unsigned int*) (a.arrive + 2) == 0u)
                        while (((v = *a.mseq_m) & 0xffffu) < ring) spin_pause();
                    __threadfence_system();
                    s_seq = v;
                    if (warm && s > 0)
                        atomicMax(a.arrive + kDmWarmGo, v == 0xffffffffu ? 0xffffffffu : ring);
                }
                __syncthreads();
                const uint32_t v = s_seq;
                if (v == 0xffffffffu) {
                    if (tid == 0) p_hdr()->n_tok = -1;
                } else {
                    const int nt = min((int) ((v >> 16) & 0xffu), kDmMixMaxT);
                    if (MIX && ((v >> 30) & 1u)) {
                        const uint4* xs = (const uint4*) (a.mxq_m + (size_t) s * a.xq_stride);
                        const int n16 = nt * (a.n_embd / 32) * (int) sizeof(block_q8_1) / 16;
                        for (int i = tid; i < n16; i += kDmThreads) ((uint4*) a.mxq)[i] = __ldcv(xs + i);
                        const uint4* fs = (const uint4*) (a.mx_m + (size_t) s * (a.xq_stride / sizeof(block_q8_1) * 32));
                        float* xd = (float*) a.mixl[s].rec.x;
                        for (int i = tid; i < nt * a.n_embd / 4; i += kDmThreads) ((uint4*) xd)[i] = __ldcv(fs + i);
                    }
                    if (tid == 0) p_hdr()->n_tok = (v >> 30) & 1u ? nt : 0;
                }
                __threadfence();
            }
            if (!grid_sync(ring, -1, 0, 0, bars)) return;
            if (p_hdr()->n_tok < 0) return;
            const int mt = p_hdr()->n_tok;
            if constexpr (MIX) stamp(a.steps + s, 0);
            if constexpr (MIX) if (mt > 0) {
                const DmMixLayer& L = a.mixl[s];
                const DecRecArgs& R = L.rec;
                const int lane = tid & 31, gw = blockIdx.x * (kDmThreads / 32) + tid / 32, nw = nb * (kDmThreads / 32);
                const int ZV = R.h_v * 128;
                const block_q8_1* xin = (const block_q8_1*) a.mxq;
                dm_mix_rows(L.tq, L.wqkv, R.C, a.n_embd, xin, mt, (float*) R.qkv, R.C, gw, nw, lane);
                dm_mix_rows(L.tz, L.wz, ZV, a.n_embd, xin, mt, (float*) R.z, ZV, ((gw - R.C) % nw + nw) % nw, nw, lane);
                if (!grid_sync(ring, -1, 0, 0, bars)) return;
                stamp(a.steps + s, 1);
                if (tid < 128)
                    for (int it = blockIdx.x; it < 4 * R.h_v; it += nb) {
                        if (it != (int) blockIdx.x) rec_sync<true>();
                        rec_block<kDmMixMaxT, 10, true, true>(R, mt, it >> 2, it & 3, su.r, nullptr);
                    }
                if (!grid_sync(ring, -1, 0, 0, bars)) return;
                stamp(a.steps + s, 2);
                for (int u = gw; u < mt * R.h_v; u += nw) {
                    const int t = u / R.h_v, head = u % R.h_v;
                    const size_t base = (size_t) t * ZV + head * 128 + lane;
                    float oc[4], q[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) oc[r] = R.o[base + 32 * r];
#pragma unroll
                    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
                    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        norm_q8(R, t, head, R.h_v, r, lane, oc[r], ss, R.gamma[32 * r + lane], R.z[base + 32 * r]);
                }
                if (!grid_sync(ring, -1, 0, 0, bars)) return;
                stamp(a.steps + s, 3);
                dm_mix_rows_m(L.to, L.wo, a.n_embd, ZV, (const block_q8_1*) R.yq, mt, a.part_m, a.n_embd, s_part);
                __threadfence_system();
            }
            if (!grid_sync(ring, -1, 0, 0, bars)) return;
            if constexpr (MIX) stamp(a.steps + s, 4);
            if (blockIdx.x == 0 && tid == 0) {
                __threadfence_system();
                *(volatile uint32_t*) a.mdone_m = ring;
                __threadfence_system();
                if (*(volatile unsigned int*) (a.arrive + 2) != 0u) *(volatile uint32_t*) a.mdone_m = 0xffffffffu;
            }
        }
        if (blockIdx.x == 0) {
            if (tid == 0) {
                uint32_t v = 0xffffffffu;
                if (*(volatile unsigned int*) (a.arrive + 2) == 0u)
                    while (((v = *a.seq_m) & 0xffffu) < ring) spin_pause();
                __threadfence_system();
                s_seq = v;
                if (warm && s > 0)
                    atomicMax(a.arrive + kDmWarmGo, v == 0xffffffffu ? 0xffffffffu : ring);
            }
            __syncthreads();
            stamp(s, 0);
            const uint32_t v = s_seq;
            DmRing* hdr = p_hdr();
            if (v == 0xffffffffu) {
                if (tid == 0) hdr->n_tok = -1;
            } else if ((v >> 28) & 3u) {
                const int nt = (int) ((v >> 16) & 0xffu);
                const uint4* src = (const uint4*) (a.rings_m + s);
                const uint4* xs = (const uint4*) (a.xq_m + (size_t) s * a.xq_stride);
                constexpr int h16 = (int) (sizeof(DmRing) / 16);
                const int n16 = h16 + min(nt, kVerifyDmMaxRows) * (a.n_embd / 32) * (int) sizeof(block_q8_1) / 16;
                constexpr int kLd = 4;
                for (int i0 = tid; i0 < n16; i0 += kLd * kDmThreads) {
                    uint4 t[kLd];
#pragma unroll
                    for (int r = 0; r < kLd; ++r) {
                        const int i = i0 + r * kDmThreads;
                        if (i < n16) t[r] = __ldcv(i < h16 ? src + i : xs + (i - h16));
                    }
#pragma unroll
                    for (int r = 0; r < kLd; ++r) {
                        const int i = i0 + r * kDmThreads;
                        if (i < h16) ((uint4*) hdr)[i] = t[r];
                        else if (i < n16) ((uint4*) xq)[i - h16] = t[r];
                    }
                }
            } else if (tid == 0) {
                hdr->n_tok = 0;
                hdr->n_peer = 0;
            }
            __threadfence();
        }
        if (!grid_sync(ring, -1, 0, 0, bars)) return;
        stamp(s, 1);
        const DmRing* hdr = p_hdr();
        if (hdr->n_tok < 0) return;
        const bool warm_next = warm && s + 1 < a.steps && blockIdx.x != 0;
        const int w_tok = min(hdr->n_tok, kVerifyDmMaxRows), w_layer = hdr->layer;
        if (hdr->n_peer == 0) {
            if (!grid_sync(ring, -1, 0, 0, bars)) return;
            if (warm_next) dm_warm_kq(a, sm, xq, w_tok, w_layer, ring + 1u, p_wlog(), p_wlist(), 0u);
            continue;
        }
        const int n_tok = min(w_tok, kDmCap / a.k), layer = w_layer, n = n_tok * a.k;
        unsigned long long blob = 0ull;
        int32_t kd = -1;
        if (tid < n) {
            const int32_t id = hdr->ids[tid];
            kd = hdr->kind[tid];
            sm.u.grp.ids[tid] = id;
            sm.u.grp.kind[tid] = kd;
            sm.tok[tid] = kd == 2 ? id : -1;
            if (kd == 2) blob = a.ptr[(size_t) layer * a.n_expert + id];
        } else {
            sm.tok[tid] = -1;
        }
        __syncthreads();
        int first = tid, rank = 0;
        dm_group_keys(sm.tok, n, tid, sm.u.grp.first, sm.u.grp.cnt, sm.u.grp.gstart, sm.u.grp.gidx, sm.start,
                      &sm.ng, &sm.ne, first, rank);
        if (tid < n && kd == 2) {
            const int pos = sm.u.grp.gstart[first] + rank;
            sm.tok[pos] = tid / a.k;
            sm.dst[pos] = tid;
            if (first == tid) sm.gptr[sm.u.grp.gidx[tid]] = blob;
        }
        __syncthreads();
        bool bad = false, big = false;
        for (int g = 0; g < sm.ng; ++g) {
            bad |= sm.gptr[g] == 0ull;
            big |= sm.start[g + 1] - sm.start[g] > n_tok;
        }
        if (big && tid == 0) {
            const DmWatch w = make_watch(ring, layer, n_tok, n);
            dm_abort_raw(w, sm.u.grp.ids, sm.u.grp.kind, sm.start, sm.ng, sm.ne, 2u, 0u, -1, 0u, 0u);
        }
        stamp(s, 2);
        if (!bad && !big) {
            const NativeExpertLayout& L = a.lay[layer];
            if (dm_kq_formats_built(L)) {
                switch (L.gu_type) {
#define DM_KQ_GU_CASE(TG) case TG: dm_kq_gu<TG>(sm, xq, L, p_gate(), p_up(), blockIdx.x, nb); break;
                    DM_KQ_GU_FMTS(DM_KQ_GU_CASE)
#undef DM_KQ_GU_CASE
                    default: break;
                }
                if (!grid_sync(ring, layer, n_tok, n, bars)) return;
                dm_kq_swiglu(p_gate(), p_up(), sm.ne, (int) L.n_ff, p_hq(), blockIdx.x, nb, tid);
                if (!grid_sync(ring, layer, n_tok, n, bars)) return;
                switch (L.d_type) {
#define DM_KQ_D_CASE(TD) case TD: dm_kq_down<TD>(sm, L, p_hq(), a.rows_m, blockIdx.x, nb); break;
                    DM_KQ_D_FMTS(DM_KQ_D_CASE)
#undef DM_KQ_D_CASE
                    default: break;
                }
            }
        }
        stamp(s, 3);
        __threadfence_system();
        ++served;
        if (dm_arrive(a.arrive, served * (unsigned int) nb, nullptr, 0)) {
            __threadfence_system();
            *(volatile uint32_t*) a.done_m = ring;
            __threadfence_system();
            if (*(volatile unsigned int*) (a.arrive + 2) != 0u) *(volatile uint32_t*) a.done_m = 0xffffffffu;
            if (a.stamps_m != nullptr) {
                unsigned long long t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                a.stamps_m[s * 8 + 4] = t;
            }
        }
        if (warm_next) dm_warm_kq(a, sm, xq, w_tok, w_layer, ring + 1u, p_wlog(), p_wlist(), served * (unsigned int) nb);
    }
}

}  // namespace
}  // namespace basalt::kernels
