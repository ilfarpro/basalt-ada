// src/models/qwen4exp/kernels/mid_chain_sm89.cuh - Ada (sm_89) cp.async helpers and split1 chunk-ring out phase
// for mid_chain.cu. Included inside namespace mkc after MP, MPerm, m_tile and the primitives from attn_chain_kernel.cuh.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900

// 256-thread cooperative cp.async.cg of a 16-row pair tile (by is always a multiple of 16 bytes).
template <bool I8R>
__device__ __forceinline__ void m_fill_cp(const MP& p, const MPerm& P, const PSplit& ps, int k, char* sm, int ltid) {
    const int tile = ps.tile(k);
    const uint8_t* s; int by, ty, no, r0; float* y;
    m_tile(p, P, tile, s, by, ty, y, no, r0);
    char* dst = sm + (size_t) (k % P.geo.ns) * P.geo.slotb;
    if constexpr (I8R) {
        const int rb = by / 16;
        const int r16 = rb >> 4;
        const int prs = tile < P_NTQ ? P.geo.prsq : P.geo.prsz;
        for (int idx = ltid; idx < 16 * r16; idx += 256) {
            const int r = idx / r16, c16 = idx - r * r16;
            cp_async_16(dst + (size_t) r * prs + c16 * 16, s + (size_t) r * rb + c16 * 16);
        }
    } else {
        const int n16 = by >> 4;
        for (int i = ltid; i < n16; i += 256) cp_async_16(dst + i * 16, s + i * 16);
    }
    cp_async_commit();
}

__device__ __forceinline__ void cp_async_wait2() { asm volatile("cp.async.wait_group 2;\n" ::: "memory"); }

// split1 MT=2 chunk-ring copy: one 512-value chunk of up to 2 tiles (ot0, ot1) into slot `sl` (2 * ocs bytes),
// issued by warps 8..15 (256 threads, ptid = tid - 256).
template <int FO>
__device__ __forceinline__ void out_pair_chunk_cp(const MPerm& P, char* sm, int b, int G, int n_out,
                                                  int sl, int pair, int cch, int ptid) {
    const int crs = P.geo.ocrs, ocs = P.geo.ocs;
    char* dst0 = sm + (size_t) sl * (2 * ocs);
    const int oi0 = 2 * pair, oi1 = oi0 + 1;
    const int nmt = oi1 < n_out ? 2 : 1;
    const int ot0 = b + oi0 * G;
    by_to<FO>(P.geo.to, [&](auto TY) {
        constexpr int TT = decltype(TY)::value, SB = Fmt<TT>::SB, CB = 2 * SB;
        if constexpr ((CB & 15) == 0) {
            constexpr int C16 = CB >> 4;
            const int tot = nmt * 16 * C16;
            for (int idx = ptid; idx < tot; idx += 256) {
                const int mt = idx >= 16 * C16 ? 1 : 0;
                const int q = idx - mt * 16 * C16;
                const int r = q / C16, k = q - r * C16;
                const int ot = ot0 + mt * G;
                cp_async_16(dst0 + mt * ocs + r * crs + k * 16,
                            P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + (size_t) cch * CB + k * 16);
            }
        } else {
            const int nu = crs >> 4, tot = nmt * 16 * nu;
            for (int idx = ptid; idx < tot; idx += 256) {
                const int mt = idx >= 16 * nu ? 1 : 0;
                const int q = idx - mt * 16 * nu;
                const int r = q / nu, k = q - r * nu;
                const int ot = ot0 + mt * G;
                const uintptr_t src = (uintptr_t) (P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + (size_t) cch * CB);
                const uintptr_t a0 = src & ~(uintptr_t) 15;
                if (k * 16 < (int) (src - a0) + CB)
                    cp_async_16(dst0 + mt * ocs + r * crs + k * 16, (const void*) (a0 + (size_t) k * 16));
            }
        }
    });
    cp_async_commit();
}

// Native split1 (MT=2, S=4 ring, 3 chunks in flight): warps 0..7 compute 2 tiles in lockstep while warps 8..15
// prefetch chunk u+3 into the free 4th ring slot via cp.async.cg.
template <int FO, int RC, bool ST>
__device__ __forceinline__ void out_split1_sm89(const MP& p, const MPerm& P, char* sm, unsigned* c,
                                                int b, int G, int n_out, int T, int tid, int wp, int g, int t, int nb32) {
    constexpr int O_NCH = O_NIN / 512;
    const int crs = P.geo.ocrs, ocs = P.geo.ocs;
    const int npairs = (n_out + 1) >> 1;
    const int nunits = npairs * O_NCH;
    constexpr int ORED_S1 = (OFF_PERM - 8 * 16 * RC * 4) & ~127;
    const int ox_s1 = (4 * 2 * ocs + 127) & ~127;
    const bool oxs_s1 = ox_s1 + T * nb32 * kQ81 <= ORED_S1;
    const uint8_t* xsm_s1 = oxs_s1 ? reinterpret_cast<const uint8_t*>(sm + ox_s1) : P.lyq;
    float* red_s1 = reinterpret_cast<float*>(sm + ORED_S1);
    if (tid == 0) spin_ge(&c[C_REC], R_HV);
    cbar();
    if constexpr (ST) { if (tid == 0) stamp_at(p, b, ST_O_REC); }
    if (oxs_s1) {
        const unsigned xbytes = (unsigned) (T * nb32 * kQ81);
        uint4* const xd = reinterpret_cast<uint4*>(sm + ox_s1);
        const uint4* const xs = reinterpret_cast<const uint4*>(P.lyq);
        for (int i = tid; i < (int) (xbytes / 16); i += CT) xd[i] = xs[i];
        cbar();
    }
    const int mt = wp >> 2, hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int ptid = tid - 256;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int u = 0; u < nunits; ++u) {
        const int pair = u / O_NCH, cch = u - pair * O_NCH;
        const int oi = 2 * pair + mt;
        XFrag xf;
        if (wp < 8 && oi < n_out) {
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const int k = 16 * cch + 4 * hb + k4;
                xf.b0[k4] = xf.b1[k4] = 0;
                if (g < T) {
                    const uint8_t* xb = xsm_s1 + ((size_t) g * nb32 + k) * kQ81;
                    if (oxs_s1) {
                        xf.b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                        xf.b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                    } else {
                        xf.b0[k4] = ldca32(xb + 4 + 4 * t);
                        xf.b1[k4] = ldca32(xb + 20 + 4 * t);
                    }
                }
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    const int col = 2 * t + e2;
                    const uint8_t* xd = xsm_s1 + ((size_t) col * nb32 + k) * kQ81;
                    xf.d8[k4][e2] = col < T ? (oxs_s1 ? __low2float(*reinterpret_cast<const half2*>(xd))
                                                      : __half2float(__ushort_as_half(ldca16(xd)))) : 0.0f;
                }
            }
        }
        if (wp >= 8) {
            const int rem = nunits - 1 - u;
            if (rem >= 2) cp_async_wait2();
            else if (rem == 1) cp_async_wait1();
            else cp_async_wait0();
        }
        cbar();
        if constexpr (ST) { if (u == 0 && tid == 0) stamp_at(p, b, ST_OFULL); }
        if (wp >= 8) {
            const int nu = u + 3;
            if (nu < nunits) {
                const int np = nu / O_NCH, nc = nu - np * O_NCH;
                out_pair_chunk_cp<FO>(P, sm, b, G, n_out, nu & 3, np, nc, ptid);
            }
        } else if (oi < n_out) {
            const uint8_t* cslot = reinterpret_cast<const uint8_t*>(sm) + (size_t) (u & 3) * (2 * ocs) + (size_t) mt * ocs;
            const int ot = b + oi * G;
            by_to<FO>(P.geo.to, [&](auto TY) {
                constexpr int TT = decltype(TY)::value, SB = Fmt<TT>::SB, CB = 2 * SB;
                uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                if constexpr (TT == 23) {
                    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
                    t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
                }
                const int offA = (CB & 15) == 0 ? 0 : (int) ((uintptr_t) (P.lwo + (size_t) (ot * 16 + g) * P.geo.orow + (size_t) cch * CB) & 15);
                const int offB = (CB & 15) == 0 ? 0 : (int) ((uintptr_t) (P.lwo + (size_t) (ot * 16 + g + 8) * P.geo.orow + (size_t) cch * CB) & 15);
                const uint8_t* const pp[2] = {cslot + g * crs + offA + sbi * SB, cslot + (g + 8) * crs + offB + sbi * SB};
                half_sb_terms<TT>(acc, pp, n, t, xf, t0, t1, t2, t3, P.grid);
            });
        }
        if (cch == O_NCH - 1) {
            if (wp < 8) {
                float* rw = red_s1 + wp * 16 * RC;
                if (2 * t + 1 < RC) {
                    rw[g * RC + 2 * t] = acc[0];
                    rw[g * RC + 2 * t + 1] = acc[1];
                    rw[(g + 8) * RC + 2 * t] = acc[2];
                    rw[(g + 8) * RC + 2 * t + 1] = acc[3];
                }
                acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
            }
            cbar();
            if (tid < 2 * 16 * RC) {
                const int rmt = tid / (16 * RC), rrem = tid - rmt * 16 * RC;
                const int row = rrem / RC, col = rrem % RC;
                const int oi2 = 2 * pair + rmt;
                if (oi2 < n_out && col < T) {
                    constexpr int WS = 16 * RC;
                    const float* rr2 = red_s1 + (rmt * 4 * 16 + row) * RC + col;
                    P.lbo[(size_t) col * O_NOUT + (b + oi2 * G) * 16 + row] = ((rr2[0] + rr2[WS]) + rr2[2 * WS]) + rr2[3 * WS];
                }
            }
            if (pair + 1 < npairs) cbar();
        }
    }
    if constexpr (ST) { if (tid == 0) stamp_at(p, b, ST_O_DONE); }
}

// DenseTcLayout::split2 / tile (whole tile in smem): 8 warps, chunks 2*j + ks in order.
template <int FO, int RC>
__device__ __forceinline__ void out_split2_tile_sm89(const MPerm& P, const uint8_t* slot, const uint8_t* xsm,
                                                     float* red, bool oxs, int wp, int g, int t, int nb32, int T) {
    if (wp >= 8) return;
    const int ors = P.geo.ors, osb = sb_bytes(P.geo.to);
    const int hb = wp & 3, ks = wp >> 2, sbi = hb >> 1, n = hb & 1;
    const uint8_t* rowA = slot + g * ors + sbi * osb;
    const uint8_t* rowB = slot + (g + 8) * ors + sbi * osb;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int j = 0; j < O_NIN / 1024; ++j) {
        const int cch = 2 * j + ks;
        XFrag xf;
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * cch + 4 * hb + k4;
            xf.b0[k4] = xf.b1[k4] = 0;
            if (g < T) {
                const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                if (oxs) {
                    xf.b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf.b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                } else {
                    xf.b0[k4] = ldca32(xb + 4 + 4 * t);
                    xf.b1[k4] = ldca32(xb + 20 + 4 * t);
                }
            }
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const int col = 2 * t + e2;
                const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                xf.d8[k4][e2] = col < T ? (oxs ? __low2float(*reinterpret_cast<const half2*>(xd))
                                               : __half2float(__ushort_as_half(ldca16(xd)))) : 0.0f;
            }
        }
        by_to<FO>(P.geo.to, [&](auto TY) {
            constexpr int TT = decltype(TY)::value, SB = Fmt<TT>::SB;
            uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            if constexpr (TT == 23) {
                const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
                t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
            }
            const uint8_t* const pp[2] = {rowA + cch * 2 * SB, rowB + cch * 2 * SB};
            half_sb_terms<TT>(acc, pp, n, t, xf, t0, t1, t2, t3, P.grid);
        });
    }
    float* rw = red + wp * 16 * RC;
    if (2 * t + 1 < RC) {
        rw[g * RC + 2 * t] = acc[0];
        rw[g * RC + 2 * t + 1] = acc[1];
        rw[(g + 8) * RC + 2 * t] = acc[2];
        rw[(g + 8) * RC + 2 * t + 1] = acc[3];
    }
}

#endif
