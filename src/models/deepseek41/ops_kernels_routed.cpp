// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"

namespace basalt::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_trellis(el) ? (const void*) staged_x_ : ex_xq_;
    if (layer_is_trellis(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    core::PeerExperts* active_peers[PeerArm::kMax] = {};
    int active_peer_cards[PeerArm::kMax] = {};
    int card_to_slot[PeerArm::kMax];
    std::fill_n(card_to_slot, PeerArm::kMax, -1);
    int n_peers = 0;
    if (tier_->peer_split().on()) {
        const auto& all_p = tier_->peers();
        for (size_t c = 0; c < all_p.size() && n_peers < PeerArm::kMax; ++c) {
            if (!all_p[c]) continue;
            active_peers[n_peers] = all_p[c].get();
            active_peer_cards[n_peers] = (int) c;
            if (c < PeerArm::kMax) card_to_slot[c] = n_peers;
            ++n_peers;
        }
    } else if (core::PeerExperts* single = tier_->peer_for(tl)) {
        const int c = tier_->peer_card_index(tl);
        active_peers[0] = single;
        active_peer_cards[0] = c;
        if (c >= 0 && c < PeerArm::kMax) card_to_slot[c] = 0;
        n_peers = 1;
    }
    PeerArm armed;
    if (n_peers > 0) {
        (void) cudaStreamQuery(st);
        for (int p = 0; p < n_peers; ++p)
            if (!active_peers[p]->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (n_peers > 0) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        const int64_t g_groups = core::policy::peer_groups(T);
        for (int p = 0; p < n_peers; ++p) {
            core::PeerExperts* peer = active_peers[p];
            if (layer_is_trellis(el) && !peer->p2p_output()) (void) peer_d_out(peer);
            if (!peer->arm(limited, h_x_, T, K, g_groups, err)) return false;
            armed.add(peer);
        }
    }
    await_ids(st, T * K);
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false;
    bool peer_has_work[PeerArm::kMax] = {};
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        if (lk.peer[i]) {
            const int pc = lk.peer_card[i];
            if (pc >= 0 && pc < PeerArm::kMax && card_to_slot[pc] >= 0) peer_has_work[card_to_slot[pc]] = true;
        }
    }
    int active_peer_count = 0, single_active_slot = -1;
    for (int p = 0; p < n_peers; ++p) {
        if (peer_has_work[p]) {
            ++active_peer_count;
            single_active_slot = p;
        }
    }
    const bool on_peer = active_peer_count > 0;
    const bool p2p_join = active_peer_count == 1 && !cpu && !reading &&
                          active_peers[single_active_slot]->p2p_output() &&
                          active_peers[single_active_slot]->p2p_signal();
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // Start the CPU pool immediately after fetch_rows so GPU 0's fetch_stream never gets a fake head start over the CPU.
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }
    // Dispatch peers in parallel on persistent worker threads when n_peers > 1; single peer stays inline.
    PeerLaunchGuard peer_guard;
    const bool multi_peer_async = n_peers > 1;
    if (multi_peer_async) {
        sc_->peer_launcher.ensure(n_peers);
        peer_guard.launcher = &sc_->peer_launcher;
        peer_guard.n = n_peers;
        for (int p = 0; p < n_peers; ++p) {
            if (peer_has_work[p]) {
                int32_t kind[kLookupK] = {};
                const int pc = active_peer_cards[p];
                for (int r = 0; r < T * K; ++r) {
                    const int u = uidx[r];
                    kind[r] = (!lk.peer[u] || lk.peer_card[u] != pc) ? 0 : lk.fetched[u] ? 3 : 2;
                }
                peer_guard.seqs[p] = sc_->peer_launcher.start(p, active_peers[p], tl, h_ids_, kind, T * K, true,
                                                              p2p_join ? peer_seq : 0u, /*do_finish=*/true);
            } else {
                peer_guard.seqs[p] =
                    sc_->peer_launcher.start(p, active_peers[p], tl, nullptr, nullptr, 0, false, 0u, /*do_finish=*/false);
            }
        }
    } else if (n_peers == 1) {
        if (peer_has_work[0]) {
            int32_t kind[kLookupK] = {};
            const int pc = active_peer_cards[0];
            for (int r = 0; r < T * K; ++r) {
                const int u = uidx[r];
                kind[r] = (!lk.peer[u] || lk.peer_card[u] != pc) ? 0 : lk.fetched[u] ? 3 : 2;
            }
            if (!active_peers[0]->raise(tl, h_ids_, kind, err, p2p_join ? peer_seq : 0u)) return false;
        } else {
            if (!active_peers[0]->raise(tl, nullptr, nullptr, err, 0u)) return false;
        }
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed.
    // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne)]. ptr starts at offset 0 (8-byte
    // aligned by dev_plan's 256-byte alignment).
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        constexpr size_t kMaxCompactWords = 3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxCompactWords * 4 <= kPlanSlotBytes, "packed window plan fits plan slot");
        uint32_t words[kMaxCompactWords];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int total_words = off_tok + ne;
        std::memcpy(words, pl.ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, pl.start, (size_t) (ng + 1) * sizeof(int32_t));
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, pl.dst, (size_t) ne * sizeof(int32_t));
        std::memcpy(words + off_tok, pl.tok, (size_t) ne * sizeof(int32_t));
        put_words(words, dev_plan, total_words, stream);
        auto* dp = static_cast<uint32_t*>(dev_plan);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il],
                                               reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + off_start),
                                               reinterpret_cast<const int32_t*>(dp + off_ng),
                                               reinterpret_cast<const int32_t*>(dp + off_dst),
                                               reinterpret_cast<const int32_t*>(dp + off_tok), ng, ne, act_buf, ex_scr_,
                                               ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_fitq(el)) {
            unsigned long long ptr[core::ExpertTier::kMaxK];
            int32_t gstart[core::ExpertTier::kMaxK + 1];
            int32_t dst[kLookupK], tok_i[kLookupK];
            uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
            int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
            size_t up_off_of[core::ExpertTier::kMaxK];
            const size_t tail_bytes = kernels::cpu::fitq_expert_tail_bytes(n, g_.n_ff_exp);
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
                const kernels::NativeExpertLayout lb = kernels::fitq_expert_layout(gt, dt, n, g_.n_ff_exp);
                ptr[ng] = (unsigned long long) lk.dev[i];
                gstart[ng] = ne;
                vec_off[ng] = (uint32_t) (lb.bytes - tail_bytes);
                dn_off[ng] = (uint32_t) lb.down_off;
                gu_t_of[ng] = gt;
                d_t_of[ng] = dt;
                up_off_of[ng] = lb.up_off;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    dst[ne] = row[j];
                    tok_i[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            if (ng == 0) return true;
            gstart[ng] = ne;
            int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
            constexpr int kMaxFqBuckets = kernels::cpu::kFitqCodeCount;
            kernels::FitqRateBucket gu_b[kMaxFqBuckets], d_b[kMaxFqBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[g0]) {
                    const int t = gu_t_of[g0], off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                    gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                }
                if (!ddone[g0]) {
                    const int t = d_t_of[g0], off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
            uint32_t words[kMaxV8Words];
            const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1;
            const int off_tok = off_dst + ne, off_vec = off_tok + ne, off_dn = off_vec + ng;
            const int off_gui = off_dn + ng, off_di = off_gui + ng, total_words = off_di + ng;
            std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            std::memcpy(words + off_dst, dst, (size_t) ne * 4);
            std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
            std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
            std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
            std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
            std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
            put_words(words, dev_plan_base, total_words, stream);
            auto* dp = (uint32_t*) dev_plan_base;
            kernels::fitq_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                            dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                            ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
            return true;
        }
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            if (!tier_->await_fetch(st, err)) return false;
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    // Ensure all peer shares have finished raising (so dma_row_of is populated) and fetched experts are queued.
    if (multi_peer_async) {
        for (int p = 0; p < n_peers; ++p)
            if (!sc_->peer_launcher.wait_launched(p, peer_guard.seqs[p], err)) return false;
    } else if (n_peers == 1) {
        if (!active_peers[0]->run_fetched(err)) return false;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second cards' rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    bool peer_p2p[PeerArm::kMax] = {};
    float* peer_out[PeerArm::kMax] = {};
    for (int p = 0; p < n_peers; ++p) {
        peer_p2p[p] = active_peers[p]->p2p_output();
        peer_out[p] = (!peer_p2p[p] && active_peers[p]->dma_out()) ? peer_d_out(active_peers[p]) : nullptr;
    }
    static_assert(kMaxRows <= 64, "host_mask bitset covers every window row");
    WindowRowPtrs rp{};
    int host_idx[kMaxRows][kMaxK] = {};
    int host_cnt[kMaxRows] = {};
    int reduce_toks[kMaxRows] = {};
    int n_reduce = 0;
    uint64_t host_mask = 0;
    const bool can_host_reduce = h_w_ && h_host_sum_ && d_host_sum_;
    for (int t = 0; t < T; ++t) {
        int hc = 0;
        for (int k = 0; k < K; ++k) {
            const int r = t * K + k;
            const int u = uidx[r];
            if (lk.dev[u]) {
                rp.p[r] = ex_rows_ + (size_t) r * n;
            } else if (lk.dropped[u]) {
                rp.p[r] = tier_->zero_row();
            } else if (lk.peer[u]) {
                const int pc = lk.peer_card[u];
                const int pslot = (pc >= 0 && pc < PeerArm::kMax) ? card_to_slot[pc] : -1;
                if (pslot >= 0 && peer_p2p[pslot]) {
                    rp.p[r] = ex_rows_ + (size_t) r * n;
                } else if (pslot >= 0 && peer_out[pslot]) {
                    const int dr = active_peers[pslot]->dma_row_of(r);
                    if (dr >= 0) {
                        rp.p[r] = peer_out[pslot] + (size_t) dr * n;
                    } else {
                        host_idx[t][hc++] = r;
                        rp.p[r] = d_rows_ + (size_t) r * n;
                    }
                } else {
                    host_idx[t][hc++] = r;
                    rp.p[r] = d_rows_ + (size_t) r * n;
                }
            } else {
                host_idx[t][hc++] = r;
                rp.p[r] = d_rows_ + (size_t) r * n;
            }
        }
        host_cnt[t] = hc;
        if (can_host_reduce && hc >= 2) {
            host_mask |= (1ull << t);
            reduce_toks[n_reduce++] = t;
            for (int j = 0; j < hc; ++j) rp.p[host_idx[t][j]] = nullptr;
        }
    }
    if (p2p_join) {
        kernels::wait_word(d_peer_join_, peer_seq, stream);
    } else if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out, host_mask ? d_host_sum_ : nullptr, host_mask);
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read = false;
    // Run any deferred host overlap work (including pre-launching the next layer's captured head graph) while GPU,
    // peer, and CPU experts are all executing concurrently.
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
        (void) cudaStreamQuery(st);
    }
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (cpu) join.now();
    if (reading) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;
    }
    if (cpu || reading) tier_->promote(tl, lk);
    const bool defer_peer_finish = p2p_join && n_peers == 1 && shared_out != nullptr && il + 1 < g_.n_layers &&
                                     tier_->peer_for(tl + 1) == active_peers[0];
    if (multi_peer_async) {
        if (!peer_guard.join_all(err)) return false;
    } else if (!defer_peer_finish && n_peers == 1) {
        if (!active_peers[0]->finish(nullptr, err)) return false;
    }
    if (n_reduce > 0) {
        struct HostReduceCtx {
            const float* h_rows;
            const float* h_w;
            float* h_host_sum;
            const int (*host_idx)[kMaxK];
            const int* host_cnt;
            const int* reduce_toks;
            int n;
        } rctx{h_rows_, h_w_, h_host_sum_, host_idx, host_cnt, reduce_toks, n};
        auto do_tok = [](void* p, int i) {
            const auto* c = static_cast<const HostReduceCtx*>(p);
            const int t = c->reduce_toks[i];
            const int cnt = c->host_cnt[t];
            const float* srcs[kMaxK];
            float ws[kMaxK];
            for (int j = 0; j < cnt; ++j) {
                const int r = c->host_idx[t][j];
                srcs[j] = c->h_rows + (size_t) r * c->n;
                ws[j] = c->h_w[r];
            }
            kernels::cpu::weighted_sum_rows_f32(c->h_host_sum + (size_t) t * c->n, srcs, ws, cnt, c->n);
        };
        if (n_reduce >= 2 && tier_->pool() && tier_->pool()->active_workers() >= 2)
            tier_->pool()->parallel_for(n_reduce, do_tok, &rctx);
        else
            for (int i = 0; i < n_reduce; ++i) do_tok(&rctx, i);
    }
    jw.raise();
    tier_->pump(-1, 2 + T);
    return overlap_ok;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::await_ids(cudaStream_t st, int n_ids) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err, const float* x) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_trellis(el) ? (const void*) (x ? x : staged_x_) : ex_xq_;
    if (layer_is_trellis(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    core::PeerExperts* active_peers[PeerArm::kMax] = {};
    int active_peer_cards[PeerArm::kMax] = {};
    int card_to_slot[PeerArm::kMax];
    std::fill_n(card_to_slot, PeerArm::kMax, -1);
    int n_peers = 0;
    if (tier_->peer_split().on()) {
        const auto& all_p = tier_->peers();
        for (size_t c = 0; c < all_p.size() && n_peers < PeerArm::kMax; ++c) {
            if (!all_p[c]) continue;
            active_peers[n_peers] = all_p[c].get();
            active_peer_cards[n_peers] = (int) c;
            if (c < PeerArm::kMax) card_to_slot[c] = n_peers;
            ++n_peers;
        }
    } else if (core::PeerExperts* single = tier_->peer_for(tl)) {
        const int c = tier_->peer_card_index(tl);
        active_peers[0] = single;
        active_peer_cards[0] = c;
        if (c >= 0 && c < PeerArm::kMax) card_to_slot[c] = 0;
        n_peers = 1;
    }
    PeerArm armed;
    if (n_peers > 0) {
        (void) cudaStreamQuery(st);
        for (int p = 0; p < n_peers; ++p)
            if (!active_peers[p]->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);
    if (n_peers > 0) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        const int64_t g_groups = core::policy::peer_groups(1);
        for (int p = 0; p < n_peers; ++p) {
            core::PeerExperts* peer = active_peers[p];
            if (layer_is_trellis(el) && !peer->p2p_output()) (void) peer_d_out(peer);
            if (!peer->arm(limited, h_x_, 1, K, g_groups, err)) return false;
            armed.add(peer);
        }
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false;
    bool peer_has_work[PeerArm::kMax] = {};
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        if (lk.peer[k]) {
            const int pc = lk.peer_card[k];
            if (pc >= 0 && pc < PeerArm::kMax && card_to_slot[pc] >= 0) peer_has_work[card_to_slot[pc]] = true;
        }
    }
    int active_peer_count = 0, single_active_slot = -1;
    for (int p = 0; p < n_peers; ++p) {
        if (peer_has_work[p]) {
            ++active_peer_count;
            single_active_slot = p;
        }
    }
    const bool on_peer = active_peer_count > 0;
    const bool p2p_join = active_peer_count == 1 && !cpu && !reading &&
                          active_peers[single_active_slot]->p2p_output() &&
                          active_peers[single_active_slot]->p2p_signal();
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // Start the CPU pool immediately after fetch so GPU 0's fetch_stream never gets a fake head start over the CPU.
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
    }
    // Dispatch peers in parallel on persistent worker threads when n_peers > 1; single peer stays inline.
    PeerLaunchGuard peer_guard;
    const bool multi_peer_async = n_peers > 1;
    if (multi_peer_async) {
        sc_->peer_launcher.ensure(n_peers);
        peer_guard.launcher = &sc_->peer_launcher;
        peer_guard.n = n_peers;
        for (int p = 0; p < n_peers; ++p) {
            if (peer_has_work[p]) {
                int32_t kind[kLookupK] = {};
                const int pc = active_peer_cards[p];
                for (int k = 0; k < K; ++k)
                    kind[k] = (!lk.peer[k] || lk.peer_card[k] != pc) ? 0 : lk.fetched[k] ? 3 : 2;
                peer_guard.seqs[p] = sc_->peer_launcher.start(p, active_peers[p], tl, lk.experts, kind, K, true,
                                                              p2p_join ? peer_seq : 0u, /*do_finish=*/true);
            } else {
                peer_guard.seqs[p] =
                    sc_->peer_launcher.start(p, active_peers[p], tl, nullptr, nullptr, 0, false, 0u, /*do_finish=*/false);
            }
        }
    } else if (n_peers == 1) {
        if (peer_has_work[0]) {
            int32_t kind[kLookupK] = {};
            const int pc = active_peer_cards[0];
            for (int k = 0; k < K; ++k)
                kind[k] = (!lk.peer[k] || lk.peer_card[k] != pc) ? 0 : lk.fetched[k] ? 3 : 2;
            if (!active_peers[0]->raise(tl, lk.experts, kind, err, p2p_join ? peer_seq : 0u)) return false;
        } else {
            if (!active_peers[0]->raise(tl, nullptr, nullptr, err, 0u)) return false;
        }
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            if (layer_is_fitq(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t tail_bytes = kernels::cpu::fitq_expert_tail_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb = kernels::fitq_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng; dst[ng] = k; tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - tail_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt; d_t_of[ng] = dt; up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::FitqRateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1;
                const int off_tok = off_dst + ng, off_vec = off_tok + ng, off_dn = off_vec + ng;
                const int off_gui = off_dn + ng, off_di = off_gui + ng, total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::fitq_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                                (const int32_t*) (dp + off_di), d_b, n_d, ng, (const float*) act_buf,
                                                ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
                return;
            }
            if (layer_is_exl3(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il]);
                return;
            }
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                    kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
        const auto gpu_share = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ce == cudaSuccess && ci == cudaErrorMemoryAllocation) {   // only retry a successfully captured body
                    (void) cudaGetLastError();
                    exec = nullptr;
                    gpu_share();
                } else if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            if (exec && core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            tier_->release_fetch(st);
        }
    }
    // Ensure all peer shares have finished raising (so dma_row_of is populated) and fetched experts are queued.
    if (multi_peer_async) {
        for (int p = 0; p < n_peers; ++p)
            if (!sc_->peer_launcher.wait_launched(p, peer_guard.seqs[p], err)) return false;
    } else if (n_peers == 1) {
        if (!active_peers[0]->run_fetched(err)) return false;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second cards' rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    bool peer_p2p[PeerArm::kMax] = {};
    float* peer_out[PeerArm::kMax] = {};
    for (int p = 0; p < n_peers; ++p) {
        peer_p2p[p] = active_peers[p]->p2p_output();
        peer_out[p] = (!peer_p2p[p] && active_peers[p]->dma_out()) ? peer_d_out(active_peers[p]) : nullptr;
    }
    RowPtrs rp{};
    int host_idx[kMaxK] = {};
    int host_cnt = 0;
    for (int k = 0; k < K; ++k) {
        if (lk.dev[k]) {
            rp.p[k] = ex_rows_ + (size_t) k * g_.n_embd;
        } else if (lk.dropped[k]) {
            rp.p[k] = tier_->zero_row();
        } else if (lk.peer[k]) {
            const int pc = lk.peer_card[k];
            const int pslot = (pc >= 0 && pc < PeerArm::kMax) ? card_to_slot[pc] : -1;
            if (pslot >= 0 && peer_p2p[pslot]) {
                rp.p[k] = ex_rows_ + (size_t) k * g_.n_embd;
            } else if (pslot >= 0 && peer_out[pslot]) {
                const int dr = active_peers[pslot]->dma_row_of(k);
                if (dr >= 0) {
                    rp.p[k] = peer_out[pslot] + (size_t) dr * g_.n_embd;
                } else {
                    host_idx[host_cnt++] = k;
                    rp.p[k] = d_rows_ + (size_t) k * g_.n_embd;
                }
            } else {
                host_idx[host_cnt++] = k;
                rp.p[k] = d_rows_ + (size_t) k * g_.n_embd;
            }
        } else {
            host_idx[host_cnt++] = k;
            rp.p[k] = d_rows_ + (size_t) k * g_.n_embd;
        }
    }
    const bool use_host_sum = h_w_ && h_host_sum_ && d_host_sum_ && host_cnt >= 2;
    if (use_host_sum) {
        for (int j = 0; j < host_cnt; ++j) rp.p[host_idx[j]] = nullptr;
    }
    if (p2p_join) {
        kernels::wait_word(d_peer_join_, peer_seq, stream);
    } else if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out, use_host_sum ? d_host_sum_ : nullptr);
    tier_->mark_gap(st);
    for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
        (void) cudaStreamQuery(st);
    }
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (cpu) join.now();
    if (reading) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, nullptr, nullptr, nullptr, h_rows_, err)) return false;
    }
    if (cpu || reading) tier_->promote(tl, lk);
    const bool defer_peer_finish = p2p_join && n_peers == 1 && shared_out != nullptr && il + 1 < g_.n_layers &&
                                     tier_->peer_for(tl + 1) == active_peers[0];
    if (multi_peer_async) {
        if (!peer_guard.join_all(err)) return false;
    } else if (!defer_peer_finish && n_peers == 1) {
        if (!active_peers[0]->finish(nullptr, err)) return false;
    }
    if (use_host_sum) {
        const float* srcs[kMaxK];
        float ws[kMaxK];
        for (int j = 0; j < host_cnt; ++j) {
            const int k = host_idx[j];
            srcs[j] = h_rows_ + (size_t) k * g_.n_embd;
            ws[j] = h_w_[k];
        }
        kernels::cpu::weighted_sum_rows_f32(h_host_sum_, srcs, ws, host_cnt, g_.n_embd);
    }
    jw.raise();
    tier_->pump(-1, 3);
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    const bool gu_fq = kernels::cpu::fitq_dense_supported(gt->type) || kernels::cpu::fitq_dense_supported(up->type);
    const bool dn_fq = kernels::cpu::fitq_dense_supported(dn->type);
    if (gu_fq && dn_fq && gt->type == up->type && m_.sh_gu_same_sign_in(il) &&
        !touched(il, At::Gate) && !touched(il, At::Up) && !touched(il, At::Down)) {
        kernels::fitq_dense_pair_swiglu_down(gt->type, gt->fitq_hdr, gt->ptr, up->fitq_hdr, up->ptr,
                                             dn->type, dn->fitq_hdr, dn->ptr, x, sh_g_, sh_u_, out,
                                             kAttnEmbd, nf, T, g_.clamp_shexp[(size_t) il], sh_q1_, sh_q2_, stream);
        adapt(il, {{At::DownAfter, out}}, out, T, 0, stream);
        return true;
    }
    if (gu_fq) {
        dense_f32(*gt, x, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        dense_f32(*up, x, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
        if (gt->type == 46 && up->type == 46) {
            kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
        } else {
            kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
            kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
        }
    }
    adapt(il, {{At::Gate, sh_g_}, {At::Up, sh_u_}}, x, T, 0, stream);
    if (dn_fq) {
        kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, T, nf, nf, stream);
        kernels::fitq_dense_gemm(dn->type, dn->fitq_hdr, dn->ptr, sh_h_, out, nf, kAttnEmbd, T, sh_q2_, stream);
        if (touched(il, At::Down)) adapt(il, {{At::Down, out}}, sh_h_, T, 0, stream);
    } else {
        const int64_t n_act = (int64_t) nf * T;
        if ((n_act & 31) == 0) {
            kernels::swiglu_clamped_q8_1(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_q2_, n_act, stream);
        } else {
            kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, 1, n_act, n_act, stream);
            kernels::native_quantize_q8_1(sh_h_, sh_q2_, nf, T, stream);
        }
        kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
        if (touched(il, At::Down)) {
            kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, T, nf, nf, stream);
            adapt(il, {{At::Down, out}}, sh_h_, T, 0, stream);
        }
    }
    adapt(il, {{At::DownAfter, out}}, out, T, 0, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
