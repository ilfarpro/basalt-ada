// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, multi-peer STQ/EXL3 routed path with
// host-staged activation broadcast, peer-side FP32 reduction, and deterministic in-place accumulation into out[T][n].
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace basalt::models::deepseek41 {

bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                                cudaStream_t st, std::string& err) {
    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;

    // Gather all open peer GPUs for chunks >= 64 tokens (below that, x-copy and return latency outweigh parallelism).
    std::vector<size_t> active_cards;
    int owner_idx = -1;
    if (T >= 64 && tier_ && !stq_peers_.empty()) {
        const int tier_owner = tier_->peer_card_index(tl);
        for (size_t c = 0; c < stq_peers_.size(); ++c) {
            StqPeerPrefill* p = stq_peers_[c].get();
            if (!p || !p->is_open()) continue;
            // Without rows_, P2P peers need peer-side reduction (d_acc_) to return outputs cleanly.
            if (p->can_p2p() && !p->can_reduce()) continue;
            if ((int) c == tier_owner) owner_idx = (int) active_cards.size();
            active_cards.push_back(c);
        }
    }
    const bool use_peers = !active_cards.empty();

    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
        if (w_staged_layer_ != il) {
            basalt::core::device_copy(h_w_ids_, w, (size_t) T * (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
        }
        w_staged_layer_ = -1;
    } else {
        cudaStreamSynchronize(st);
        basalt::core::device_copy(h_ids_, ids, (size_t) T * (size_t) K * 4, cudaMemcpyDeviceToHost);
        basalt::core::device_copy(h_w_ids_, w, (size_t) T * (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
    }

    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const tok_h = h_tok_[buf];
    float* const w_h = h_w_exp_[buf];

    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    for (int p = 0; p < T * K; ++p) {
        if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[p]].push_back(p);
    }

    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
    };
    const int64_t v8_cap = std::min<int64_t>(stq_v8_max_rows_, kStqChunkRows);
    std::vector<ActiveExp> res_small, other, file_list, owner_homes, ram_list;
    double main_bytes = 0.0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        ae.L = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) ae.src = tier_->locate(tl, e);
        const bool is_file = !ae.src.dev && !ae.src.pinned && !ae.src.peer;
        if (use_peers) {
            if (ae.src.peer && owner_idx >= 0) {
                owner_homes.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;
        }
        if (ae.src.dev && ae.ne <= kStqFusedRows && v8_cap >= kStqFusedRows)
            res_small.push_back(ae);
        else if (is_file)
            file_list.push_back(ae);
        else
            other.push_back(ae);
    }

    const size_t np = active_cards.size();
    std::vector<std::vector<ActiveExp>> peer_lists(np);
    std::vector<uint8_t> peer_f16_ok(np, 0);
    if (use_peers && (!ram_list.empty() || !owner_homes.empty())) {
        uint64_t fused_ram_bytes = 0, fused_owner_bytes = 0;
        for (const ActiveExp& ae : ram_list)
            if (ae.ne <= kStqFusedRows) fused_ram_bytes += ae.ebytes;
        for (const ActiveExp& ae : owner_homes)
            if (ae.ne <= kStqFusedRows) fused_owner_bytes += ae.ebytes;
        const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
        const bool ram_f16_ok = (x_f16_ != nullptr && fused_ram_bytes * 2 < x_f16_bytes);

        bool all_f16 = ram_f16_ok;
        if (owner_idx >= 0) {
            if (ram_f16_ok && fused_owner_bytes == 0) {
                all_f16 = true;
            } else if (ram_f16_ok && (fused_owner_bytes + fused_ram_bytes) * 2 < x_f16_bytes) {
                size_t wr = 0;
                for (size_t i = 0; i < owner_homes.size(); ++i) {
                    if (owner_homes[i].ne <= kStqFusedRows) {
                        main_bytes += (double) owner_homes[i].ebytes;
                        other.push_back(owner_homes[i]);
                    } else {
                        owner_homes[wr++] = owner_homes[i];
                    }
                }
                owner_homes.resize(wr);
                all_f16 = true;
            } else {
                all_f16 = false;
            }
        }
        // Keep all peers on the same activation precision so GPU 0 never D2Hs both x_f16 and x_f32 in one layer.
        for (size_t p = 0; p < np; ++p) peer_f16_ok[p] = all_f16 ? 1 : 0;

        std::vector<ActiveExp> ram_elig;
        ram_elig.reserve(ram_list.size());
        for (const ActiveExp& ae : ram_list) {
            if (all_f16 && ae.ne <= kStqFusedRows) {
                main_bytes += (double) ae.ebytes;
                other.push_back(ae);
            } else {
                ram_elig.push_back(ae);
            }
        }
        std::sort(owner_homes.begin(), owner_homes.end(),
                  [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
        std::sort(ram_elig.begin(), ram_elig.end(),
                  [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });

        auto exp_work = [](int64_t ne) -> double {
            return ne > kStqFusedRows ? (220.0 + 0.50 * (double) ne) : (35.0 + (double) ne);
        };
        double main_work = 0.0;
        for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
        for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);
        for (const ActiveExp& ae : file_list) main_work += exp_work(ae.ne);

        std::vector<prefillp::StqPeerCard> cards(np);
        double link0 = 0.0, rows0 = 0.0;
        for (size_t p = 0; p < np; ++p) {
            StqPeerPrefill* sp = stq_peers_[active_cards[p]].get();
            const prefill::ShareRates* r = tier_->share_rates_for_card(active_cards[p]);
            if (r) {
                link0 = r->link0;
                rows0 = r->rows0;
                cards[p].link = r->link1;
                cards[p].rows_rate = r->rows1;
            }
            cards[p].can_p2p = sp->can_p2p();
            cards[p].f16_ok = (peer_f16_ok[p] != 0);
            cards[p].can_reduce = sp->can_reduce();
        }
        std::vector<prefillp::StqPeerItem> o_items, r_items;
        o_items.reserve(owner_homes.size());
        r_items.reserve(ram_elig.size());
        for (const ActiveExp& ae : owner_homes) o_items.push_back({ae.ne, ae.ebytes});
        for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes});

        const prefillp::StqMultiPeerSplit split = prefillp::plan_stq_multi_peer_split(
            link0, rows0, T, n, kStqFusedRows, main_work, main_bytes, cards, owner_idx, o_items, r_items);
        if (owner_idx >= 0) {
            const size_t pull = split.pull_from_owner;
            if (pull > 0) {
                other.insert(other.end(), owner_homes.begin(), owner_homes.begin() + (ptrdiff_t) pull);
                owner_homes.erase(owner_homes.begin(), owner_homes.begin() + (ptrdiff_t) pull);
            }
            peer_lists[(size_t) owner_idx] = std::move(owner_homes);
        }
        for (size_t i = 0; i < ram_elig.size(); ++i) {
            const int dst = split.ram_owner[i];
            if (dst >= 0 && (size_t) dst < np)
                peer_lists[(size_t) dst].push_back(ram_elig[i]);
            else
                other.push_back(ram_elig[i]);
        }
    }

    // Run VRAM-large and RAM experts before file-backed experts so the async NVMe prefetch fills the ring first.
    other.insert(other.end(), file_list.begin(), file_list.end());

    int32_t tok_n = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                tok_h[tok_n] = p / K;
                w_h[tok_n] = h_w_ids_[p];
                ++tok_n;
            }
        }
    };
    assign_rows(res_small);
    assign_rows(other);
    std::vector<int64_t> peer_pos(np, 0);
    for (size_t p = 0; p < np; ++p) {
        peer_pos[p] = tok_n;
        assign_rows(peer_lists[p]);
    }
    if (tok_n > 0) {
        cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(w_exp_, w_h, (size_t) tok_n * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "deepseek41: cublasSetStream failed in STQ prefill";
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const float limit = g_.clamp_exp[(size_t) il];
    auto* const x_f16 = (uint16_t*) xq1_;
    auto* const h_f16 = (uint16_t*) xq2_;

    bool any_peer_f16 = false;
    bool need_h_f16 = false, need_h_f32 = false;
    for (size_t p = 0; p < np; ++p) {
        if (peer_lists[p].empty()) continue;
        StqPeerPrefill* sp = stq_peers_[active_cards[p]].get();
        bool any_fused = false;
        for (const ActiveExp& ae : peer_lists[p])
            if (ae.ne <= kStqFusedRows) any_fused = true;
        const bool use_f16 = (x_f16_ != nullptr && !any_fused);
        peer_f16_ok[p] = use_f16 ? 1 : 0;
        if (use_f16) any_peer_f16 = true;
        if (!sp->can_p2p()) {
            if (use_f16 && stq_h_x_f16_ != nullptr) need_h_f16 = true;
            else if (!use_f16 && stq_h_x_ != nullptr) need_h_f32 = true;
        }
    }
    if (x_f16_ && (!other.empty() || any_peer_f16))
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

    // Host-staged activation broadcast for non-P2P peers: copy x_f16 / x ONCE D2H on d2h_st_ so all non-P2P peers
    // read concurrently from portable pinned RAM instead of serializing through CUDA's blocking bounce path.
    if ((need_h_f16 || need_h_f32) && d2h_st_ != nullptr) {
        cudaEventRecord(x_cast_ev_, st);
        cudaStreamWaitEvent(d2h_st_, x_cast_ev_, 0);
        if (need_h_f16) {
            for (StqPeerPrefill* prev : prev_h_f16_peers_) {
                if (void* ev = prev->x_done_event()) cudaStreamWaitEvent(d2h_st_, (cudaEvent_t) ev, 0);
            }
            cudaMemcpyAsync(stq_h_x_f16_, x_f16_, (size_t) T * (size_t) n * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                            d2h_st_);
            cudaEventRecord(x_h_f16_ready_ev_, d2h_st_);
            prev_h_f16_peers_.clear();
        }
        if (need_h_f32) {
            for (StqPeerPrefill* prev : prev_h_f32_peers_) {
                if (void* ev = prev->x_done_event()) cudaStreamWaitEvent(d2h_st_, (cudaEvent_t) ev, 0);
            }
            cudaMemcpyAsync(stq_h_x_, x, (size_t) T * (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, d2h_st_);
            cudaEventRecord(x_h_f32_ready_ev_, d2h_st_);
            prev_h_f32_peers_.clear();
        }
    }

    // Launch all active peers asynchronously before main GPU 0 starts its own phases.
    MultiPeerGuard pj;
    pj.stream = st;
    std::vector<size_t> launched;
    for (size_t p = 0; p < np; ++p) {
        if (peer_lists[p].empty()) continue;
        StqPeerPrefill* sp = stq_peers_[active_cards[p]].get();
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_lists[p].size());
        for (const ActiveExp& ae : peer_lists[p]) {
            StqPeerPrefill::Expert pe;
            pe.blob = ae.src.peer ? ae.src.peer : ae.src.pinned;
            pe.on_peer = ae.src.peer != nullptr;
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = tok_h + ae.pos;
            pe.n = (int) ae.ne;
            pe.out_off = ae.pos - peer_pos[p];
            peer_ex.push_back(pe);
        }
        StqPeerPrefill::RunOptions opts;
        opts.w_rows = w_h + peer_pos[p];
        opts.force_reduce = sp->can_p2p();
        const bool use_f16 = (peer_f16_ok[p] != 0);
        if (!sp->can_p2p() && d2h_st_ != nullptr) {
            if (use_f16 && stq_h_x_f16_ != nullptr) {
                opts.h_x_src = stq_h_x_f16_;
                opts.h_x_is_f16 = true;
                opts.h_x_ready_ev = x_h_f16_ready_ev_;
            } else if (!use_f16 && stq_h_x_ != nullptr) {
                opts.h_x_src = stq_h_x_;
                opts.h_x_is_f16 = false;
                opts.h_x_ready_ev = x_h_f32_ready_ev_;
            }
        }
        if (!sp->run(x, T, limit, peer_ex, nullptr, st, err, use_f16 ? x_f16_ : nullptr, opts)) return false;
        pj.peers.push_back(sp);
        pj.armed = true;
        launched.push_back(p);
        if (!sp->can_p2p() && opts.h_x_src != nullptr) {
            if (opts.h_x_is_f16) prev_h_f16_peers_.push_back(sp);
            else prev_h_f32_peers_.push_back(sp);
        }
    }

    // Zero out[T][n] once on main stream for deterministic in-place weighted accumulation across all phases.
    cudaMemsetAsync(out, 0, (size_t) T * (size_t) n * sizeof(float), st);

    // Phase 1: batch VRAM-resident small experts (ne <= kStqFusedRows) via exl3_expert_grouped_v8 -> stq_out_chunk_[0]
    // followed by race-free gather_weighted_add_grouped into out.
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0, u_tok_off = 0, u_start_off = 0, u_row_off = 0;
        std::vector<std::pair<int32_t, int32_t>> pairs;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= v8_cap) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            kernels::Exl3RateBucket gu_b[32], d_b[32];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= 32) {
                        err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= 32) {
                        err = "deepseek41: too many distinct STQ down rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            uint32_t* const hp = h_base + plan_off;
            uint32_t* const dp = d_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

            // Build deterministic unique-token grouping for this v8 batch.
            pairs.resize((size_t) batch_rows);
            for (int32_t r = 0; r < (int32_t) batch_rows; ++r)
                pairs[(size_t) r] = {tok_h[batch_pos + r], r};
            std::sort(pairs.begin(), pairs.end());
            int32_t* const hut = h_u_tok_[buf] + u_tok_off;
            int32_t* const hus = h_u_start_[buf] + u_start_off;
            int32_t* const hur = h_u_row_[buf] + u_row_off;
            float* const huw = h_u_w_[buf] + u_row_off;
            int n_utok = 0;
            for (size_t k = 0; k < pairs.size();) {
                const int32_t t = pairs[k].first;
                hus[n_utok] = (int32_t) k;
                hut[n_utok] = t;
                while (k < pairs.size() && pairs[k].first == t) {
                    const int32_t r = pairs[k].second;
                    hur[k] = r;
                    huw[k] = w_h[batch_pos + r];
                    ++k;
                }
                ++n_utok;
            }
            hus[n_utok] = (int32_t) pairs.size();
            cudaMemcpyAsync(d_u_tok_ + u_tok_off, hut, (size_t) n_utok * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_u_start_ + u_start_off, hus, ((size_t) n_utok + 1) * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_u_row_ + u_row_off, hur, pairs.size() * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_u_w_ + u_row_off, huw, pairs.size() * sizeof(float), cudaMemcpyHostToDevice, st);

            kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            ident_, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_,
                                            stq_out_chunk_[0], st, limit);
            gather_weighted_add_grouped(stq_out_chunk_[0], d_u_tok_ + u_tok_off, d_u_start_ + u_start_off,
                                        d_u_row_ + u_row_off, d_u_w_ + u_row_off, n_utok, n, out, st);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            u_tok_off += (size_t) n_utok;
            u_start_off += (size_t) n_utok + 1;
            u_row_off += pairs.size();
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (double-buffered FP16 dequant + GEMM),
    // accumulating each expert's output directly into out via scatter_weighted_add (unique tokens per expert).
    int file_since_ev = 0;
    for (size_t i = 0; i < other.size(); ++i) {
        const ActiveExp& ae = other[i];
        const int e = ae.e;
        const int64_t pos = ae.pos;
        const int64_t ne = ae.ne;
        const kernels::NativeExpertLayout& L = ae.L;
        const uint64_t ebytes = ae.ebytes;
        const core::ExpertTier::Source& src = ae.src;
        const void* blob_dev = nullptr;
        Stage* staged = nullptr;
        if (src.dev) {
            blob_dev = src.dev;
        } else {
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_ && tier_->peer_for(tl)) {
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                const cudaError_t pe =
                    cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, tier_->peer_for(tl)->device(), (size_t) ebytes, copy_);
                if (pe != cudaSuccess) {
                    err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else if (pf_on_ && tl >= 0 && (size_t) tl < pf_idx_.size() && pf_idx_[(size_t) tl][(size_t) e] >= 0) {
                const int64_t seq = pf_base_[(size_t) tl] + pf_idx_[(size_t) tl][(size_t) e];
                if (!wait_ready(seq, err)) return false;
                const uint8_t* rptr = ring_ + (size_t) (seq % ring_pieces_) * slot_;
                cudaMemcpyAsync(B.blobs, rptr, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                if (++file_since_ev >= 8) {
                    if (!record_pf_copy(seq + 1, err)) return false;
                    release_done(false);
                    file_since_ev = 0;
                }
            } else {
                cudaEventSynchronize(B.copied);
                const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            blob_dev = B.blobs;
        }
        if (ne <= kStqFusedRows) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const size_t pslot = (size_t) buf * (size_t) NE + i;
            StqFusedPlan& hp = h_fused_plan_[pslot];
            hp.ptr = (unsigned long long) blob_dev;
            hp.start[0] = 0;
            hp.start[1] = (int32_t) ne;
            hp.ng = 1;
            StqFusedPlan* dp = stq_fused_plan_ + pslot;
            cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_, tok_all_ + pos, 1, ne, x,
                                         stq_fused_scr_, stq_out_chunk_[0], st, 1, limit);
            scatter_weighted_add(stq_out_chunk_[0], tok_all_ + pos, w_exp_ + pos, ne, n, out, st);
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        kernels::exl3_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
        kernels::exl3_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (staged) cudaEventRecord(staged->done, dq_st_);

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        const int64_t chunk_rows = std::min<int64_t>(kStqChunkRows, max_rows_);
        for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
            const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
            if (x_f16_)
                gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
            else
                gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d], CUDA_R_16F, n,
                             x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill gate/up GEMM failed";
                return false;
            }
            swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d], CUDA_R_16F, ff,
                             h_f16, CUDA_R_16F, ff, &zero, stq_out_chunk_[0], CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill down GEMM failed";
                return false;
            }
            scatter_weighted_add(stq_out_chunk_[0], tok_all_ + pos + r0, w_exp_ + pos + r0, nc, n, out, st);
        }
        cudaEventRecord(dq_free_[d], st);
    }
    if (pf_on_ && tl >= 0 && (size_t) tl + 1 < pf_base_.size() && pf_base_[(size_t) tl + 1] > pf_base_[(size_t) tl]) {
        if (!record_pf_copy(pf_base_[(size_t) tl + 1], err)) return false;
        release_done(false);
    }

    // Phase 3: pipelined multi-peer return via double-buffered stq_out_chunk_[0..1] + add_inplace/scatter_weighted_add.
    if (!launched.empty()) {
        cudaEventRecord(out_chunk_free_[0], st);
        uint64_t ret_seq = 0;
        for (size_t p : launched) {
            StqPeerPrefill* sp = stq_peers_[active_cards[p]].get();
            if (!sp->wait_queued(err)) return false;
            const bool reduced = sp->last_reduced();
            const int64_t total_ret = reduced ? (int64_t) T : sp->last_rows();
            cudaStreamWaitEvent(copy_, (cudaEvent_t) sp->layer_done_event(), 0);
            for (int64_t r0 = 0; r0 < total_ret; r0 += kStqChunkRows) {
                const int64_t nc = std::min<int64_t>(kStqChunkRows, total_ret - r0);
                const int s = (int) (ret_seq++ & 1);
                cudaStreamWaitEvent(copy_, out_chunk_free_[s], 0);
                const size_t bytes = (size_t) nc * (size_t) n * sizeof(float);
                if (!sp->can_p2p()) {
                    cudaMemcpyAsync(stq_out_chunk_[s], sp->host_ret_ptr() + (size_t) r0 * (size_t) n, bytes,
                                    cudaMemcpyHostToDevice, copy_);
                } else {
                    const cudaError_t pe = cudaMemcpyPeerAsync(stq_out_chunk_[s], device_,
                                                               sp->dev_acc_ptr() + (size_t) r0 * (size_t) n,
                                                               sp->peer_device(), bytes, copy_);
                    if (pe != cudaSuccess) {
                        err = std::string("deepseek41: peer reduced acc copy failed: ") + cudaGetErrorString(pe);
                        return false;
                    }
                }
                cudaEventRecord(out_chunk_ready_[s], copy_);
                if (r0 + nc >= total_ret) {
                    if (!sp->can_p2p() && sp->ret_free_event())
                        cudaEventRecord((cudaEvent_t) sp->ret_free_event(), copy_);
                    else if (sp->can_p2p() && sp->acc_free_event())
                        cudaEventRecord((cudaEvent_t) sp->acc_free_event(), copy_);
                }
                cudaStreamWaitEvent(st, out_chunk_ready_[s], 0);
                if (reduced) {
                    add_inplace(out + (size_t) r0 * (size_t) n, stq_out_chunk_[s], nc * (int64_t) n, st);
                } else {
                    scatter_weighted_add(stq_out_chunk_[s], tok_all_ + peer_pos[p] + r0, w_exp_ + peer_pos[p] + r0,
                                         nc, n, out, st);
                }
                cudaEventRecord(out_chunk_free_[s], st);
            }
        }
        pj.disarm();
    }

    cudaEventRecord(h_done_[buf], st);
    if (il == tier_lo_ + run_layers_ - 1) {
        if (m_.cards() > 1) {
            stop_prefetch();
            cudaStreamSynchronize(copy_);
            cudaStreamSynchronize(dq_st_);
        } else {
            stop_prefetch();
        }
    }
    return true;
}

}  // namespace basalt::models::deepseek41
