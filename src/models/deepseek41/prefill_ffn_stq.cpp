// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, multi-peer STQ/EXL3 routed path with
// host-staged activation broadcast, peer-side FP32 reduction, and deterministic in-place accumulation into out[T][n].
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"

namespace basalt::models::deepseek41 {

void PrefillFfnImpl::prefetch_stq_layer(int next_tl) {
    stq_pre_layer_ = -1;
    if (!all_stq_ || !tier_ || next_tl < 0 || next_tl >= run_layers_) return;
    if ((size_t) next_tl >= layer_tokens_.size() || layer_tokens_[(size_t) next_tl] < 1024) return;
    const int NE = g_.n_expert;
    const int il = tier_lo_ + next_tl;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    stq_pre_owner_.assign((size_t) NE, -2);
    stq_pre_slot_.assign((size_t) NE, -1);

    std::vector<int> ram_ids;
    ram_ids.reserve((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        const core::ExpertTier::Source src = tier_->locate(next_tl, e);
        if (!src.dev && !src.peer && src.pinned) ram_ids.push_back(e);
    }
    if (ram_ids.empty()) return;

    size_t lo = 0, hi = ram_ids.size();
    // High-ID RAM experts -> GPU 0 pre-stage slots (matches main card's high-ID preference).
    for (size_t k = 0; k < stq_pre_blobs_.size() && hi > lo; ++k) {
        const int e = ram_ids[--hi];
        const uint64_t ebytes = el.blob_size(e);
        if (ebytes > slot_) continue;
        const core::ExpertTier::Source src = tier_->locate(next_tl, e);
        if (cudaStreamWaitEvent(copy_, stq_pre_free_[k], 0) != cudaSuccess ||
            cudaMemcpyAsync(stq_pre_blobs_[k], src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess ||
            cudaEventRecord(stq_pre_ready_[k], copy_) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        stq_pre_owner_[(size_t) e] = -1;
        stq_pre_slot_[(size_t) e] = (int) k;
    }

    // Low-ID RAM experts -> disjointly partitioned across open peer GPUs with pre-stage slots.
    for (size_t c = 0; c < stq_peers_.size() && lo < hi; ++c) {
        StqPeerPrefill* sp = stq_peers_[c].get();
        if (!sp || !sp->is_open() || sp->pre_slots() <= 0) continue;
        if (sp->can_p2p() && !sp->can_reduce()) continue;
        std::vector<StqPeerPrefill::PrefetchItem> items;
        const int cap = sp->pre_slots();
        items.reserve((size_t) cap);
        for (int k = 0; k < cap && lo < hi; ++k) {
            const int e = ram_ids[lo++];
            const core::ExpertTier::Source src = tier_->locate(next_tl, e);
            items.push_back({src.pinned, el.blob_size(e), k});
        }
        std::string ignored;
        if (!items.empty() && sp->prefetch(items, ignored)) {
            for (size_t k = 0; k < items.size(); ++k) {
                // Reconstruct expert id from the slice we just consumed.
                const int e = ram_ids[lo - items.size() + k];
                stq_pre_owner_[(size_t) e] = (int) c;
                stq_pre_slot_[(size_t) e] = items[k].slot;
            }
        }
    }
    stq_pre_layer_ = next_tl;
}

bool PrefillFfnImpl::acquire_bank(size_t bank, std::string& err) {
    auto& fence = file_free_[bank];
    const auto rc = fence ? cudaEventSynchronize(fence) : cudaEventCreateWithFlags(&fence, cudaEventDisableTiming);
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: STQ prompt staging: ") + cudaGetErrorString(rc);
    return false;
}

const uint8_t* PrefillFfnImpl::file_request(int il, int expert, size_t index, std::vector<core::FileReads::Blob>& reads) {
    const auto& range = m_.pack().experts_range;
    const auto& el = m_.pack().experts[(size_t) il];
    const auto span = prefillp::file_span(range.offset, range.bytes, range.offset + el.blob_offset(expert),
                                        el.blob_size(expert), platform::DirectFile::alignment());
    auto* dst = m_.prompt_host().ring + index * file_stride_;
    reads.push_back({span.offset, span.bytes, dst});
    return dst + span.skip;
}

bool PrefillFfnImpl::prime_files(int il, int rows, std::string& err) {
    if (!file_stride_ || rows < prefillp::kShortPrompt) return true;
    constexpr size_t batch = prefillp::kFileBatch;
    const int tl = il - tier_lo_;
    std::vector<core::FileReads::Blob> reads;
    primed_.assign(g_.n_expert, nullptr);
    for (int r = 0; r < g_.n_expert && reads.size() < batch * (prefillp::kFileBanks - 2); ++r) {
        const int e = tier_->ranked(tl, r);
        const auto src = tier_->locate(tl, e);
        if (src.dev || src.pinned || src.peer) continue;
        if (reads.size() % batch == 0 && !acquire_bank(reads.size() / batch, err)) return false;
        primed_[e] = file_request(il, e, reads.size(), reads);
    }
    if (reads.empty()) return true;
    if (!stq_reads_.is_open() && !stq_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
    stq_reads_.start(reads);
    return true;
}

// STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
// ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                               cudaStream_t st, std::string& err) {
    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    struct DrainReads {
        core::FileReads& io;
        ~DrainReads() { if (io.busy()) { std::string ignored; io.wait(ignored); } }
    } drain{stq_reads_};
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;
    const bool x_pre_staged = (x_staged_layer_ == il && x_staged_tokens_ == T);
    const bool x_f32_pre_staged = x_pre_staged && !x_staged_is_f16_;
    const bool x_f16_pre_staged = x_pre_staged && x_staged_is_f16_;
    x_staged_layer_ = -1;
    x_staged_tokens_ = 0;
    x_staged_is_f16_ = false;
    const bool split_mode =
        (split_stq_ != nullptr && split_stq_->is_open() && T >= 64 && T <= split_stq_->max_tokens() &&
         (!split_stq_->can_p2p() || split_stq_->can_reduce()));

    // Gather all open peer GPUs for chunks >= 64 tokens (below that, x-copy and return latency outweigh parallelism).
    std::vector<size_t> active_cards;
    int owner_idx = -1;
    const bool split_peers = tier_ && tier_->peer_split().on();
    if (!split_mode && T >= 64 && tier_ && !stq_peers_.empty()) {
        const int tier_owner = split_peers ? -1 : tier_->peer_card_index(tl);
        for (size_t c = 0; c < stq_peers_.size(); ++c) {
            StqPeerPrefill* p = stq_peers_[c].get();
            if (!p || !p->is_open()) continue;
            // Without rows_, P2P peers need peer-side reduction (d_acc_) to return outputs cleanly.
            if (p->can_p2p() && !p->can_reduce()) continue;
            if ((int) c == tier_owner) owner_idx = (int) active_cards.size();
            active_cards.push_back(c);
        }
    }
    const bool use_peers = split_mode || !active_cards.empty();
    auto peer_of = [&](size_t p) -> StqPeerPrefill* {
        return split_mode ? split_stq_ : stq_peers_[active_cards[p]].get();
    };
    auto peer_rates = [&](size_t p) -> const prefill::ShareRates* {
        return split_mode ? &split_stq_rates_ : tier_->share_rates_for_card(active_cards[p]);
    };
    bool ids_x_f16_pre = false;

    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        ids_x_f16_pre = ids_x_f16_ready_;
        ids_x_f16_ready_ = false;
        ids_staged_layer_ = -1;
        if (w_staged_layer_ != il) {
            basalt::core::device_copy(h_w_ids_, w, (size_t) T * (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
        }
        w_staged_layer_ = -1;
    } else {
        if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
        ids_x_f16_ready_ = false;
        w_staged_layer_ = -1;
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
        int pre_slot = -1;
        const uint8_t* peer_blob = nullptr;
        const uint8_t* file_blob = nullptr;
        bool early = false;
        bool peer_on_main = false;
        bool from_ram = true;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
    };
    const bool have_pre = (stq_pre_layer_ == tl && stq_pre_owner_.size() == (size_t) NE);
    const int64_t v8_cap = std::min<int64_t>(stq_v8_max_rows_, kStqChunkRows);
    const size_t np = split_mode ? 1 : active_cards.size();
    std::vector<std::vector<ActiveExp>> peer_pre_homes(np);
    std::vector<ActiveExp> res_small, other, file_list, owner_homes, ram_list, cpu_list;
    double main_bytes = 0.0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        const int gt_e = el.gu_type_of(e), dt_e = el.d_type_of(e);
        ae.L = kernels::cpu::fitq_supported(gt_e) ? kernels::fitq_expert_layout(gt_e, dt_e, n, ff)
                                                  : kernels::exl3_expert_layout(gt_e, dt_e, n, ff);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) ae.src = tier_->locate(tl, e);
        const bool is_file = !ae.src.dev && !ae.src.pinned && !ae.src.peer;
        if (have_pre && stq_pre_owner_[(size_t) e] == -1 && stq_pre_slot_[(size_t) e] >= 0) {
            ae.pre_slot = stq_pre_slot_[(size_t) e];
            other.push_back(ae);   // pre-staged on GPU 0: 0 H2D bytes
            continue;
        }
        if (!split_mode && use_peers && have_pre && stq_pre_owner_[(size_t) e] >= 0 && stq_pre_slot_[(size_t) e] >= 0) {
            const size_t target_card = (size_t) stq_pre_owner_[(size_t) e];
            int p_match = -1;
            for (size_t p = 0; p < np; ++p)
                if (active_cards[p] == target_card) { p_match = (int) p; break; }
            if (p_match >= 0) {
                ae.pre_slot = stq_pre_slot_[(size_t) e];
                peer_pre_homes[(size_t) p_match].push_back(ae);
                continue;
            }
        }
        if (use_peers) {
            if (split_mode) {
                if (ae.src.dev && ae.ne > kStqFusedRows) {
                    // Split mode: main VRAM experts can be offloaded to the idle partner GPU; prefer the pinned RAM
                    // copy (uses the partner's own PCIe RX without contending with main), else P2P from main VRAM.
                    const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                    ae.peer_blob = pb ? pb : ae.src.dev;
                    ae.peer_on_main = (pb == nullptr);
                    ae.from_ram = false;
                    ram_list.push_back(ae);
                    continue;
                }
            } else if (split_peers && ae.src.peer && ae.src.peer_card >= 0) {
                int p_match = -1;
                for (size_t p = 0; p < np; ++p)
                    if (active_cards[p] == (size_t) ae.src.peer_card) { p_match = (int) p; break; }
                if (p_match >= 0) {
                    peer_pre_homes[(size_t) p_match].push_back(ae);
                    continue;
                }
            } else {
                if (ae.src.peer && owner_idx >= 0) {
                    owner_homes.push_back(ae);
                    continue;
                }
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
    stq_pre_layer_ = -1;

    // Short/medium chunks (T = 64..512): offload a share of low-row (<= kCpuRows) RAM-only experts to the AVX2
    // CPU ExpertPool in parallel with GPU 0 and all active peers.
    const bool try_cpu = (T >= 64 && T <= 512 && tier_ && tier_->pool() && m_.prompt_host().hrows != nullptr &&
                          m_.prompt_host().share_rows > 0);
    if (try_cpu && !ram_list.empty()) {
        std::vector<size_t> small_idx;
        for (size_t i = 0; i < ram_list.size(); ++i)
            if (ram_list[i].ne >= 1 && ram_list[i].ne <= kCpuRows) small_idx.push_back(i);
        std::sort(small_idx.begin(), small_idx.end(),
                  [&](size_t a, size_t b) { return ram_list[a].ne < ram_list[b].ne; });
        const size_t cpu_max_exp = std::min<size_t>(small_idx.size() / 3, 40);
        int64_t cpu_rows_tot = 0;
        std::vector<uint8_t> took(ram_list.size(), 0);
        for (size_t k = 0; k < cpu_max_exp; ++k) {
            const ActiveExp& ae = ram_list[small_idx[k]];
            if (cpu_rows_tot + ae.ne > m_.prompt_host().share_rows || cpu_rows_tot + ae.ne > kStqChunkRows) break;
            cpu_list.push_back(ae);
            cpu_rows_tot += ae.ne;
            took[small_idx[k]] = 1;
        }
        if (!cpu_list.empty()) {
            size_t wr = 0;
            for (size_t i = 0; i < ram_list.size(); ++i)
                if (!took[i]) ram_list[wr++] = ram_list[i];
            ram_list.resize(wr);
        }
    }

    std::vector<std::vector<ActiveExp>> peer_lists(np);
    std::vector<uint8_t> peer_f16_ok(np, 0);
    if (use_peers && (!ram_list.empty() || !owner_homes.empty() ||
                      std::any_of(peer_pre_homes.begin(), peer_pre_homes.end(),
                                  [](const auto& v) { return !v.empty(); }))) {
        uint64_t fused_ram_bytes = 0, fused_owner_bytes = 0;
        for (const ActiveExp& ae : ram_list)
            if (ae.ne <= kStqFusedRows) fused_ram_bytes += ae.ebytes;
        for (const ActiveExp& ae : owner_homes)
            if (ae.ne <= kStqFusedRows) fused_owner_bytes += ae.ebytes;
        for (const auto& pv : peer_pre_homes)
            for (const ActiveExp& ae : pv)
                if (ae.ne <= kStqFusedRows) fused_owner_bytes += ae.ebytes;
        const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
        bool any_f16_only = false;
        for (size_t p = 0; p < np; ++p)
            if (peer_of(p)->fp16_x_only()) any_f16_only = true;
        const bool ram_f16_ok = (x_f16_ != nullptr && (any_f16_only || fused_ram_bytes * 2 < x_f16_bytes));

        bool all_f16 = ram_f16_ok;
        if (owner_idx >= 0 || fused_owner_bytes > 0) {
            if (ram_f16_ok && fused_owner_bytes == 0) {
                all_f16 = true;
            } else if (ram_f16_ok && (any_f16_only || (fused_owner_bytes + fused_ram_bytes) * 2 < x_f16_bytes)) {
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
                for (auto& pv : peer_pre_homes) {
                    size_t pw = 0;
                    for (size_t i = 0; i < pv.size(); ++i) {
                        if (pv[i].ne <= kStqFusedRows) {
                            pv[i].pre_slot = -1;
                            main_bytes += (double) pv[i].ebytes;
                            other.push_back(pv[i]);
                        } else {
                            pv[pw++] = pv[i];
                        }
                    }
                    pv.resize(pw);
                }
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
        std::sort(ram_elig.begin(), ram_elig.end(), [](const ActiveExp& a, const ActiveExp& b) {
            if (a.from_ram != b.from_ram) return a.from_ram;
            return a.from_ram ? (a.ne < b.ne) : (a.ne > b.ne);
        });

        auto exp_work = [](int64_t ne) -> double {
            return ne > kStqFusedRows ? (220.0 + 0.50 * (double) ne) : (35.0 + (double) ne);
        };
        double main_work = 0.0;
        for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
        for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);
        for (const ActiveExp& ae : file_list) main_work += exp_work(ae.ne);

        std::vector<prefillp::StqPeerCard> cards(np);
        std::vector<double> p_init_work(np, 0.0);
        std::vector<int64_t> p_init_rows(np, 0);
        std::vector<size_t> p_init_cnt(np, 0);
        double link0 = 0.0, rows0 = 0.0;
        for (size_t p = 0; p < np; ++p) {
            StqPeerPrefill* sp = peer_of(p);
            const prefill::ShareRates* r = peer_rates(p);
            if (r) {
                link0 = r->link0;
                rows0 = r->rows0;
                cards[p].link = r->link1;
                cards[p].rows_rate = r->rows1;
            }
            cards[p].can_p2p = sp->can_p2p();
            cards[p].f16_ok = (peer_f16_ok[p] != 0);
            cards[p].can_reduce = sp->can_reduce();
            for (const ActiveExp& ae : peer_pre_homes[p]) {
                p_init_cnt[p] += 1;
                p_init_work[p] += exp_work(ae.ne);
                p_init_rows[p] += ae.ne;
            }
        }
        std::vector<prefillp::StqPeerItem> o_items, r_items;
        o_items.reserve(owner_homes.size());
        r_items.reserve(ram_elig.size());
        for (const ActiveExp& ae : owner_homes) o_items.push_back({ae.ne, ae.ebytes});
        for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

        const prefillp::StqMultiPeerSplit split = prefillp::plan_stq_multi_peer_split(
            link0, rows0, T, n, kStqFusedRows, main_work, main_bytes, cards, owner_idx, o_items, r_items,
            p_init_work, p_init_rows, p_init_cnt);
        for (size_t p = 0; p < np; ++p) peer_lists[p] = std::move(peer_pre_homes[p]);
        if (owner_idx >= 0) {
            const size_t pull = split.pull_from_owner;
            if (pull > 0) {
                other.insert(other.end(), owner_homes.begin(), owner_homes.begin() + (ptrdiff_t) pull);
                owner_homes.erase(owner_homes.begin(), owner_homes.begin() + (ptrdiff_t) pull);
            }
            peer_lists[(size_t) owner_idx].insert(peer_lists[(size_t) owner_idx].end(), owner_homes.begin(),
                                                   owner_homes.end());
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
    const int64_t cpu_pos = tok_n;
    assign_rows(cpu_list);
    const int64_t cpu_rows = tok_n - cpu_pos;
    if (tok_n > 0) {
        cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(w_exp_, w_h, (size_t) tok_n * sizeof(float), cudaMemcpyHostToDevice, st);
    }


    // Row positions were assigned above. Interleave resident products with file reads
    // without changing the map or the reduction order. Only routed experts are used.
    constexpr size_t batch = prefillp::kFileBatch, banks = prefillp::kFileBanks;
    std::vector<ActiveExp*> disk;
    size_t early = 0, reserved = 0;
    if (file_stride_) {
        auto split = std::stable_partition(other.begin(), other.end(), [](const ActiveExp& a) { return a.src.dev || a.src.pinned; });
        if (stq_reads_.busy()) {
            // Retry on demand if a speculative read failed: it may not be needed.
            std::string ignored;
            if (stq_reads_.wait(ignored)) {
                for (auto it = split; it != other.end(); ++it) {
                    it->file_blob = primed_[it->e];
                    it->early = it->file_blob != nullptr;
                    early += it->early;
                }
                if (early) {
                    reserved = banks - 2;
                    std::stable_partition(split, other.end(), [](const ActiveExp& a) { return a.early; });
                }
            }
        }
        const size_t local = split - other.begin(), files = other.size() - local;
        if (local && files > batch) {
            std::vector<ActiveExp> ordered;
            ordered.reserve(other.size());
            size_t r = 0;
            for (size_t f = 0; f < files; ++f) {
                const size_t to = local * std::min(f + batch, files) / files;
                while (r < to) ordered.push_back(other[r++]);
                ordered.push_back(other[local + f]);
            }
            other.swap(ordered);
        }
        for (auto& a : other) if (!a.src.dev && !a.src.pinned && !a.early) disk.push_back(&a);
        if (!disk.empty() && !stq_reads_.is_open() && !stq_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err))
            return false;
    }
    struct PromptFill {
        core::ExpertTier* tier;
        cudaStream_t stream;
        ~PromptFill() { if (tier) tier->finish_retained(stream, false); }
    } fill{nullptr, copy_};
    std::vector<uint8_t*> retained;
    if (file_stride_ && tier_ && m_.cards() == 1 && m_.sessions() == 1) {
        std::vector<int> counts(NE);
        for (int e = 0; e < NE; ++e) counts[e] = (int) by[e].size();
        fill.tier = tier_;
        const auto& host = m_.prompt_host();
        retained = tier_->retain_prompt(tl, counts, host.ring, host.slot * (size_t) host.ring_pieces, m_.batch_rows() * K);
    }
    size_t issued = 0, ready = 0, consumed = 0;
    std::vector<core::FileReads::Blob> reads;
    auto issue = [&]() {
        const size_t count = std::min(batch, disk.size() - issued);
        if (!count) return true;
        const size_t bank = (reserved + issued / batch) % banks;
        if (!acquire_bank(bank, err)) return false;
        reads.clear();
        for (size_t j = 0; j < count; ++j) {
            auto& a = *disk[issued++];
            a.file_blob = file_request(il, a.e, bank * batch + j, reads);
        }
        stq_reads_.start(reads);
        return true;
    };
    if (!issue()) return false;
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
    bool any_non_p2p_f16_only_active = false;
    for (size_t p = 0; p < np; ++p) {
        if (peer_lists[p].empty()) continue;
        StqPeerPrefill* sp = peer_of(p);
        bool any_fused = false;
        for (const ActiveExp& ae : peer_lists[p])
            if (ae.ne <= kStqFusedRows) any_fused = true;
        const bool use_f16 = (x_f16_ != nullptr && (sp->fp16_x_only() || !any_fused));
        peer_f16_ok[p] = use_f16 ? 1 : 0;
        if (!sp->can_p2p()) {
            if (sp->fp16_x_only()) any_non_p2p_f16_only_active = true;
            if (use_f16 && stq_h_x_f16_ != nullptr) need_h_f16 = true;
            else if (!use_f16 && stq_h_x_ != nullptr) need_h_f32 = true;
        }
    }
    // Keep non-P2P peers on a single FP32 broadcast when any of them needs FP32, avoiding a dual F16+F32 D2H.
    if (need_h_f32 && need_h_f16 && !any_non_p2p_f16_only_active && stq_h_x_ != nullptr) {
        for (size_t p = 0; p < np; ++p) {
            if (!peer_lists[p].empty() && !peer_of(p)->can_p2p()) peer_f16_ok[p] = 0;
        }
        need_h_f16 = false;
    }
    for (size_t p = 0; p < np; ++p) {
        if (!peer_lists[p].empty() && peer_f16_ok[p] != 0) any_peer_f16 = true;
    }
    if (!split_mode) {
        if (need_h_f32) stq_pre_x_mode_ = StqPreXMode::F32;
        else if (need_h_f16) stq_pre_x_mode_ = StqPreXMode::F16;
        else stq_pre_x_mode_ = StqPreXMode::None;
    }
    if (x_f16_ && !ids_x_f16_pre && (!other.empty() || any_peer_f16))
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

    // Host-staged activation broadcast for non-P2P peers: copy x_f16 / x ONCE D2H on d2h_st_ so all non-P2P peers
    // read concurrently from portable pinned RAM instead of serializing through CUDA's blocking bounce path.
    const bool do_h_f16 = need_h_f16 && !x_f16_pre_staged;
    const bool do_h_f32 = need_h_f32 && !x_f32_pre_staged;
    if ((do_h_f16 || do_h_f32) && d2h_st_ != nullptr) {
        cudaEventRecord(x_cast_ev_, st);
        cudaStreamWaitEvent(d2h_st_, x_cast_ev_, 0);
        if (do_h_f16) {
            for (StqPeerPrefill* prev : prev_h_f16_peers_) {
                if (void* ev = prev->x_done_event()) cudaStreamWaitEvent(d2h_st_, (cudaEvent_t) ev, 0);
            }
            cudaMemcpyAsync(stq_h_x_f16_, x_f16_, (size_t) T * (size_t) n * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                            d2h_st_);
            cudaEventRecord(x_h_f16_ready_ev_, d2h_st_);
            prev_h_f16_peers_.clear();
        }
        if (do_h_f32) {
            for (StqPeerPrefill* prev : prev_h_f32_peers_) {
                if (void* ev = prev->x_done_event()) cudaStreamWaitEvent(d2h_st_, (cudaEvent_t) ev, 0);
            }
            cudaMemcpyAsync(stq_h_x_, x, (size_t) T * (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, d2h_st_);
            cudaEventRecord(x_h_f32_ready_ev_, d2h_st_);
            prev_h_f32_peers_.clear();
        }
    }

    // Precompute non-P2P return slices and promote peers to peer-side reduction if raw rows would exceed stq_ret_rows.
    std::vector<int64_t> p_rows_all(np, 0), p_reduce_min(np, (int64_t) T);
    std::vector<uint8_t> p_force_red(np, 0), p_will_red(np, 0);
    int64_t non_p2p_ret_sum = 0;
    for (size_t p = 0; p < np; ++p) {
        if (peer_lists[p].empty()) continue;
        StqPeerPrefill* sp = peer_of(p);
        int64_t p_rows = 0;
        for (const ActiveExp& ae : peer_lists[p]) p_rows += ae.ne;
        p_rows_all[p] = p_rows;
        p_force_red[p] = sp->can_p2p() ? 1 : 0;
        const prefill::ShareRates* sr = peer_rates(p);
        int64_t reduce_min = (int64_t) T;
        if (!sp->can_p2p() && sr && sr->link0 > 0.0 && sr->link1 > 0.0) {
            reduce_min = (int64_t) std::ceil((double) T * (1.0 + sr->link0 / sr->link1));
        }
        p_reduce_min[p] = reduce_min;
        const bool will_reduce = sp->can_reduce() && (p_rows > reduce_min || p_force_red[p] != 0);
        p_will_red[p] = will_reduce ? 1 : 0;
        if (!sp->can_p2p()) non_p2p_ret_sum += will_reduce ? (int64_t) T : p_rows;
    }
    const int64_t ret_cap = m_.prompt_host().stq_ret_rows;
    if (ret_cap >= (int64_t) T && non_p2p_ret_sum > ret_cap) {
        std::vector<size_t> cand;
        for (size_t p = 0; p < np; ++p) {
            StqPeerPrefill* sp = peer_of(p);
            if (!peer_lists[p].empty() && !sp->can_p2p() && sp->can_reduce() && !p_will_red[p] &&
                p_rows_all[p] > (int64_t) T) {
                cand.push_back(p);
            }
        }
        std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) { return p_rows_all[a] > p_rows_all[b]; });
        for (size_t p : cand) {
            if (non_p2p_ret_sum <= ret_cap) break;
            p_force_red[p] = 1;
            p_will_red[p] = 1;
            non_p2p_ret_sum -= (p_rows_all[p] - (int64_t) T);
        }
    }

    // Launch all active peers asynchronously before main GPU 0 starts its own phases.
    MultiPeerGuard pj;
    pj.stream = st;
    std::vector<size_t> launched;
    int64_t host_ret_cursor = 0;
    for (size_t p = 0; p < np; ++p) {
        if (peer_lists[p].empty()) continue;
        StqPeerPrefill* sp = peer_of(p);
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_lists[p].size());
        for (const ActiveExp& ae : peer_lists[p]) {
            StqPeerPrefill::Expert pe;
            if (ae.pre_slot >= 0) {
                pe.blob = sp->pre_blob_ptr(ae.pre_slot);
                pe.on_peer = true;
                pe.pre_slot = ae.pre_slot;
            } else if (split_mode && ae.peer_blob != nullptr) {
                pe.blob = ae.peer_blob;
                pe.on_peer = false;
                pe.on_main = ae.peer_on_main;
            } else {
                pe.blob = ae.src.peer ? ae.src.peer : ae.src.pinned;
                pe.on_peer = ae.src.peer != nullptr;
            }
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = tok_h + ae.pos;
            pe.n = (int) ae.ne;
            pe.out_off = ae.pos - peer_pos[p];
            peer_ex.push_back(pe);
        }
        StqPeerPrefill::RunOptions opts;
        opts.w_rows = w_h + peer_pos[p];
        opts.force_reduce = (p_force_red[p] != 0);
        opts.reduce_min_rows = p_reduce_min[p];
        if (!sp->can_p2p() && stq_ret_free_ev_ != nullptr &&
            m_.prompt_host().stq_peer_ret != nullptr &&
            ret_cap >= (int64_t) T) {
            opts.host_ret_off = host_ret_cursor;
            host_ret_cursor += p_will_red[p] ? (int64_t) T : p_rows_all[p];
        }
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

    // Launch CPU ExpertPool thread in parallel with GPU 0 and all peers when cpu_list is non-empty.
    std::thread cpu_th;
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    std::vector<int32_t> cpu_act_tokens;
    auto join_cpu = [&] {
        if (cpu_th.joinable()) cpu_th.join();
    };
    struct CpuJoinGuard {
        std::thread& th;
        ~CpuJoinGuard() {
            if (th.joinable()) th.join();
        }
    } cpu_guard{cpu_th};
    if (!cpu_list.empty() && cpu_rows > 0) {
        const size_t act_stride = tier_->act_stride();
        const size_t need_act = (size_t) T * act_stride;
        if (need_act > stq_cpu_act_bytes_) {
            if (stq_cpu_act_) platform::free_aligned(stq_cpu_act_);
            stq_cpu_act_ = (uint8_t*) platform::alloc_aligned(need_act, 64);
            if (!stq_cpu_act_) {
                err = "deepseek41: out of host memory for STQ CPU activation staging";
                return false;
            }
            stq_cpu_act_bytes_ = need_act;
        }
        const PromptHost& host = m_.prompt_host();
        float* const cpu_out = host.hrows;
        std::vector<int32_t> tok_map((size_t) T, -1);
        cpu_jobs.reserve(cpu_list.size());
        int64_t r_cur = 0;
        for (const ActiveExp& ae : cpu_list) {
            kernels::cpu::ExpertJobMulti j{};
            j.blob = ae.src.pinned;
            j.fmt = &tier_->fmt(tl, ae.e);
            j.nt = (int) ae.ne;
            for (int i = 0; i < j.nt; ++i) {
                const int32_t t = tok_h[ae.pos + i];
                if (tok_map[(size_t) t] < 0) {
                    tok_map[(size_t) t] = (int32_t) cpu_act_tokens.size();
                    cpu_act_tokens.push_back(t);
                }
                j.nact[i] = stq_cpu_act_ + (size_t) tok_map[(size_t) t] * act_stride;
                j.out[i] = cpu_out + (size_t) (r_cur + i) * (size_t) n;
            }
            cpu_jobs.push_back(j);
            r_cur += ae.ne;
        }
        const float* cpu_hx = nullptr;
        cudaEvent_t wait_ev = nullptr;
        bool compact_inputs = false;
        if ((need_h_f32 || x_f32_pre_staged) && d2h_st_ != nullptr && stq_h_x_ != nullptr) {
            cpu_hx = stq_h_x_;
            wait_ev = x_h_f32_ready_ev_;
        } else {
            if (!host.read_cpu_inputs(x, (size_t) n, cpu_act_tokens, ids_st_)) {
                err = "deepseek41: reading the CPU experts' prompt rows failed";
                return false;
            }
            cpu_hx = cpu_out;
            compact_inputs = true;
        }
        cpu_th = std::thread([this, tl, cpu_hx, wait_ev, act_stride, compact_inputs, &cpu_act_tokens, &cpu_jobs] {
            if (wait_ev) cudaEventSynchronize(wait_ev);
            for (size_t i = 0; i < cpu_act_tokens.size(); ++i) {
                const size_t row = compact_inputs ? i : (size_t) cpu_act_tokens[i];
                kernels::cpu::native_quant_act(*cpu_jobs[0].fmt, cpu_hx + row * (size_t) g_.n_embd,
                                               stq_cpu_act_ + i * act_stride);
            }
            tier_->pool()->run_split_multi_native(*cpu_jobs[0].fmt, cpu_jobs.data(), (int) cpu_jobs.size());
        });
    }

    // Zero out[T][n] once on main stream for deterministic in-place weighted accumulation across all phases.
    cudaMemsetAsync(out, 0, (size_t) T * (size_t) n * sizeof(float), st);

    // Phase 1: batch VRAM-resident small experts (ne <= kStqFusedRows) via exl3/fitq_expert_grouped_v8 -> stq_out_chunk_[0]
    // followed by race-free gather_weighted_add_grouped into out.
    size_t u_tok_off = 0, u_start_off = 0, u_row_off = 0;
    if (!res_small.empty()) {
        const bool is_fitq = kernels::cpu::fitq_supported(res_small[0].L.gu_type);
        const size_t vec_bytes = is_fitq ? kernels::cpu::fitq_expert_tail_bytes(n, ff)
                                         : kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0;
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
            constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
            kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
            kernels::FitqRateBucket fgu_b[kMaxRateBuckets], fd_b[kMaxRateBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= kMaxRateBuckets) {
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
                    if (is_fitq) fgu_b[n_gu] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                    else gu_b[n_gu] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                    ++n_gu;
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= kMaxRateBuckets) {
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
                    if (is_fitq) fd_b[n_d] = {t, off, dpos - off, 0};
                    else d_b[n_d] = {t, off, dpos - off, 0};
                    ++n_d;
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

            if (is_fitq) {
                kernels::fitq_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                ident_, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                                (const int32_t*) (dp + off_gui), fgu_b, n_gu,
                                                (const int32_t*) (dp + off_di), fd_b, n_d, batch_rows, x, gu_,
                                                stq_out_chunk_[0], st, limit);
            } else {
                kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                ident_, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                                (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                                (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_,
                                                stq_out_chunk_[0], st, limit);
            }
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
    int64_t pf_recorded = (pf_on_ && tl >= 0 && (size_t) tl < pf_base_.size()) ? pf_base_[(size_t) tl] : 0;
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
        } else if (ae.pre_slot >= 0 && (size_t) ae.pre_slot < stq_pre_blobs_.size()) {
            blob_dev = stq_pre_blobs_[(size_t) ae.pre_slot];
        } else {
            if (!retained.empty() && retained[e] && !ae.file_blob) {
                err = "deepseek41: retained expert has no file input";
                return false;
            }
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_) {
                core::PeerExperts* owner_p =
                    (src.peer_card >= 0 && (size_t) src.peer_card < tier_->peers().size())
                        ? tier_->peers()[(size_t) src.peer_card].get()
                        : tier_->peer_for(tl);
                if (owner_p) {
                    int main_dev = 0;
                    cudaGetDevice(&main_dev);
                    const cudaError_t pe =
                        cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, owner_p->device(), (size_t) ebytes, copy_);
                    if (pe != cudaSuccess) {
                        err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                        return false;
                    }
                }
            } else if (ae.file_blob) {
                if (!ae.early && consumed == ready) {
                    if (!stq_reads_.wait(err)) return false;
                    ready = issued;
                    if (!issue()) return false;
                }
                auto* destination = !retained.empty() && retained[e] ? retained[e] : B.blobs;
                cudaError_t rc = cudaMemcpyAsync(destination, ae.file_blob, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                blob_dev = destination;
                if (ae.early) {
                    if (--early == 0) for (size_t b = 0; b < reserved && rc == cudaSuccess; ++b)
                        if (file_free_[b]) rc = cudaEventRecord(file_free_[b], copy_);
                } else if (++consumed == ready && rc == cudaSuccess) {
                    rc = cudaEventRecord(file_free_[(reserved + (consumed - 1) / batch) % banks], copy_);
                }
                if (rc != cudaSuccess) {
                    err = std::string("deepseek41: STQ prompt copy: ") + cudaGetErrorString(rc);
                    return false;
                }
            } else if (pf_on_ && tl >= 0 && (size_t) tl < pf_idx_.size() && pf_idx_[(size_t) tl][(size_t) e] >= 0) {
                const int64_t seq = pf_base_[(size_t) tl] + pf_idx_[(size_t) tl][(size_t) e];
                if (seq > pf_recorded && seq - pf_recorded >= std::max<int64_t>(1, ring_pieces_ / 2)) {
                    if (!record_pf_copy(seq, err)) return false;
                    release_done(false);
                    pf_recorded = seq;
                    file_since_ev = 0;
                }
                if (!wait_ready(seq, err)) return false;
                const uint8_t* rptr = ring_ + (size_t) (seq % ring_pieces_) * slot_;
                const cudaError_t rc = cudaMemcpyAsync(B.blobs, rptr, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                if (rc != cudaSuccess) {
                    err = std::string("deepseek41: STQ ring copy: ") + cudaGetErrorString(rc);
                    return false;
                }
                if (++file_since_ev >= 8) {
                    if (!record_pf_copy(seq + 1, err)) return false;
                    release_done(false);
                    pf_recorded = seq + 1;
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
            if (!blob_dev) blob_dev = B.blobs;
        }
        if (ne <= kStqFusedRows) {
            if (ae.pre_slot >= 0 && (size_t) ae.pre_slot < stq_pre_ready_.size())
                cudaStreamWaitEvent(st, stq_pre_ready_[(size_t) ae.pre_slot], 0);
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const size_t pslot = (size_t) buf * (size_t) NE + i;
            StqFusedPlan& hp = h_fused_plan_[pslot];
            hp.ptr = (unsigned long long) blob_dev;
            hp.start[0] = 0;
            hp.start[1] = (int32_t) ne;
            hp.ng = 1;
            StqFusedPlan* dp = stq_fused_plan_ + pslot;
            cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
            if (kernels::cpu::fitq_supported(L.gu_type))
                kernels::fitq_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_, tok_all_ + pos, 1, ne, x,
                                             stq_fused_scr_, stq_out_chunk_[0], st, 1, limit);
            else
                kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_, tok_all_ + pos, 1, ne, x,
                                             stq_fused_scr_, stq_out_chunk_[0], st, 1, limit);
            scatter_weighted_add(stq_out_chunk_[0], tok_all_ + pos, w_exp_ + pos, ne, n, out, st);
            if (ae.pre_slot >= 0 && (size_t) ae.pre_slot < stq_pre_free_.size())
                cudaEventRecord(stq_pre_free_[(size_t) ae.pre_slot], st);
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (ae.pre_slot >= 0 && (size_t) ae.pre_slot < stq_pre_ready_.size())
            cudaStreamWaitEvent(dq_st_, stq_pre_ready_[(size_t) ae.pre_slot], 0);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        if (kernels::cpu::fitq_supported(L.gu_type)) {
            kernels::fitq_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
            kernels::fitq_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        } else {
            kernels::exl3_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
            kernels::exl3_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        }
        cudaEventRecord(dq_done_[d], dq_st_);
        if (ae.pre_slot >= 0 && (size_t) ae.pre_slot < stq_pre_free_.size())
            cudaEventRecord(stq_pre_free_[(size_t) ae.pre_slot], dq_st_);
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
    if (pf_on_ && tl >= 0 && (size_t) tl + 1 < pf_base_.size() && pf_base_[(size_t) tl + 1] > pf_recorded) {
        if (!record_pf_copy(pf_base_[(size_t) tl + 1], err)) return false;
        release_done(false);
    }

    // Phase 3: pipelined multi-peer return via double-buffered stq_out_chunk_[0..1] + add_inplace/scatter_weighted_add.
    if (!launched.empty()) {
        cudaEventRecord(out_chunk_free_[0], st);
        uint64_t ret_seq = 0;
        bool any_non_p2p_ret = false;
        for (size_t p : launched) {
            StqPeerPrefill* sp = peer_of(p);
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
                    if (!sp->can_p2p()) {
                        if (stq_ret_free_ev_ != nullptr) any_non_p2p_ret = true;
                        else if (sp->ret_free_event()) cudaEventRecord((cudaEvent_t) sp->ret_free_event(), copy_);
                    } else if (sp->acc_free_event()) {
                        cudaEventRecord((cudaEvent_t) sp->acc_free_event(), copy_);
                    }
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
        if (any_non_p2p_ret && stq_ret_free_ev_) cudaEventRecord(stq_ret_free_ev_, copy_);
        pj.disarm();
    }

    // Opportunistically prefetch next layer's RAM experts during its attention + shared window.
    if (tl + 1 < run_layers_) prefetch_stq_layer(tl + 1);

    // Phase 4: join CPU ExpertPool thread (if active), upload hrows_, and accumulate deterministically into out.
    if (!cpu_list.empty() && cpu_rows > 0) {
        join_cpu();
        std::vector<std::pair<int32_t, int32_t>> pairs((size_t) cpu_rows);
        for (int32_t r = 0; r < (int32_t) cpu_rows; ++r)
            pairs[(size_t) r] = {tok_h[cpu_pos + r], r};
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
                huw[k] = w_h[cpu_pos + r];
                ++k;
            }
            ++n_utok;
        }
        hus[n_utok] = (int32_t) pairs.size();
        cudaMemcpyAsync(stq_out_chunk_[0], m_.prompt_host().hrows, (size_t) cpu_rows * (size_t) n * sizeof(float),
                        cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_u_tok_ + u_tok_off, hut, (size_t) n_utok * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_u_start_ + u_start_off, hus, ((size_t) n_utok + 1) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_u_row_ + u_row_off, hur, pairs.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_u_w_ + u_row_off, huw, pairs.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        gather_weighted_add_grouped(stq_out_chunk_[0], d_u_tok_ + u_tok_off, d_u_start_ + u_start_off,
                                    d_u_row_ + u_row_off, d_u_w_ + u_row_off, n_utok, n, out, st);
    }

    if (x_f32_pre_staged && x_h_f32_ready_ev_) cudaStreamWaitEvent(st, x_h_f32_ready_ev_, 0);
    if (x_f16_pre_staged && x_h_f16_ready_ev_) cudaStreamWaitEvent(st, x_h_f16_ready_ev_, 0);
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
