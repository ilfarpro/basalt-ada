// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/core/gpu_mem_info.hpp"

namespace basalt::models::deepseek41 {

PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
    stq_peers_.clear();
    stop_prefetch();
    if (copy_) cudaStreamSynchronize(copy_);
    for (auto ev : file_free_) if (ev) cudaEventDestroy(ev);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (d2h_st_) cudaStreamSynchronize(d2h_st_);
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
        if (out_chunk_ready_[i]) cudaEventDestroy(out_chunk_ready_[i]);
        if (out_chunk_free_[i]) cudaEventDestroy(out_chunk_free_[i]);
    }
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) cublasDestroy(blas_);
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    for (const auto& o : pf_out_) cudaEventDestroy(o.first);
    for (Stage& b : stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (Stage& b : dstage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventDestroy(h_done_[i]);
    if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
    if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
    if (x_f16_ev_) cudaEventDestroy(x_f16_ev_);
    if (x_cast_ev_) cudaEventDestroy(x_cast_ev_);
    if (x_h_f16_ready_ev_) cudaEventDestroy(x_h_f16_ready_ev_);
    if (x_h_f32_ready_ev_) cudaEventDestroy(x_h_f32_ready_ev_);
    for (cudaEvent_t e : stq_pre_ready_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : stq_pre_free_)
        if (e) cudaEventDestroy(e);
    if (d2h_st_) cudaStreamDestroy(d2h_st_);
    if (ids_st_) cudaStreamDestroy(ids_st_);
    if (copy_) cudaStreamDestroy(copy_);
    if (stq_ret_free_ev_) cudaEventDestroy(stq_ret_free_ev_);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (stq_cpu_act_) platform::free_aligned(stq_cpu_act_);
}

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
        if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_.expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    if (all_stq_ && host.ring && m_.cards() == 1 && !tier_->peer() && core::current_device_integrated()) {
        const auto stride = prefillp::file_stride(slot_, platform::DirectFile::alignment());
        if (stride * prefillp::kFileBanks * prefillp::kFileBatch <= slot_ * host.ring_pieces) file_stride_ = stride;
    }
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
    max_rows_ = prefillp::stage_rows(K, cap_);
    const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For pure STQ/EXL3 packs size xq1_/xq2_/gu_ for kStqChunkRows FP16 and kSharedRows MMQ sub-chunks only.
    size_t xq1_bytes = 0, xq2_bytes = 0, gu_bytes = 0;
    if (all_stq_) {
        const int64_t engram_cols = (int64_t) m_.pack().engram.hash.n_cols() * 256;
        const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
        xq1_bytes = std::max<size_t>((size_t) kStqChunkRows * n * 2,
                                     mmq::q8_bytes(kSharedRows, std::max<int64_t>(g_.n_embd, engram_cols)));
        xq2_bytes = std::max<size_t>((size_t) kStqChunkRows * ff * 2, mmq::q8_bytes(kSharedRows, nf));
        gu_bytes = std::max<size_t>((size_t) kStqChunkRows * 2 * ff * 4, (size_t) kSharedRows * 2 * (size_t) nf * 4);
    } else {
        xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                     has_stq_ ? (size_t) kStqChunkRows * n * 2 : 0);
        xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                     has_stq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
        gu_bytes = R * 2 * ff * 4;
    }
    xq1_bytes_ = xq1_bytes;
    bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    ok = ok && dev(gu_, gu_bytes);
    ok = ok && dev(ident_, E * 4) && (all_stq_ || (dev(rows_, E * n * 4) && dev(map_, E * 4))) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
    if (has_stq_) {
        stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
        // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM)
        // and whose output fits in `stq_out_chunk_[0]`.
        int64_t lo = 0, hi = std::min<int64_t>({(int64_t) E, (int64_t) kStqChunkRows, 65535});
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
            else hi = mid - 1;
        }
        stq_v8_max_rows_ = lo;
        const size_t u_start_cap = E + (size_t) g_.n_expert + 1;
        ok = ok && dev(tok_all_, E * 4) &&
             dev(w_exp_, E * sizeof(float)) &&
             pin(h_w_ids_, E * sizeof(float)) &&
             pin(h_w_exp_[0], E * sizeof(float)) &&
             pin(h_w_exp_[1], E * sizeof(float)) &&
             dev(d_u_tok_, E * 4) &&
             dev(d_u_start_, u_start_cap * 4) &&
             dev(d_u_row_, E * 4) &&
             dev(d_u_w_, E * sizeof(float)) &&
             dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
             dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
             pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
        for (int i = 0; i < 2; ++i) {
            ok = ok && dev(stq_out_chunk_[i], (size_t) kStqChunkRows * n * sizeof(float)) &&
                 pin(h_u_tok_[i], E * 4) &&
                 pin(h_u_start_[i], u_start_cap * 4) &&
                 pin(h_u_row_[i], E * 4) &&
                 pin(h_u_w_[i], E * sizeof(float)) &&
                 cudaEventCreateWithFlags(&out_chunk_ready_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&out_chunk_free_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        for (int i = 0; i < 2; ++i) {
            ok = ok && dev(dq_gu_[i], 2 * ff * n * sizeof(uint16_t)) &&
                 dev(dq_dn_[i], n * ff * sizeof(uint16_t)) &&
                 cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
    }
    ok = ok && pin(h_ids_, E * 4);
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && (all_stq_ || pin(h_map_[i], E * 4)) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    const size_t stage_cap = all_stq_ ? 1 : (size_t) kStageExperts;
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && dev(b.blobs, slot_ * stage_cap) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&x_f16_ev_, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "out of memory for the prefill expert buffers";
        return false;
    }
    mmq::iota(ident_, (int64_t) E, nullptr);
    cudaDeviceSynchronize();
    // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
    // for the expert copies queued on the card
    std::vector<std::pair<int, int64_t>> routed, all, pointers;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
        add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
        add(routed, e.d_type, g_.n_embd);
        if (direct_weights(e, g_)) {
            add(pointers, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(pointers, e.d_type, g_.n_embd);
        }
    }
    all = routed;
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
    auto pointer_weights = [&](int t, int64_t rows) {
        return std::find(pointers.begin(), pointers.end(), std::make_pair(t, rows)) != pointers.end();
    };
    for (const auto& [t, rows] : all) mmq::load(t, rows, pointer_weights(t, rows));
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows, pointer_weights(t, rows));
        }
    // --gpu-mode peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the main
    // card. In --gpu-mode split the tier has no peer card, so this stays empty and the single-card path is
    // untouched; a card whose buffers do not fit falls back to the main card staging its experts.
    if (has_stq_ && tier_ && tier_->peer()) {
        uint64_t max_blob = 0;
        for (const ExpertLayer& e : m_.pack().experts) {
            if (!layer_is_exl3(e)) continue;
            for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
        }
        bool any_non_p2p = false;
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            const int pdev = tier_->peers()[c]->device();
            int can_01 = 0, can_10 = 0;
            if (cudaDeviceCanAccessPeer(&can_01, device_, pdev) != cudaSuccess || !can_01 ||
                cudaDeviceCanAccessPeer(&can_10, pdev, device_) != cudaSuccess || !can_10) {
                any_non_p2p = true;
                cudaGetLastError();
            }
        }
        if (any_non_p2p) {
            // Reuse PromptHost's persistent portable pinned activation broadcast and shared return buffers so
            // prompt open/close never pays multi-GB cudaHostAlloc/cudaFreeHost cost.
            host.ensure_stq_peer_host(cap_, (int64_t) E, g_.n_embd);
            stq_h_x_ = host.stq_h_x;
            stq_h_x_f16_ = host.stq_h_x_f16;
            if (cudaEventCreateWithFlags(&stq_ret_free_ev_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                stq_ret_free_ev_ = nullptr;
            }
            if (cudaStreamCreateWithFlags(&d2h_st_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&x_cast_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&x_h_f16_ready_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&x_h_f32_ready_ev_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                stq_h_x_ = nullptr;
                stq_h_x_f16_ = nullptr;
            }
        }
        stq_peers_.resize(tier_->peers().size());
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            StqPeerPrefill::Dims dims;
            dims.main_device = device_;
            dims.peer_device = tier_->peers()[c]->device();
            dims.n_embd = g_.n_embd;
            dims.n_ff = g_.n_ff_exp;
            dims.max_tokens = cap_;
            dims.max_rows = (int64_t) cap_ * g_.n_used;
            dims.max_blob_bytes = max_blob;
            dims.peer_reserve_bytes = tier_->peer_reserve_bytes(c);
            if (host.stq_peer_ret != nullptr && host.stq_ret_rows >= (int64_t) E && stq_ret_free_ev_ != nullptr) {
                dims.host_ret = host.stq_peer_ret;
                dims.host_ret_rows = host.stq_ret_rows;
                dims.host_ret_free_ev = stq_ret_free_ev_;
            }
            dims.enable_reduce = true;
            dims.allow_fp16_x = (x_f16_ != nullptr);
            auto sp = std::make_unique<StqPeerPrefill>();
            std::string pe;
            if (!sp->open(dims, pe)) {
                basalt::log::warn("basalt deepseek41",
                                  "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                  dims.peer_device, pe.c_str());
                continue;
            }
            if (sp->fp16_x_only()) {
                basalt::log::info("basalt deepseek41",
                                  "peer STQ prefill on card %d opened in FP16-activation mode (tight peer VRAM)",
                                  dims.peer_device);
            }
            stq_peers_[c] = std::move(sp);
        }
    }
    return true;
}

void PrefillFfnImpl::finish_init(uint64_t keep_free_bytes) {
    if (!has_stq_ || !tier_ || !tier_->peer()) return;
    core::OnDevice here(device_);
    if (all_stq_ && slot_ > 0 && stq_pre_blobs_.empty()) {
        size_t pf_free = 0, pf_tot = 0;
        if (basalt::core::gpu_mem_info(&pf_free, &pf_tot) == cudaSuccess) {
            const uint64_t pre_keep = keep_free_bytes + (32ull << 20);
            const size_t n_pre = pf_free > pre_keep ? std::min<size_t>(16, (pf_free - pre_keep) / slot_) : 0;
            for (size_t k = 0; k < n_pre; ++k) {
                uint8_t* pb = nullptr;
                cudaEvent_t ev_r = nullptr, ev_f = nullptr;
                if (cudaMalloc((void**) &pb, slot_) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev_r, cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    if (pb) cudaFree(pb);
                    if (ev_r) cudaEventDestroy(ev_r);
                    if (ev_f) cudaEventDestroy(ev_f);
                    break;
                }
                dev_.push_back(pb);
                stq_pre_blobs_.push_back(pb);
                stq_pre_ready_.push_back(ev_r);
                stq_pre_free_.push_back(ev_f);
            }
        } else {
            cudaGetLastError();
        }
    }
    int n_open = 0, n_red = 0, n_p2p = 0, peer_pre = 0;
    for (const auto& sp : stq_peers_) {
        if (!sp || !sp->is_open()) continue;
        ++n_open;
        if (sp->can_reduce()) ++n_red;
        if (sp->can_p2p()) ++n_p2p;
        peer_pre += sp->pre_slots();
    }
    basalt::log::info("basalt deepseek41",
                      "peer STQ prefill: %d/%zu cards open (%d reduce, %d p2p), chunk cap %d, pre-stage slots %zu main + %d peer",
                      n_open, stq_peers_.size(), n_red, n_p2p, cap_, stq_pre_blobs_.size(), peer_pre);
}

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens) {
    core::OnDevice here(device_);
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    x_staged_layer_ = -1;
    x_staged_tokens_ = 0;
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
    stq_pre_layer_ = -1;
    if (all_stq_ && run_layers_ > 0) prefetch_stq_layer(0);
    early_layer_ = -1;
    if (!has_stq_) recent_.resize(tokens.size());
}

static bool stage_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}

bool PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x, std::string& err,
                                    const float* weights) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    ids_x_f16_ready_ = false;
    const size_t bytes = (size_t) T * (size_t) g_.n_used * sizeof(*ids);
    if (!stage_ok(cudaEventRecord(ids_ev_in_, st), err) ||
        !stage_ok(cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0), err) ||
        !stage_ok(cudaMemcpyAsync(h_ids_, ids, bytes, cudaMemcpyDeviceToHost, ids_st_), err)) return false;
    if (has_stq_ && weights != nullptr) {
        if (!stage_ok(cudaMemcpyAsync(h_w_ids_, weights, (size_t) T * (size_t) g_.n_used * sizeof(float),
                                      cudaMemcpyDeviceToHost, ids_st_), err)) return false;
        w_staged_layer_ = il;
    } else {
        w_staged_layer_ = -1;
    }
    if (!stage_ok(cudaEventRecord(ids_ev_out_, ids_st_), err)) return false;
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    if (x && has_stq_ && x_f16_ && T >= 64 && layer_is_exl3(m_.pack().experts[(size_t) il]) &&
        stq_peer_for(il - tier_lo_) != nullptr) {
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) g_.n_embd, st);
        if (!stage_ok(cudaEventRecord(x_f16_ev_, st), err)) return false;
        ids_x_f16_ready_ = true;
    }
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    x_staged_layer_ = -1;
    x_staged_tokens_ = 0;
    if (has_stq_ && x != nullptr && T >= 64 && d2h_st_ != nullptr && stq_h_x_ != nullptr && !stq_peers_.empty()) {
        bool any_non_p2p = false;
        for (const auto& sp : stq_peers_) {
            if (sp && sp->is_open() && !sp->can_p2p()) {
                any_non_p2p = true;
                break;
            }
        }
        if (any_non_p2p) {
            cudaStreamWaitEvent(d2h_st_, ids_ev_out_, 0);
            for (StqPeerPrefill* prev : prev_h_f32_peers_) {
                if (void* ev = prev->x_done_event()) cudaStreamWaitEvent(d2h_st_, (cudaEvent_t) ev, 0);
            }
            prev_h_f32_peers_.clear();
            cudaMemcpyAsync(stq_h_x_, x, (size_t) T * (size_t) g_.n_embd * sizeof(float), cudaMemcpyDeviceToHost,
                            d2h_st_);
            cudaEventRecord(x_h_f32_ready_ev_, d2h_st_);
            x_staged_layer_ = il;
            x_staged_tokens_ = T;
        }
    }
    if (il == tier_lo_) {
        stop_prefetch();
        ahead_ = false;
        ahead_primed_ = true;
        if (!has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs) {
            ahead_ = start_ahead();
            if (ahead_) {
                const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                while (issued_ < target)
                    if (!issue_next(err)) return false;
            }
        } else if (has_stq_ && tier_ && run_layers_ > 0 && T >= 64) {
            (void) start_file_prefetch(1);
        }
    }
    return true;
}

// Give the next layer's first groups a head start while attention runs. Only pinned RAM can supply an early copy.
bool PrefillFfnImpl::stage_next(int il, std::string& err) {
    const int next = il + 1 - tier_lo_;
    if (!tier_ || (size_t) next >= recent_.size()) return true;
    const ExpertLayer& layer = m_.pack().experts[(size_t) (il + 1)];
    const int count = prefillp::EarlyExperts::limit(layer_tokens_[(size_t) next], layer.has_per_expert());
    if (!count || !direct_weights(layer, g_)) return true;
    // The current layer has consumed both groups, including any slots exchanged between the two buffers.
    if (!stage_ok(cudaStreamWaitEvent(copy_, h_done_[il & 1], 0), err)) return false;
    const size_t stride = staged_stride(layer);
    for (int i = 0; i < prefillp::EarlyExperts::kSlots; ++i) {
        Stage& b = stage_[(launch_ + i / kStageExperts) & 1];
        early_.slots[i] = {-1, nullptr, b.blobs + stride * (size_t) (i % kStageExperts)};
    }
    int n = 0;
    auto issue = [&](int e) {
        const auto* src = tier_->locate(next, e).pinned;
        if (!src) return true;
        auto& slot = early_.slots[n++];
        slot.expert = e;
        slot.src = src;
        return stage_ok(cudaMemcpyAsync(slot.dst, src, layer.blob_bytes, cudaMemcpyHostToDevice, copy_), err);
    };
    const auto& recent = recent_[(size_t) next];
    for (int e : recent) {
        if (n == count) break;
        if (!issue(e)) return false;
    }
    for (int e = 0; e < g_.n_expert && n < count; ++e)
        if (!std::binary_search(recent.begin(), recent.end(), e) && !issue(e)) return false;
    if (n) early_layer_ = il + 1;
    return true;
}

bool PrefillFfnImpl::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
            std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_.expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    // All three paths consume the same host IDs and reuse a map from two layers ago.
    const bool staged = ids_staged_layer_ == il && ids_staged_tokens_ == T;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    if (!staged) {
        if (!stage_ok(cudaStreamSynchronize(st), err)) return false;
        if (!stage_ok(core::device_copy(h_ids_, ids, (size_t) T * K * sizeof(*ids), cudaMemcpyDeviceToHost), err))
            return false;
    }
    const int buf = il & 1;
    if (!stage_ok(cudaEventSynchronize(h_done_[buf]), err)) return false;
    if (layer_is_exl3(el)) {
        if (il == tier_lo_ && !ahead_primed_) {
            stop_prefetch();
            if (tier_ && run_layers_ > 0 && T >= 64) (void) start_file_prefetch(1);
        }
        ahead_primed_ = false;
        return routed_stq(il, T, x, ids, w, out, st, err);
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
        stop_prefetch();
        ahead_ = false;
        if (tier_ && (int64_t) T * K >= prefillp::kAheadPairs) ahead_ = start_ahead();
    }
    ahead_primed_ = false;
    const cudaEvent_t input_ready = staged ? ids_ev_in_ : nullptr;
    if (ahead_) return routed_ahead(il, T, x, w, out, st, err, input_ready);
    int32_t* const map_h = h_map_[buf];
    std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    std::vector<int> used;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!by[(size_t) e].empty()) used.push_back(e);
    Share share;
    if (tier_ && !plan_share(il, T, x, w, by, used, share, map_h, stream, err, input_ready)) return false;

    const bool zero_copy = direct_weights(el, g_);
    const bool early = il == early_layer_;
    early_layer_ = -1;
    const int tl = il - tier_lo_;
    if ((size_t) tl < recent_.size())
        recent_[(size_t) tl].assign(used.begin(),
                                    used.begin() + std::min<size_t>(used.size(), prefillp::EarlyExperts::kSlots));
    const uint64_t first = launch_;
    const size_t stride = staged_stride(el);
    if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
    int64_t pos = 0;
    size_t bnd_off = 0;
    for (size_t b0 = 0; b0 < used.size();) {
        // experts of this launch: up to kStageExperts, up to max_rows_ rows
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
            if (nb > 0 && rows + c > max_rows_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        const uint64_t group = launch_ - first;
        if (early && group == 0) early_.match(used, nb);
        Stage& B = stage_[launch_++ & 1];
        // Reuse the pinned arrays once copied, and the same set of device slots once consumed.
        if (!stage_ok(cudaEventSynchronize(B.copied), err) || !stage_ok(cudaStreamWaitEvent(copy_, B.done, 0), err))
            return false;
        const auto* slots = early ? early_.slots + (group & 1) * kStageExperts : nullptr;
        auto destination = [&](int q) { return slots ? slots[q].dst : B.blobs + stride * (size_t) q; };
        struct DownCopy {
            uint8_t* dst;
            const uint8_t* src;
        } down[kStageExperts];
        int nd = 0;
        std::vector<int> from_file;
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = destination(q);
            core::ExpertTier::Source src;
            if (tier_) src = tier_->locate(tl, e);
            if (src.dev && zero_copy) {
                B.h_w_gu[q] = src.dev;
                B.h_w_dn[q] = src.dev + L.down_off;
                continue;
            } else if (src.dev) {
                if (!stage_ok(cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_), err)) return false;
            } else if (src.pinned) {
                if (!slots || !slots[q].ready(group, e, src.pinned)) {
                    const size_t bytes = zero_copy ? L.down_off : L.bytes;
                    if (!stage_ok(cudaMemcpyAsync(dst, src.pinned, bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
                    if (zero_copy) down[nd++] = {dst + L.down_off, src.pinned + L.down_off};
                }
            } else {
                from_file.push_back(q);
            }
            B.h_w_gu[q] = dst;
            B.h_w_dn[q] = dst + L.down_off;
        }
        if (!from_file.empty()) {
            std::atomic<bool> read_ok{true};
            std::atomic<size_t> next{0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                    const int q = from_file[i];
                    const int e = used[b0 + (size_t) q];
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            if (!read_ok) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            for (int q : from_file)
                if (!stage_ok(cudaMemcpyAsync(destination(q), B.host + slot_ * (size_t) q, L.bytes, cudaMemcpyHostToDevice,
                                              copy_), err)) return false;
        }
        if (zero_copy) {
            const size_t bytes = (size_t) nb * sizeof(void*);
            if (!stage_ok(cudaMemcpyAsync(B.w_gu, B.h_w_gu, bytes, cudaMemcpyHostToDevice, copy_), err) ||
                !stage_ok(cudaMemcpyAsync(B.w_dn, B.h_w_dn, bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
        }
        int32_t* const tok_h = h_tok_[buf] + pos;
        int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
        int32_t tok_n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        bnd_off += (size_t) (nb + 1);
        // Queue the row indices before the down weights so the gather need only wait for gate/up.
        if (!stage_ok(cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaEventRecord(B.copied, copy_), err) || !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err))
            return false;
        mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        for (int i = 0; i < nd; ++i)
            if (!stage_ok(cudaMemcpyAsync(down[i].dst, down[i].src, L.bytes - L.down_off, cudaMemcpyHostToDevice, copy_),
                          err)) return false;
        if (nd && !stage_ok(cudaEventRecord(B.copied, copy_), err)) return false;
        mmq::Product p;
        p.w = zero_copy ? nullptr : B.blobs;
        p.w_ptrs = zero_copy ? B.w_gu : nullptr;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) g_.n_ff_exp;
        p.w_cols = g_.n_embd;
        p.expert_bytes = stride;
        p.n = nb;
        p.xq = xq1_;
        p.bounds = bnd_d;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        ctx_.run(p, st);
        // NVFP4 scale tails reach the activation with the down rows.
        if (nd && !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err)) return false;
        const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
        mmq::Product d;
        d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
        d.w_ptrs = zero_copy ? B.w_dn : nullptr;
        d.type = el.d_type;
        d.w_rows = g_.n_embd;
        d.w_cols = g_.n_ff_exp;
        d.expert_bytes = stride;
        d.n = nb;
        d.xq = xq2_;
        d.bounds = bnd_d;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = g_.n_embd;
        ctx_.run(d, st);
        if (!stage_ok(cudaEventRecord(B.done, st), err)) return false;
        b0 += (size_t) nb;
        pos += rows;
    }
    // The other card reuses the pinned staging once these copies finish.
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1 && !stage_ok(cudaStreamSynchronize(copy_), err)) return false;
    if (!finish_share(share, stream, err)) return false;
    if (!stage_ok(cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st), err) ||
        !stage_ok(cudaEventRecord(h_done_[buf], st), err)) return false;
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
    return stage_next(il, err);
}

bool PrefillFfnImpl::shared(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    auto Tn = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
        err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
        return false;
    }
    float* sg = gu_;
    float* su = gu_ + (size_t) kSharedRows * nf;
    // the three dense products over sub-chunks of kSharedRows tokens
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
        dense(gt, nf, n, xq1_, nc, sg, stream);
        if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
        dense(up, nf, n, xq1_, nc, su, stream);
        mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
        dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
    }
    return true;
}

void PrefillFfnImpl::set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
    split_share_ = share;
    split_rates_ = rates;
}

void PrefillFfnImpl::set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) {
    split_stq_ = peer;
    split_stq_rates_ = rates;
}

bool PrefillFfnImpl::dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > xq1_bytes_) return false;
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
        basalt::prefill::mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
        p.n = 1;
        p.xq = xq1_;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = out + (size_t) t0 * rows;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }
    return true;
}

// y[nc][rows] = x . W^T over bounds {0, nc}
void PrefillFfnImpl::dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
    basalt::prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = sbnd_;
    p.ids = ident_;
    p.total_rows = nc;
    p.max_rows = nc;
    p.dst = dst;
    p.ld_dst = rows;
    ctx_.run(p, stream);
}

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
