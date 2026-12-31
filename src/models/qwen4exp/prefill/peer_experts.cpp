#include "experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

PeerShare::Layer build_peer_layer(int64_t l, const basalt::kernels::cpu::ExpertLayout& lay,
                                  int mmq_gt, int mmq_ut, int mmq_dt,
                                  size_t mmq_gub, size_t mmq_gb, size_t mmq_ub, size_t mmq_db) {
    const auto& f = lay.fmt[(size_t) l];
    const size_t down_at = peer_down_at(mmq_plan());
    const bool native = lay.native;
    const size_t up_off = f.up_off, down_off = f.down_off, tail = f.tail, bytes = f.bytes;

    PeerShare::Layer L;
    L.gu_type = mmq_gt;
    L.d_type = mmq_dt;
    L.up_type = mmq_ut;
    L.up_at = mmq_gb;
    L.gu_stride = mmq_gub;
    L.down_off = down_at;
    L.d_stride = mmq_db;
    L.stage = [=](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
        const cudaStream_t s = (cudaStream_t) stream;
        uint8_t* grp_d = grp + down_at;
        float* sc_base = peer_scales(grp_d);
        bool all_on_peer = native && !blobs.empty() && blobs.size() <= (size_t) mmq::kGatherGroupMax;
        for (size_t q = 0; all_on_peer && q < blobs.size(); ++q) all_on_peer = blobs[q].second;
        bool gathered_group = false;
        if (all_on_peer) {
            mmq::GatherGroup gg;
            gg.first = 0;
            gg.n = (int) blobs.size();
            for (size_t q = 0; q < blobs.size(); ++q) gg.blob[q] = blobs[q].first;
            gathered_group = mmq::gather_native_group(gg, up_off, mmq_gb, down_off, mmq_db, grp, mmq_gub, grp_d, mmq_db,
                                                      stream, tail ? bytes - tail : 0, tail ? sc_base : nullptr, mmq_ub);
        }
        if (!gathered_group) {
            for (size_t q = 0; q < blobs.size(); ++q) {
                const uint8_t* bd = blobs[q].first;
                const bool on_peer = blobs[q].second;
                if (!native) {
                    mmq::gather_q2(bd, grp + q * mmq_gub, grp_d + q * mmq_db, stream);
                } else if (on_peer) {
                    mmq::gather_native(bd, bd + up_off, mmq_gb, bd + down_off, mmq_db,
                                       grp + q * mmq_gub, grp_d + q * mmq_db, stream,
                                       tail ? bd + bytes - tail : nullptr, tail ? sc_base + 4 * q : nullptr, mmq_ub);
                } else {
                    // Pinned host RAM blob: direct DMA into the group slot on this peer's staging stream.
                    if (up_off == mmq_gb) {
                        cudaMemcpyAsync(grp + q * mmq_gub, bd, mmq_gb + mmq_ub, cudaMemcpyHostToDevice, s);
                    } else {
                        cudaMemcpyAsync(grp + q * mmq_gub, bd, mmq_gb, cudaMemcpyHostToDevice, s);
                        cudaMemcpyAsync(grp + q * mmq_gub + mmq_gb, bd + up_off, mmq_ub, cudaMemcpyHostToDevice, s);
                    }
                    cudaMemcpyAsync(grp_d + q * mmq_db, bd + down_off, mmq_db, cudaMemcpyHostToDevice, s);
                    if (tail != 0)
                        cudaMemcpyAsync(sc_base + 4 * q, bd + bytes - tail, 16, cudaMemcpyHostToDevice, s);
                }
            }
        }
        cudaMemsetAsync(grp + blobs.size() * mmq_gub, 0, MMQ_TAIL, s);
        cudaMemsetAsync(grp_d + blobs.size() * mmq_db, 0, MMQ_TAIL, s);
    };
    mmq::SwigluForm form;
    form.scale_gu = mmq_gt == GGML_TYPE_NVFP4;
    form.scale_down = mmq_dt == GGML_TYPE_NVFP4;
    L.act = [native, tail, down_at, form](const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
        const float* sc = native && tail ? peer_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0 : nullptr;
        mmq::swiglu(gu, h, lv.rows, FF, !native, stream, sc, lv.bounds, lv.n, form);
    };
    return L;
}

}  // namespace

void Prefill::Run::Chunk::prepare_peers(int64_t layer) {
    if (!mpp || peer_order.empty() || layer < c_lb || layer >= c_le) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const int gt = lay.native ? lay.fmt[(size_t) layer].gu_type : 42;
    const int dt = lay.native ? lay.fmt[(size_t) layer].d_type : 42;
    const int ut = lay.native ? lay.fmt[(size_t) layer].up_type : 42;
    const size_t gub = mmq::gu_slot_bytes(gt, ut, FF, N);
    const size_t gb = mmq::matrix_bytes(gt, FF, N);
    const size_t ub = mmq::matrix_bytes(ut, FF, N);
    const size_t db = mmq::matrix_bytes(dt, N, FF);
    const PeerShare::Layer L = build_peer_layer(layer, lay, gt, ut, dt, gub, gb, ub, db);

    for (size_t p = 0; p < mpp->cards.size(); ++p) {
        const std::vector<int32_t>& ids = peer_order[(size_t) layer][p];
        if (ids.empty()) continue;
        auto& card = mpp->cards[p];
        std::vector<PeerShare::Expert> ex;
        ex.reserve(ids.size());
        for (int32_t e : ids) {
            PeerShare::Expert x;
            const bool is_home = card.peer && card.peer->has(layer, e);
            x.on_peer = is_home;
            x.blob = is_home ? card.peer->slot_ptr(layer, e) : m.src->blob(layer, e);
            ex.push_back(x);
        }
        card.share->prepare(L, ex);
    }
}

bool Prefill::Run::Chunk::start_peer_bcast(int64_t l) {
    if (!mpp || (!stream_all && T < 1024)) return true;
    const MmqPlan& mp_plan = mmq_plan();
    const bool use_mmq_l = mp_plan.any && mp_plan.layer[(size_t) l];
    const bool fp4_l = use_mmq_l && lay0.native && lay0.fmt[(size_t) l].gu_type == GGML_TYPE_NVFP4 &&
                       lay0.fmt[(size_t) l].d_type == GGML_TYPE_NVFP4 && lay0.fmt[(size_t) l].tail != 0 &&
                       T >= FP4_MIN_TOKENS;
    const bool fused_nat_l = use_mmq_l && lay0.native &&
                             fused::native_supported(lay0.fmt[(size_t) l].gu_type,
                                                     lay0.fmt[(size_t) l].d_type,
                                                     lay0.fmt[(size_t) l].up_type,
                                                     lay0.fmt[(size_t) l].n_embd,
                                                     lay0.fmt[(size_t) l].n_ff);
    const bool mx8_l = mp_plan.mx8_any && mp_plan.mx8[(size_t) l];
    if (!use_mmq_l || fp4_l || fused_nat_l || mx8_l) return true;

    const int mmq_gt = lay0.native ? lay0.fmt[(size_t) l].gu_type : 42;
    const core::OnDevice om(mpp->main_dev);
    const float* x = m.mixed32(T, m.cs);
    cudaEventRecord(mpp->ev_x, m.cs);
    cudaStreamWaitEvent(mpp->s_bcast, mpp->ev_x, 0);
    for (size_t p = 0; p < mpp->cards.size(); ++p)
        cudaStreamWaitEvent(mpp->s_bcast, (cudaEvent_t) mpp->cards[p].share->input_done_event(), 0);
    cudaMemcpyAsync(mpp->hw, m.w, (size_t) (T * K) * sizeof(float), cudaMemcpyDeviceToHost, mpp->s_bcast);
    const size_t kb = (size_t) mmq::q8_blocks(N);
    const size_t bb = (mmq::q8_bytes(1, N) - mmq::q8_bytes(0, N)) / kb;
    constexpr int64_t kStrip = 2048;
    for (int64_t r0 = 0; r0 < T; r0 += kStrip) {
        const int64_t nr = std::min<int64_t>(kStrip, T - r0);
        mmq::quantize(x + (size_t) r0 * (size_t) N, nullptr, mpp->dxq, mmq_gt, N, N, nr, mpp->s_bcast);
        cudaMemcpy2DAsync((uint8_t*) mpp->hxq + (size_t) r0 * bb, (size_t) T * bb, mpp->dxq, (size_t) nr * bb,
                          (size_t) nr * bb, kb, cudaMemcpyDeviceToHost, mpp->s_bcast);
    }
    cudaEventRecord(mpp->ev_xq, mpp->s_bcast);
    const cudaError_t q = cudaStreamQuery(mpp->s_bcast);
    if (q != cudaSuccess && q != cudaErrorNotReady) {
        err = std::string("prefill peer broadcast: ") + cudaGetErrorString(q);
        return false;
    }
    peer_bcast_started = true;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::peer_experts() {
    if (!mpp || !use_mmq || fused_l || fp4_l || mx8_l) return true;
    const size_t P = mpp->cards.size();
    bool any_prepared = false, any_rows = false;
    for (size_t p = 0; p < P; ++p) {
        if (!order_peer[p].empty()) any_prepared = true;
        if (rows_peer[p] > 0) any_rows = true;
    }
    if (!any_prepared) return true;

    const bool any_reduce = n_reduced_peers > 0;
    if (any_rows && !chunk.peer_bcast_started) {
        // Quantize and copy the layer's q8_1 activations (and routing weights) ONCE for all active peer cards.
        const core::OnDevice om(mpp->main_dev);
        cudaEventRecord(mpp->ev_x, m.cs);
        cudaStreamWaitEvent(mpp->s_bcast, mpp->ev_x, 0);
        for (size_t p = 0; p < P; ++p) {
            if (rows_peer[p] > 0)
                cudaStreamWaitEvent(mpp->s_bcast, (cudaEvent_t) mpp->cards[p].share->input_done_event(), 0);
        }
        if (any_reduce)
            cudaMemcpyAsync(mpp->hw, m.w, (size_t) (T * K) * sizeof(float), cudaMemcpyDeviceToHost, mpp->s_bcast);
        const size_t kb = (size_t) mmq::q8_blocks(N);
        const size_t bb = (mmq::q8_bytes(1, N) - mmq::q8_bytes(0, N)) / kb;
        constexpr int64_t kStrip = 2048;
        const float* x = m.mixed32(T, m.cs);
        for (int64_t r0 = 0; r0 < T; r0 += kStrip) {
            const int64_t nr = std::min<int64_t>(kStrip, T - r0);
            mmq::quantize(x + (size_t) r0 * (size_t) N, nullptr, mpp->dxq, mmq_gt, N, N, nr, mpp->s_bcast);
            cudaMemcpy2DAsync((uint8_t*) mpp->hxq + (size_t) r0 * bb, (size_t) T * bb, mpp->dxq, (size_t) nr * bb,
                              (size_t) nr * bb, kb, cudaMemcpyDeviceToHost, mpp->s_bcast);
        }
        cudaEventRecord(mpp->ev_xq, mpp->s_bcast);
        const cudaError_t q = cudaStreamQuery(mpp->s_bcast);
        if (q != cudaSuccess && q != cudaErrorNotReady) {
            err = std::string("prefill peer broadcast: ") + cudaGetErrorString(q);
            return false;
        }
    }

    const PeerShare::Layer L = build_peer_layer(l, lay, mmq_gt, mmq_ut, mmq_dt, mmq_gub, mmq_gb, mmq_ub, mmq_db);
    const PeerShare::SharedInput sin{mpp->hxq, any_reduce ? mpp->hw : nullptr, mpp->ev_xq};
    const int n_slices = (int) ((T + kPeerReduceSlice - 1) / kPeerReduceSlice);

    for (size_t p = 0; p < P; ++p) {
        const std::vector<int32_t>& ids = order_peer[p];
        if (ids.empty()) continue;
        auto& card = mpp->cards[p];
        std::vector<PeerShare::Expert> ex;
        ex.reserve(ids.size());
        for (int32_t e : ids) {
            PeerShare::Expert x;
            const bool is_home = card.peer && card.peer->has(l, e);
            x.on_peer = is_home;
            x.blob = is_home ? card.peer->slot_ptr(l, e) : m.src->blob(l, e);
            x.tok = src_h + m.off[(size_t) e];
            x.pair = m.pair_host.data() + m.off[(size_t) e];
            x.n = (int) m.cnt[(size_t) e];
            ex.push_back(x);
        }
        PeerShare::Reduce red;
        PeerShare::Reduce* red_ptr = nullptr;
        float* dst_p = nullptr;
        if (peer_reduced[p]) {
            red.w_main = m.w;
            red.w_count = T * K;
            red.host_acc_bf16 = card.host_acc_bf16;
            red.host_slice_rows = kPeerReduceSlice;
            red.host_slice_events = card.slice_ev_ptrs.data();
            red.host_slice_count = n_slices;
            red_ptr = &red;
        } else {
            dst_p = m.Dm + (size_t) peer_off[p] * (size_t) N;
        }
        if (!card.share->run(L, nullptr, (int) T, ex, dst_p, m.cs, err, red_ptr, &sin)) return false;
        if (peer_reduced[p] && !red.active) {
            err = "prefill peer: reduction was planned for CUDA" + std::to_string(card.dev) +
                  " but did not activate";
            return false;
        }
        peer_active[p] = 1;
    }

    if (stream_all && l + 1 < chunk.c_le) chunk.prepare_peers(l + 1);
    return true;
}

}  // namespace basalt::prefill
