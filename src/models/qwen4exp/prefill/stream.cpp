#include "run.hpp"
#include "peer_plan.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

namespace {
bool checked(cudaError_t status, const char* operation, std::string& error) {
    if (status == cudaSuccess) return true;
    error = std::string("prefill: expert ") + operation + ": " + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool Prefill::Run::Chunk::wait_copy(int sl, cudaStream_t stream) {
    return checked(cudaStreamWaitEvent(stream, m.copied[sl], 0), "copy wait", err);
}

bool Prefill::Run::Chunk::record_used(int sl, cudaStream_t stream) {
    return checked(cudaEventRecord(m.used[sl], stream), "slot release", err);
}

bool Prefill::Run::Chunk::stage(int sl, const StreamEntry& en, size_t bytes, bool skip, std::string& error) {
    if (m.stage_live[sl] &&
        !checked(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0), "slot wait", error)) return false;
    if (!skip) {
        uint8_t* dst = m.stage_dev[sl];
        if (en.pdev) {
            if (peer_async) m.peer_stage.copy(dst, en.pdev, bytes, m.copy);
            else if (!checked(cudaMemcpyPeerAsync(dst, m.device, en.pdev, remote_device, bytes, m.copy),
                              "peer copy", error)) return false;
        } else {
            const uint8_t* src = en.job < 0 ? en.blob : m.stager->wait(en.job);
            if (!checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, m.copy), "upload", error)) return false;
            if (en.job >= 0 && !checked(m.stager->issued_one(en.job, m.copy), "host buffer release", error)) return false;
        }
    }
    // Even a skipped copy must preserve the ring dependency.
    if (!checked(cudaEventRecord(m.copied[sl], m.copy), "copy event", error)) return false;
    m.stage_live[sl] = true;
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    // Measured on a Windows 11 WDDM box (RTX 5060 Ti 16 GB on PCIe 3.0, CUDA 13.3): every per-layer
    // host readback of the routing counts costs ~32 ms regardless of the stream it rides on - D2H alone
    // with no events (6808 ms), events removed or not, on the compute stream or a side stream waiting
    // only the routing mark (6827 ms). 48 layers = ~1.5 s per chunk: prefill 5131 ms -> 6816 ms, and
    // the copies the snapshot saves cannot repay that. The same driver model batches submissions
    // wherever the platform layer reports that device memory pages out to system memory (Windows
    // and WSL2), so a readback in the middle of a working queue serializes it there and the
    // snapshot stays off until a cheaper host view of routing exists; elsewhere the flag is false
    // and the snapshot path runs unchanged.
    const bool readbacks_stall = basalt::platform::gpu_memory_pages();
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !mpp && m.hist_on
        && !readbacks_stall) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all && mpp != nullptr) {
        // Plan every MMQ layer's expert ownership across CUDA0 and all peer GPUs before building CUDA0's streaming ring,
        // so CUDA0 skips every expert assigned to a peer and peers can start pre-staging layer LB during attention.
        const size_t P = mpp->cards.size();
        const int64_t NE_l = m.g->n_expert;
        const int64_t each = std::max<int64_t>(1, T * K / std::max<int64_t>(1, NE_l));
        const double act_b = (double) mmq::q8_bytes(T, N);
        std::vector<uint8_t> can_red(P, 0);
        for (size_t p = 0; p < P; ++p) can_red[p] = mpp->cards[p].share->can_reduce((int) T) ? 1 : 0;
        peer_owner.assign((size_t) g.n_layers, std::vector<int8_t>((size_t) NE_l, -1));
        peer_order.assign((size_t) g.n_layers, std::vector<std::vector<int32_t>>(P));
        const MmqPlan& mp_plan = mmq_plan();
        for (int64_t l = c_lb; l < c_le; ++l) {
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
            if (!use_mmq_l || fp4_l || fused_nat_l || mx8_l) continue;

            std::vector<std::vector<int32_t>> home(P), ram(P);
            std::vector<int32_t> ram_ids;
            std::vector<int64_t> ram_rows;
            MultiPeerPlanIn pin;
            pin.n_peers = (int) P;
            pin.T = T;
            pin.K = K;
            pin.n_expert = NE_l;
            pin.n_embd = N;
            pin.n_ff = FF;
            pin.blob_bytes = (double) lay0.blob_bytes(l);
            pin.act_bytes = act_b;
            pin.link_bps.push_back(mpp->main_link_gbps * 1e9);
            pin.sm_hz.push_back(mpp->main_sm_hz > 0.0 ? mpp->main_sm_hz : 200e9);
            for (size_t p = 0; p < P; ++p) {
                pin.link_bps.push_back(mpp->cards[p].link_gbps * 1e9);
                pin.sm_hz.push_back(mpp->cards[p].sm_hz > 0.0 ? mpp->cards[p].sm_hz : 90e9);
            }
            const double pre_cycles = core::is_qsa_layer(g, l) ? 4.6e5 : 3.3e5;
            pin.main_lead_s = mpp->main_sm_hz > 0.0 ? (double) T * pre_cycles / mpp->main_sm_hz : 0.0;
            pin.peer_prestage_experts = kPeerLaunchExperts * kPeerStageBufs;
            pin.peer_fixed_rows.assign(P, 0);
            pin.can_reduce = can_red;
            pin.host_reduce_multi = P >= 2;
            pin.reduce_bf16 = true;

            for (int32_t e = 0; e < NE_l; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * NE_l + e] >= 0) {
                    pin.main_fixed_rows += each;
                    continue;
                }
                int hp = -1;
                for (size_t p = 0; p < P; ++p) {
                    if (mpp->cards[p].peer && mpp->cards[p].peer->has(l, e)) { hp = (int) p; break; }
                }
                if (hp >= 0) {
                    peer_owner[(size_t) l][(size_t) e] = (int8_t) hp;
                    home[(size_t) hp].push_back(e);
                    pin.peer_fixed_rows[(size_t) hp] += each;
                    continue;
                }
                if (lay0.native && m.src && m.src->pinned(l, e)) {
                    ram_ids.push_back(e);
                    ram_rows.push_back(each);
                } else {
                    pin.main_fixed_rows += each;
                    pin.main_fixed_bytes += (double) lay0.blob_size(l, e);
                }
            }
            if (!ram_ids.empty()) {
                pin.ram_rows = std::move(ram_rows);
                const MultiPeerPlanOut out = plan_multi_peer_layer(pin);
                for (size_t i = 0; i < ram_ids.size(); ++i) {
                    const int own = out.ram_owner[i];
                    if (own >= 0) {
                        peer_owner[(size_t) l][(size_t) ram_ids[i]] = (int8_t) own;
                        ram[(size_t) own].push_back(ram_ids[i]);
                    }
                }
            }
            for (size_t p = 0; p < P; ++p)
                peer_order[(size_t) l][p] = order_peer_experts(home[p], ram[p], (size_t) kPeerLaunchExperts * kPeerStageBufs,
                                                               (size_t) kPeerLaunchExperts);
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        if (m.tp_sync != nullptr) return true;   // tensor mode: every expert half stays in VRAM
        std::vector<Stager::Job> js;
        for (int64_t l = c_lb; l < c_le; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (!peer_owner.empty() && peer_owner[(size_t) l][(size_t) e] >= 0) continue;   // multi-GPU: computed on a peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_size(l, e)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = c_le; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            std::string issue_error;
            const auto flush_copy = [&] {
                const cudaError_t e = cudaStreamQuery(m.copy);
                if (e == cudaErrorNotReady || checked(e, "stream query", issue_error)) return true;
                copies.fail(issue_error);
                return false;
            };
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    if (!flush_copy()) return;
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const bool skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { return cudaEventQuery(m.used[m.used_of[sl]]) == cudaSuccess; },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        return route_snapshot.counts + (size_t) layer * g.n_expert;
                    });
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                if (!stage(sl, en, bytes, skip, issue_error)) {
                    copies.fail(issue_error);
                    return;
                }
                if (!skip && en.job < 0) ++iss_dma;
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if (((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) && !flush_copy()) return;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                copies.publish(idx + 1);
            }
        });
    }
    if (stream_all && mpp != nullptr && c_lb < c_le) prepare_peers(c_lb);
    return true;
}

}  // namespace basalt::prefill
