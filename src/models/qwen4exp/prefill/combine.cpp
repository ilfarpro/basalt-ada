#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <vector>
#include <cassert>

namespace basalt::prefill {
using namespace detail;

namespace {

void join_all_quiet(MultiPeerPrefill* mpp, std::vector<uint8_t>& active, cudaStream_t cs) {
    if (!mpp) return;
    for (size_t p = 0; p < active.size() && p < mpp->cards.size(); ++p) {
        if (active[p]) {
            std::string jerr;
            (void) mpp->cards[p].share->join(cs, jerr);
            active[p] = 0;
        }
    }
}

}  // namespace

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        const bool ready = cpu_fut.get();
        if (!ready || cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows,
                                      (size_t) rows_cpu * N * sizeof(float), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            join_all_quiet(mpp, peer_active, m.cs);
            err = ready ? "prefill: cannot submit CPU expert results" : "prefill: reading CPU expert inputs failed";
            return false;
        }
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (mpp) {
        bool ok = true;
        std::vector<size_t> red_peers;
        for (size_t p = 0; p < peer_active.size() && p < mpp->cards.size(); ++p) {
            if (!peer_active[p]) continue;
            if (!mpp->cards[p].share->join(m.cs, err)) {
                ok = false;
                break;
            }
            if (p < peer_reduced.size() && peer_reduced[p]) red_peers.push_back(p);
        }
        if (!ok) {
            join_all_quiet(mpp, peer_active, m.cs);
            return false;
        }
        if (!red_peers.empty()) {
            // Pipelined host reduction & upload: wait per slice across reduced peers, sum into the first peer's BF16
            // host_acc in FP32 with AVX2 threads when 2+ peers reduce, and upload each finished slice to CUDA0's tail.
            const core::OnDevice om(mpp->main_dev);
            cudaStreamWaitEvent(mpp->s_upload, mpp->ev_x, 0);
            const int n_slices = (int) ((T + kPeerReduceSlice - 1) / kPeerReduceSlice);
            std::vector<const uint16_t*> srcs(red_peers.size() > 1 ? red_peers.size() - 1 : 0);
            for (int s = 0; s < n_slices; ++s) {
                const int64_t t0 = (int64_t) s * kPeerReduceSlice;
                const int64_t nt = std::min<int64_t>(kPeerReduceSlice, T - t0);
                const size_t nf = (size_t) nt * (size_t) N;
                for (size_t i = 0; i < red_peers.size(); ++i)
                    cudaEventSynchronize(mpp->cards[red_peers[i]].slice_ev[(size_t) s]);
                uint16_t* dst_h = mpp->cards[red_peers[0]].host_acc_bf16 + (size_t) t0 * (size_t) N;
                if (red_peers.size() >= 2) {
                    for (size_t i = 1; i < red_peers.size(); ++i)
                        srcs[i - 1] = mpp->cards[red_peers[i]].host_acc_bf16 + (size_t) t0 * (size_t) N;
                    mpp->reducer->reduce_slice_bf16(dst_h, srcs.data(), (int) srcs.size(), nf);
                }
                kernels::copy_from_mapped(reinterpret_cast<float*>(peer_acc_bf16 + (size_t) t0 * (size_t) N),
                                          reinterpret_cast<const float*>(dst_h), (int64_t) (nf / 2), mpp->s_upload);
                (void) cudaStreamQuery(mpp->s_upload);
            }
            cudaEventRecord(mpp->ev_upload_done, mpp->s_upload);
            cudaStreamWaitEvent(m.cs, mpp->ev_upload_done, 0);
        }
        std::fill(peer_active.begin(), peer_active.end(), 0);
    }
    if (!(l == 0 && ple_on) && !copy_ahead(l + 1)) return false;   // layer 1's upload of its PLE rows goes first
    const bool d16 = fp4_fused_l && fp4::tma_fits((int) N, (int) FF);   // the TMA down product's BF16 slot rows
    if (m.tp_sync != nullptr) {
        // TP=2: this rank's half in FP32, combined by the layer's all-reduce as it sends (slice by slice when it slices)
        m.tp_comb.Dm = d16 ? nullptr : m.Dm;
        m.tp_comb.Dm16 = d16 ? reinterpret_cast<const uint16_t*>(m.Dm) : nullptr;
        m.tp_comb.k = (int) K;
    } else if (d16) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs, peer_acc_bf16);
    }
    return true;
}

}  // namespace basalt::prefill
