#include "experts.hpp"
#include "peer_plan.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::moe(int64_t l, const core::LayerView& v) {
    if (g.dense()) {
        // ======================= a dense model's feed-forward =======================
        const core::WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                              *wd = need(v, "ffn_down.weight", err);
        if (!wg || !wu || !wd) return false;
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"ffn_gate.weight", wg, m.sgate}, {"ffn_up.weight", wu, m.sup}},
                        err, i8::Epilogue::StoreBF16))
            return false;
        using basalt::models::qwen4exp::Proj;
        adapt(l, {{Proj::Gate, m.sgate, g.n_ff}, {Proj::Up, m.sup, g.n_ff}}, m.mixed_h);
        if (!g.native_dense) swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, g.n_ff);
        if (g.native_dense || adapted(l, Proj::Down))   // the FP16 rows of the product: native GGUF blocks', an adapter's
            swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, g.n_ff, m.cs);
        if (!dense_proj(m.gemm, g.native_dense, v, g.native_dense ? m.sgate : nullptr, T, {{"ffn_down.weight", wd, m.bo}}, err,
                        i8::Epilogue::StoreBF16))
            return false;
        adapt(l, {{Proj::Down, m.bo, N}}, m.sgate);
        return true;
    }
    // ======================= MoE =======================
    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                          *wsu = need(v, "ffn_up_shexp.weight", err),
                          *wsd = need(v, "ffn_down_shexp.weight", err);
    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
    // the router and the shared expert's scalar gate read the same rows: one launch when both are resident BF16
    const bool gate_with_router = wr->i8 == nullptr && wr->kind == core::WeightKind::Bf16InF32 && wr->data &&
                                  wgi->kind == core::WeightKind::Bf16InF32 && wgi->data && wr->ne0 == wgi->ne0;
    if (gate_with_router) {
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wr->data, m.logits, wr->ne1 > 0 ? wr->ne1 : 1, 0},
                                       {(const uint16_t*) wgi->data, m.sg, 1, 1}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wr->ne0);
    } else if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) {
        return false;
    }
    peer_bcast_started = false;
    route(m.logits, m.ids, m.w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
    if (m.hist_on) route_count(m.ids, T * K, m.hist + l * m.g->n_expert, (int) m.g->n_expert, m.cs);
    if (!publish_route(l)) return false;
    if (!start_peer_bcast(l)) return false;
    if (ahead_n > 0 && l + 1 < c_le && needs_route_guess(m.host_res, l + 1, g.n_expert)) {
        const core::LayerView vn(*m.wt, l + 1);
        const core::WeightRef* wrn = vn.get("ffn_gate_inp.weight");
        std::string e2;
        if (wrn != nullptr && bf16_proj(m.gemm, wrn, m.mixed_bf, m.logits, T, vn.name("ffn_gate_inp.weight"), e2)) {
            route(m.logits, m.guess_ids, m.guess_w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
            copy_i32(m.guess_host_dev, m.guess_ids, T * K, m.cs);
            guess_for = l + 1;
        }
    }
    if (!shared_expert(v, wgi, wsg, wsu, wsd, gate_with_router)) return false;
    Experts experts(*this, l);
    return experts.execute();
}

bool Prefill::Run::Chunk::Experts::Group::group() {
    // group the (token, k) pairs by expert on the host
    // (the sync below also orders this layer's writes of slot/src/bounds after the previous
    // layer's kernels that read them)
    if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
    else if (cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
        err = "prefill: cannot read expert IDs";
        return false;
    }
    // Widen before the routing sync so both the CPU copy and the GPU products see the same FP32 rows.
    if (cpu_maybe) m.mixed32(T, m.cs);
    // a stall here is the GPU (this layer's attention and router, or the previous layer's
    // work), not the host: the watchdog's report says so (only its text changes)
    core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                      l, p0);
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = "prefill: waiting for expert routing failed";
        return false;
    }
    core::progress_at("reading the prompt (batched): layer", l, p0);
    if (guess_for == l + 1) {   // the guessed rows per expert of the next layer
        m.guess_rows.assign((size_t) m.g->n_expert, 0);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = m.guess_host[(size_t) i];
            if (e >= 0 && e < (int32_t) m.g->n_expert) ++m.guess_rows[(size_t) e];
        }
        m.guess_layer = l + 1;
    }
    std::fill(m.cnt.begin(), m.cnt.end(), 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
        ++m.cnt[(size_t) e];
    }
    // multi-GPU: assign experts to peers (from the chunk-wide plan on stream_all, or planned here on routed-only chunks)
    if (mpp && pre_mmq && !fused_l && !fp4_l && !mx8_l) {
        const size_t P = mpp->cards.size();
        const int64_t NE_l = m.g->n_expert;
        owner_peer.assign((size_t) NE_l, -1);
        rows_peer.assign(P, 0);
        peer_off.assign(P, 0);
        order_peer.assign(P, {});
        peer_active.assign(P, 0);
        peer_reduced.assign(P, 0);
        if (stream_all && !chunk.peer_owner.empty()) {
            owner_peer = chunk.peer_owner[(size_t) l];
            order_peer = chunk.peer_order[(size_t) l];
            for (int32_t e = 0; e < NE_l; ++e) {
                const int8_t op = owner_peer[(size_t) e];
                if (op >= 0) rows_peer[(size_t) op] += m.cnt[(size_t) e];
            }
        } else {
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
            pin.blob_bytes = (double) lay.blob_bytes(l);
            pin.act_bytes = (double) mmq::q8_bytes(T, N);
            pin.link_bps.push_back(mpp->main_link_gbps * 1e9);
            pin.sm_hz.push_back(mpp->main_sm_hz > 0.0 ? mpp->main_sm_hz : 200e9);
            for (size_t p = 0; p < P; ++p) {
                pin.link_bps.push_back(mpp->cards[p].link_gbps * 1e9);
                pin.sm_hz.push_back(mpp->cards[p].sm_hz > 0.0 ? mpp->cards[p].sm_hz : 90e9);
            }
            pin.main_lead_s = 0.0;
            pin.peer_prestage_experts = 0;
            pin.peer_fixed_rows.assign(P, 0);
            pin.can_reduce.assign(P, 0);
            for (size_t p = 0; p < P; ++p) pin.can_reduce[p] = mpp->cards[p].share->can_reduce((int) T) ? 1 : 0;
            pin.host_reduce_multi = P >= 2;
            pin.reduce_bf16 = true;

            for (int32_t e = 0; e < NE_l; ++e) {
                const int32_t c = m.cnt[(size_t) e];
                if (c == 0) continue;
                if (m.host_res && m.cache && m.host_res[(size_t) l * NE_l + e] >= 0) {
                    pin.main_fixed_rows += c;
                    continue;
                }
                int hp = -1;
                for (size_t p = 0; p < P; ++p) {
                    if (mpp->cards[p].peer && mpp->cards[p].peer->has(l, e) &&
                        rows_peer[p] + c <= mpp->cap_rows) {
                        hp = (int) p;
                        break;
                    }
                }
                if (hp >= 0) {
                    owner_peer[(size_t) e] = (int8_t) hp;
                    rows_peer[(size_t) hp] += c;
                    home[(size_t) hp].push_back(e);
                    pin.peer_fixed_rows[(size_t) hp] += c;
                    continue;
                }
                if (lay.native && m.src && m.src->pinned(l, e)) {
                    ram_ids.push_back(e);
                    ram_rows.push_back(c);
                } else {
                    pin.main_fixed_rows += c;
                    pin.main_fixed_bytes += (double) lay.blob_size(l, e);
                }
            }
            if (!ram_ids.empty()) {
                pin.ram_rows = std::move(ram_rows);
                const MultiPeerPlanOut out = plan_multi_peer_layer(pin);
                for (size_t i = 0; i < ram_ids.size(); ++i) {
                    const int own = out.ram_owner[i];
                    if (own >= 0) {
                        const int32_t e = ram_ids[i];
                        const int32_t c = m.cnt[(size_t) e];
                        if (rows_peer[(size_t) own] + c <= mpp->cap_rows) {
                            owner_peer[(size_t) e] = (int8_t) own;
                            rows_peer[(size_t) own] += c;
                            ram[(size_t) own].push_back(e);
                        }
                    }
                }
            }
            for (size_t p = 0; p < P; ++p)
                order_peer[p] = order_peer_experts(home[p], ram[p], 0, (size_t) kPeerLaunchExperts);
        }
        int64_t total_peer_rows = 0;
        for (size_t p = 0; p < P; ++p) {
            total_peer_rows += rows_peer[p];
            if (rows_peer[p] > T && mpp->cards[p].share->can_reduce((int) T)) {
                peer_reduced[p] = 1;
                ++n_reduced_peers;
            }
        }
        rows_local = T * K - total_peer_rows;
    }
    cpu_select();
    int64_t rows_unreduced = 0;
    {
        int32_t r = 0;
        for (int32_t e = 0; e < m.g->n_expert; ++e)
            if ((owner_peer.empty() || owner_peer[(size_t) e] < 0) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
        // Unreduced peers' rows: each peer's contiguous block lands directly in Dm at peer_off[p].
        for (size_t p = 0; p < order_peer.size(); ++p) {
            if (peer_reduced[p]) continue;
            peer_off[p] = r;
            for (int32_t e : order_peer[p]) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
            rows_unreduced += (int64_t) r - peer_off[p];
        }
        // Reduced peers' rows: used only to index src_h / pair_host on the host; device Dm tail holds the single [T, N] sum.
        for (size_t p = 0; p < order_peer.size(); ++p) {
            if (!peer_reduced[p]) continue;
            peer_off[p] = r;
            for (int32_t e : order_peer[p]) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
        }
        for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
            if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        m.off[(size_t) m.g->n_expert] = r;
    }
    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        const int32_t p = fill[(size_t) e]++;
        slot_h[(size_t) i] = p;
        src_h[(size_t) p] = (int32_t) (i / K);
        m.pair_host[(size_t) p] = (int32_t) i;
    }
    if (n_reduced_peers > 0) {
        peer_acc_bf16 = reinterpret_cast<uint16_t*>(m.Dm + (size_t) (rows_local + rows_unreduced) * (size_t) N);
        for (int64_t i = 0; i < T * K; ++i) {
            const int8_t op = owner_peer[(size_t) ids_h[(size_t) i]];
            if (op >= 0 && peer_reduced[(size_t) op]) slot_h[(size_t) i] = -1;
        }
    }
    if (grp_mapped) {
        copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
        copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
    } else {
        const size_t bytes = (size_t) T * K * sizeof(int32_t);
        if (cudaMemcpyAsync(m.slot_dev, slot_h, bytes, cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
            cudaMemcpyAsync(m.src_dev, src_h, bytes, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: cannot submit expert row indexes";
            return false;
        }
    }
    // the local experts, in id order: resident ones from VRAM, the others through the staging ring
    for (int32_t e = 0; e < m.g->n_expert; ++e)
        if (m.cnt[(size_t) e] > 0 && (owner_peer.empty() || owner_peer[(size_t) e] < 0) &&
            (on_cpu.empty() || !on_cpu[(size_t) e]))
            order.push_back(e);
    // CPU share: the pool runs the CPU's experts while this thread stages and runs the GPU's; their
    return true;
}

}  // namespace basalt::prefill
