// src/models/qwen4exp/prefill/peer_plan.hpp - which card computes which pinned-RAM expert of a prompt layer, with every
// second card (tier peer) taking a share beside the main card.
//
// Pure arithmetic (no CUDA): the main card's link carries the experts it computes itself and the one reduced sum each
// layer returns; a second card's link carries the layer's activations once, the experts it reads from RAM, and its rows (or
// its reduced sum) back.  The cards work at once, so the layer takes the longest of their times.  The planner deals the
// RAM experts one at a time to the card that leaves the shortest layer (ties to the main card, then the lowest peer).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "basalt/prefill/peer_share.hpp"   // kMmqMacsPerSmCycle

namespace basalt::prefill {

struct MultiPeerPlanIn {
    int n_peers = 0;
    int64_t T = 0, K = 10, n_expert = 512, n_embd = 2560, n_ff = 640;
    double blob_bytes = 0.0;            ///< one expert's bytes over a link
    double act_bytes = 0.0;             ///< the layer's q8_1 activations over a second card's link
    std::vector<double> link_bps;       ///< [0] the main card's host-to-device bytes/s, [1 + p] peer p's
    std::vector<double> sm_hz;          ///< [0] main, [1 + p] peer p: SMs x clock
    double main_lead_s = 0.0;           ///< the main card's link reads ahead this long before the layer's routing is known
    int peer_prestage_experts = 12;     ///< RAM experts a peer has staged before the layer starts (needs main_lead_s > 0)
    int64_t main_fixed_rows = 0;        ///< rows the main card computes anyway (its own resident experts)
    double main_fixed_bytes = 0.0;      ///< bytes its link carries anyway
    std::vector<int64_t> peer_fixed_rows;   ///< [p] rows of peer p's own experts
    std::vector<int64_t> ram_rows;      ///< one entry per pinned-RAM expert that may go to a second card
    std::vector<uint8_t> can_reduce;    ///< [p] peer p has room for the reduction accumulator
    bool host_reduce_multi = true;      ///< several reduced sums are added on the host: the main card takes one back
    bool reduce_bf16 = false;           ///< peer returns its reduced sum in BF16 (2 B/elem instead of 4 B/elem)
};

struct MultiPeerPlanOut {
    std::vector<int> ram_owner;         ///< per ram_rows entry: -1 the main card, else the peer index
    std::vector<uint8_t> peer_enabled;  ///< [p] the peer computes anything this layer
    double est_seconds = 0.0;           ///< the layer's estimated time
};

namespace detail_plan {

struct State {
    int64_t main_rows = 0;
    int main_k = 0;
    std::vector<int64_t> p_rows;
    std::vector<int> p_k;
};

struct Times {
    double main = 0.0;
    std::vector<double> peer;
    double makespan = 0.0;
};

inline Times times_of(const MultiPeerPlanIn& in, const State& s) {
    const int P = in.n_peers;
    Times t;
    t.peer.assign((size_t) P, 0.0);
    const double macs = 3.0 * (double) in.n_embd * (double) in.n_ff;
    auto rate = [&](int c) { return in.sm_hz[(size_t) c] * kMmqMacsPerSmCycle / macs; };
    const double acc_bytes = (double) in.T * (double) in.n_embd * (in.reduce_bf16 ? 2.0 : 4.0);
    int n_active = 0, n_reduced = 0;
    double raw_back = 0.0;   // the rows of the peers that do not reduce, back over the main card's link
    for (int p = 0; p < P; ++p) {
        if (s.p_rows[(size_t) p] <= 0) continue;
        ++n_active;
        const bool red = in.can_reduce[(size_t) p] != 0 && s.p_rows[(size_t) p] > in.T;
        if (red) ++n_reduced;
        else raw_back += (double) s.p_rows[(size_t) p] * (double) in.n_embd * 4.0;
    }
    const double t_bcast = n_active > 0 ? in.act_bytes / in.link_bps[0] : 0.0;
    for (int p = 0; p < P; ++p) {
        const int64_t rows = s.p_rows[(size_t) p];
        if (rows <= 0) continue;
        const bool red = in.can_reduce[(size_t) p] != 0 && rows > in.T;
        const double ret = red ? acc_bytes : (double) rows * (double) in.n_embd * 4.0;
        const double t_act_h2d = in.act_bytes / in.link_bps[(size_t) p + 1];
        const double pre_t = in.main_lead_s > 0.0
            ? std::min((double) std::min(s.p_k[(size_t) p], in.peer_prestage_experts) * in.blob_bytes / in.link_bps[(size_t) p + 1],
                       in.main_lead_s)
            : 0.0;
        const double ram_h2d_t = std::max(0.0, (double) s.p_k[(size_t) p] * in.blob_bytes / in.link_bps[(size_t) p + 1] - pre_t);
        const double body = t_act_h2d + std::max(ram_h2d_t, (double) rows / rate(p + 1));
        t.peer[(size_t) p] = t_bcast + body + ret / in.link_bps[(size_t) p + 1];
    }
    double back = raw_back;
    if (n_reduced > 0) back += in.host_reduce_multi ? acc_bytes : (double) n_reduced * acc_bytes;
    const double m_ram_t = (in.main_fixed_bytes + (double) s.main_k * in.blob_bytes) / in.link_bps[0];
    const double m_ret_t = back / (0.55 * in.link_bps[0]);
    t.main = std::max(std::max(0.0, m_ram_t + m_ret_t - in.main_lead_s), (double) s.main_rows / rate(0));
    if (n_reduced >= 2 && in.host_reduce_multi) t.main += in.reduce_bf16 ? 0.0008 : 0.0016;   // the last slice's host sum and upload
    t.makespan = t.main;
    for (double v : t.peer) t.makespan = std::max(t.makespan, v);
    return t;
}

// Deals the RAM experts greedily; `allowed[p]` false keeps peer p out.
inline MultiPeerPlanOut deal(const MultiPeerPlanIn& in, const std::vector<uint8_t>& allowed) {
    const int P = in.n_peers;
    State s;
    s.main_rows = in.main_fixed_rows;
    s.p_rows = in.peer_fixed_rows;
    s.p_k.assign((size_t) P, 0);
    MultiPeerPlanOut out;
    out.ram_owner.assign(in.ram_rows.size(), -1);
    for (size_t i = 0; i < in.ram_rows.size(); ++i) {
        const int64_t r = in.ram_rows[i];
        int best = -1;
        bool have = false;
        double best_span = 0.0, best_own = 0.0;
        for (int c = -1; c < P; ++c) {
            if (c >= 0 && !allowed[(size_t) c]) continue;
            State n = s;
            if (c < 0) { n.main_rows += r; ++n.main_k; }
            else { n.p_rows[(size_t) c] += r; ++n.p_k[(size_t) c]; }
            const Times t = times_of(in, n);
            const double own = c < 0 ? t.main : t.peer[(size_t) c];
            const bool better = !have || t.makespan < best_span - 1e-12 ||
                                (t.makespan <= best_span + 1e-12 && own < best_own - 1e-12);
            if (better) {
                have = true;
                best = c;
                best_span = t.makespan;
                best_own = own;
            }
        }
        out.ram_owner[i] = best;
        if (best < 0) { s.main_rows += r; ++s.main_k; }
        else { s.p_rows[(size_t) best] += r; ++s.p_k[(size_t) best]; }
    }
    const Times t = times_of(in, s);
    out.est_seconds = t.makespan;
    out.peer_enabled.assign((size_t) P, 0);
    for (int p = 0; p < P; ++p) out.peer_enabled[(size_t) p] = s.p_rows[(size_t) p] > 0 ? 1 : 0;
    return out;
}

}  // namespace detail_plan

/// The cards that compute each pinned-RAM expert of one layer.  Two plans are priced: every peer may take experts, and only
/// the peers that already compute rows of their own (a peer with nothing of its own must also pay the activations' trip,
/// which a small layer does not earn back); the shorter wins.
inline MultiPeerPlanOut plan_multi_peer_layer(const MultiPeerPlanIn& in) {
    const int P = in.n_peers;
    MultiPeerPlanIn c = in;
    c.peer_fixed_rows.resize((size_t) P, 0);
    c.can_reduce.resize((size_t) P, 0);
    MultiPeerPlanOut none;
    none.ram_owner.assign(in.ram_rows.size(), -1);
    none.peer_enabled.assign((size_t) P, 0);
    if (P < 0 || c.link_bps.size() < (size_t) P + 1 || c.sm_hz.size() < (size_t) P + 1 || c.T <= 0) return none;
    for (double v : c.link_bps) if (v <= 0.0) return none;
    for (double v : c.sm_hz) if (v <= 0.0) return none;
    const std::vector<uint8_t> all(static_cast<size_t>(P), 1);
    std::vector<uint8_t> own(static_cast<size_t>(P), 0);
    for (int p = 0; p < P; ++p) own[(size_t) p] = c.peer_fixed_rows[(size_t) p] > 0 ? 1 : 0;
    // the main card alone, for the comparison
    const std::vector<uint8_t> nobody(static_cast<size_t>(P), 0);
    MultiPeerPlanOut best = detail_plan::deal(c, nobody);
    for (const std::vector<uint8_t>* allowed : {(const std::vector<uint8_t>*) &own, (const std::vector<uint8_t>*) &all}) {
        MultiPeerPlanOut o = detail_plan::deal(c, *allowed);
        if (o.est_seconds < best.est_seconds - 1e-12) best = std::move(o);
    }
    return best;
}

/// The order a peer's experts are handed to PeerShare in (`prepare` stages the first of them before the layer's routing is
/// known): up to `prestage_cap` RAM experts lead, so their host-to-device copies hide behind the layer's attention, and the
/// rest of the RAM experts interleave evenly among the peer's own (copy-free) experts, in contiguous blocks of up to
/// `group_size` experts so pure-RAM groups do pure DMA H2D and pure-home groups batch into `gather_native_group`.
inline std::vector<int32_t> order_peer_experts(const std::vector<int32_t>& home, const std::vector<int32_t>& ram,
                                               size_t prestage_cap, size_t group_size = 1) {
    std::vector<int32_t> out;
    out.reserve(home.size() + ram.size());
    const size_t lead = std::min(ram.size(), prestage_cap);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead, nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (std::ptrdiff_t) lead, ram.end());
    } else {
        const size_t gs = std::max<size_t>(1, group_size);
        const size_t r_blks = (rem_ram + gs - 1) / gs;
        const size_t h_blks = (nh + gs - 1) / gs;
        size_t ri = 0, hi = 0, rb = 0, hb = 0;
        while (ri < rem_ram || hi < nh) {
            if (hi == nh || (ri < rem_ram && (rb + 1) * h_blks <= (hb + 1) * r_blks)) {
                const size_t take = std::min(gs, rem_ram - ri);
                for (size_t k = 0; k < take; ++k) out.push_back(ram[lead + ri + k]);
                ri += take;
                ++rb;
            } else {
                const size_t take = std::min(gs, nh - hi);
                for (size_t k = 0; k < take; ++k) out.push_back(home[hi + k]);
                hi += take;
                ++hb;
            }
        }
    }
    return out;
}

}  // namespace basalt::prefill
