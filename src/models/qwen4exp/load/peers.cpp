// src/models/qwen4exp/load/peers.cpp - see peers.hpp.
#include "peers.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "engine_local.hpp"
#include "tier_balance.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::models::qwen4exp::engine_local {

void TierPeers::set_open(const Open& in) {
    in_ = in;
    // the experts the main card lacks, then the copies, dealt only from the room those leave: the main card's
    // experts, coldest first, which are the slots the elastic KV takes first.  Beside a main card that holds every
    // expert the peer holds copies alone
    deal_ = peer_deal_list(*in.profile, [&](int32_t l, int32_t e) { return in.main->slot_of(l, e) >= 0; }, in.copies);
}

bool TierPeers::peer_card(size_t card, int device, std::string& err) {
    while (more_.size() + 2 <= card) more_.push_back(std::make_unique<basalt::core::PeerExperts>());
    if (!tier(card).prepare(device, *in_.src, in_.n_layers, in_.n_expert, in_.n_embd, in_.n_ff, err)) return false;
    if (in_.peer_prompt) basalt::prefill::Prefill::prepare_peer_mmq(device);
    {   // the EXL3/STQ layers run the tier's v8 dispatch: each one registers its types, per-expert where the pack has them
        const auto& lay = basalt::kernels::cpu::expert_layout();
        auto is_exl3_or_stq = [](int t) {
            return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t);
        };
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            std::vector<int> gu_types, d_types;
            if (lay.has_per_expert(l)) {
                gu_types = lay.expert_gu_type[(size_t) l];
                d_types = lay.expert_d_type[(size_t) l];
            }
            bool layer_stq = is_exl3_or_stq(f.gu_type) || is_exl3_or_stq(f.d_type);
            if (!layer_stq)
                for (int t : gu_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (!layer_stq)
                for (int t : d_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (layer_stq && !tier(card).set_stq_layer(l, std::move(gu_types), std::move(d_types), err)) return false;
        }
    }
    if (link_gbps_.size() <= card) link_gbps_.resize(card + 1, 0.0);
    const basalt::core::OnDevice on(device);
    std::string bursts;
    link_gbps_[card] = basalt::core::probe_h2d_gbps(&bursts);
    basalt::log::info("basalt generate", "peer CUDA%d link %.1f GB/s (best of %s)", device, link_gbps_[card],
                      bursts.c_str());
    return true;
}

uint64_t TierPeers::peer_room(size_t card) const {
    const uint64_t free = tier(card).room(), keep = in_.keep ? in_.keep(card) : 0;
    return free > keep ? free - keep : 0;
}

basalt::model::PeerSpec TierPeers::peer_spec() const {
    basalt::model::PeerSpec s;
    s.deal = basalt::model::PeerDeal::Experts;
    for (const auto& pr : deal_.experts) s.unit.push_back(basalt::core::PeerExperts::slot_bytes(pr.first));
    s.reserve = in_.reserve;
    s.reserves = in_.reserves;
    s.link_gbps = link_gbps_;
    if (in_.stages) {
        s.stage_layers = (int) in_.n_layers;
        s.stage_lo = 2;   // the first two layers stay on the main card
    }
    return s;
}

bool TierPeers::peer_place(const basalt::model::PeerPlacement& p, std::string& err) {
    int64_t held = in_.main->slots();
    const size_t n = p.held.size();
    std::vector<int> eff_owner = p.owner;
    std::vector<int32_t> owner(deal_.own, -1);
    for (size_t j = 0; j < deal_.own && j < p.owner.size(); ++j)
        if (p.owner[j] >= 1 && (size_t) p.owner[j] < n) owner[j] = (int32_t) (p.owner[j] - 1);
    bool rebalanced = false;
    if (n >= 3 && in_.gpus != nullptr && in_.gpus->given.empty() && in_.gpus->cards.size() == n && deal_.own > 0) {
        std::vector<uint64_t> lbytes((size_t) in_.n_layers, 0);
        for (int64_t l = 0; l < in_.n_layers; ++l) lbytes[(size_t) l] = basalt::core::PeerExperts::slot_bytes(l);
        std::vector<uint64_t> proom(n - 1, 0);
        std::vector<double> pbw(n - 1, 0.0);
        for (size_t card = 1; card < n; ++card) {
            const uint64_t r = peer_room(card);
            proom[card - 1] = r > in_.reserve ? r - in_.reserve : 0;
            pbw[card - 1] = card_bandwidth_gbps(in_.gpus->cards[card].info.mem_gbps, in_.gpus->cards[card].device);
        }
        std::vector<std::pair<int32_t, int32_t>> own_list(deal_.experts.begin(), deal_.experts.begin() + (ptrdiff_t) deal_.own);
        rebalanced = balance_peer_cards(in_.n_layers, in_.n_expert, own_list, lbytes, proom, pbw, owner,
                                        in_.routed_k, in_.window_tokens);
        if (rebalanced) {
            for (size_t j = 0; j < deal_.own && j < eff_owner.size(); ++j)
                eff_owner[j] = owner[j] >= 0 ? (int) owner[j] + 1 : 0;
        }
    }
    for (size_t card = 1; card < n; ++card) {
        const PeerPick pick = peer_pick(deal_, eff_owner, (int) card);
        const int64_t copies = pick.copies;
        basalt::core::PeerExperts& t = tier(card);
        if (!t.fill(pick.experts, *in_.reads, err)) return false;
        in_.after->push_back([&t](std::string& e) { return t.verify_fill(e); });
        if (rebalanced) {
            uint64_t bytes = 0;
            for (const auto& pr : pick.experts) bytes += basalt::core::PeerExperts::slot_bytes(pr.first);
            peer_update_card(card, t.resident(), bytes);
        }
        held += t.resident() - copies;
        if (copies > 0)
            basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass), %lld of them "
                              "copies of the main card's coldest for the elastic KV to leave on a GPU", t.device(),
                              (long long) t.resident(), t.gib(), (long long) copies);
        else
            basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass)", t.device(),
                              (long long) t.resident(), t.gib());
    }
    basalt::log::info("basalt generate", "with the main card's %lld experts that is %lld of %lld on the GPUs",
                      (long long) in_.main->slots(), (long long) held, (long long) (in_.n_layers * in_.n_expert));
    return true;
}

std::string TierPeers::peer_main() const {
    char b[96];
    std::snprintf(b, sizeof b, "dense, KV, %lld experts (%.1f GiB)", (long long) in_.main->slots(), in_.main->gib());
    return b;
}

}  // namespace basalt::models::qwen4exp::engine_local
