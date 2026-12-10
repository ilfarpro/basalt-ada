// src/models/qwen4exp/load/peers.cpp - see peers.hpp.
#include "peers.hpp"

#include "basalt/log.hpp"
#include "engine_local.hpp"
#include "tier_balance.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::models::qwen4exp::engine_local {

void TierPeers::set_open(const Open& in) {
    in_ = in;
    outside_.clear();
    for (const auto& pr : *in.profile)
        if (in.main->slot_of(pr.first, pr.second) < 0) outside_.push_back(pr);
}

bool TierPeers::peer_card(size_t card, int device, std::string& err) {
    while (more_.size() + 2 <= card) more_.push_back(std::make_unique<basalt::core::PeerExperts>());
    return tier(card).prepare(device, *in_.src, in_.n_layers, in_.n_expert, in_.n_embd, in_.n_ff, err);
}

uint64_t TierPeers::peer_room(size_t card) const {
    const uint64_t free = tier(card).room(), keep = in_.keep ? in_.keep(card) : 0;
    return free > keep ? free - keep : 0;
}

basalt::model::PeerSpec TierPeers::peer_spec() const {
    basalt::model::PeerSpec s;
    s.deal = basalt::model::PeerDeal::Experts;
    for (const auto& pr : outside_) s.unit.push_back(basalt::core::PeerExperts::slot_bytes(pr.first));
    s.reserve = in_.reserve;
    if (in_.stages) {
        s.stage_layers = (int) in_.n_layers;
        s.stage_lo = 2;   // the first two layers stay on the main card
    }
    return s;
}

bool TierPeers::peer_place(const basalt::model::PeerPlacement& p, std::string& err) {
    int64_t held = in_.main->slots();
    const size_t n = p.held.size();
    std::vector<int32_t> owner(outside_.size(), -1);
    for (size_t j = 0; j < outside_.size() && j < p.owner.size(); ++j)
        if (p.owner[j] >= 1 && (size_t) p.owner[j] < n) owner[j] = (int32_t) (p.owner[j] - 1);
    bool rebalanced = false;
    if (n >= 3 && in_.gpus != nullptr && in_.gpus->given.empty() && in_.gpus->cards.size() == n) {
        std::vector<uint64_t> lbytes((size_t) in_.n_layers, 0);
        for (int64_t l = 0; l < in_.n_layers; ++l) lbytes[(size_t) l] = basalt::core::PeerExperts::slot_bytes(l);
        std::vector<uint64_t> proom(n - 1, 0);
        std::vector<double> pbw(n - 1, 0.0);
        for (size_t card = 1; card < n; ++card) {
            const uint64_t r = peer_room(card);
            proom[card - 1] = r > in_.reserve ? r - in_.reserve : 0;
            pbw[card - 1] = card_bandwidth_gbps(in_.gpus->cards[card].info.mem_gbps, in_.gpus->cards[card].device);
        }
        rebalanced = balance_peer_cards(in_.n_layers, in_.n_expert, outside_, lbytes, proom, pbw, owner,
                                        in_.routed_k, in_.window_tokens);
    }
    for (size_t card = 1; card < n; ++card) {
        std::vector<std::pair<int32_t, int32_t>> pick;
        uint64_t bytes = 0;
        for (size_t j = 0; j < outside_.size(); ++j)
            if (owner[j] == (int32_t) (card - 1)) {
                pick.push_back(outside_[j]);
                bytes += basalt::core::PeerExperts::slot_bytes(outside_[j].first);
            }
        basalt::core::PeerExperts& t = tier(card);
        if (!t.fill(pick, *in_.reads, err)) return false;
        in_.after->push_back([&t](std::string& e) { return t.verify_fill(e); });
        if (rebalanced) peer_update_card(card, t.resident(), bytes);
        held += t.resident();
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
