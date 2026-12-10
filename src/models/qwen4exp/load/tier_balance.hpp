// src/models/qwen4exp/load/tier_balance.hpp - hardware-agnostic per-layer multi-GPU expert tier balancing.
//
// Global profile-order fill concentrates peaked layers on the main GPU and starves flat-routing layers onto slower
// peer GPUs. Every layer synchronizes across all cards at its combine barrier, so decode time is the sum of per-layer
// bottleneck times max_c(expected_bytes(l, c) / bw(c)). Given each card's usable VRAM room and memory bandwidth, this
// header reassigns the exact baseline GPU-resident expert set across cards 0..C-1 to minimize that sum without losing
// GPU coverage or exceeding any card's VRAM budget.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::engine_local {

struct TierBalanceInput {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::span<const std::pair<int32_t, int32_t>> profile;   ///< ranked (layer, expert) pairs, hottest first
    std::span<const uint64_t> layer_slot_bytes;             ///< aligned slot bytes per layer [n_layers]
    std::span<const uint64_t> card_room;                    ///< usable expert VRAM bytes per card [C], 0 = main
    std::span<const double> card_bw;                        ///< memory bandwidth per card [C]; <= 0 falls back to equal
    bool preserve_main_count = false;                       ///< keep card 0's expert count >= baseline (explicit cache size)
    int32_t routed_k = 10;                                  ///< experts routed per token (for window reuse estimate)
    double window_tokens = 1.0;                             ///< nominal decode window width (>= 1.0)
};

struct TierBalanceResult {
    bool applied = false;
    std::vector<int32_t> owner;                             ///< per profile entry: card 0..C-1, or -1 (CPU/SSD)
    std::vector<std::pair<int32_t, int32_t>> ordered;       ///< reordered profile: main, then peers, then CPU (each hottest first)
    std::vector<int64_t> card_count;                        ///< experts assigned to each card
    std::vector<uint64_t> card_bytes;                       ///< aligned bytes assigned to each card
    double baseline_cost = 0.0;                             ///< sum_l max_c (expected_bytes(l, c) / bw_norm(c)) before
    double balanced_cost = 0.0;                             ///< sum_l max_c (expected_bytes(l, c) / bw_norm(c)) after
};

namespace tier_balance_detail {

inline uint64_t align_slot_bytes(uint64_t bytes) {
    return (bytes + 255u) / 256u * 256u;
}

inline std::vector<double> normalize_bw(std::span<const double> raw_bw, size_t n_cards) {
    bool all_pos = raw_bw.size() >= n_cards;
    double sum = 0.0;
    for (size_t c = 0; all_pos && c < n_cards; ++c) {
        if (!(raw_bw[c] > 0.0) || !std::isfinite(raw_bw[c])) all_pos = false;
        else sum += raw_bw[c];
    }
    std::vector<double> bw(n_cards, 1.0 / (double) n_cards);
    if (all_pos && sum > 0.0) {
        for (size_t c = 0; c < n_cards; ++c) bw[c] = raw_bw[c] / sum;
    }
    return bw;
}

// Simulates the baseline greedy placement: card 0 takes the hottest prefix fitting card_room[0], and peers 1..C-1
// take the remaining hottest pairs via free-room-share round-robin (matching deal_experts).
inline void baseline_assign(const TierBalanceInput& in, const std::vector<uint64_t>& blob,
                            std::vector<int32_t>& owner, std::vector<uint64_t>& used) {
    const size_t n = in.profile.size();
    const size_t C = in.card_room.size();
    owner.assign(n, -1);
    used.assign(C, 0);
    size_t idx = 0;
    while (idx < n) {
        const int32_t l = in.profile[idx].first;
        if (l < 0 || l >= in.n_layers) { ++idx; continue; }
        const uint64_t b = blob[(size_t) l];
        if (b == 0 || used[0] + b > in.card_room[0]) break;
        owner[idx] = 0;
        used[0] += b;
        ++idx;
    }
    if (C < 2) return;
    double peer_room_sum = 0.0;
    for (size_t c = 1; c < C; ++c) peer_room_sum += (double) in.card_room[c];
    std::vector<double> share(C, 0.0);
    for (size_t c = 1; c < C; ++c)
        share[c] = peer_room_sum > 0.0 ? (double) in.card_room[c] / peer_room_sum : 1.0 / (double) (C - 1);
    std::vector<uint8_t> open(C, 1);
    open[0] = 0;
    std::vector<int64_t> taken(C, 0);
    for (; idx < n; ++idx) {
        const int32_t l = in.profile[idx].first;
        if (l < 0 || l >= in.n_layers) continue;
        const uint64_t b = blob[(size_t) l];
        if (b == 0) continue;
        for (;;) {
            int best = -1;
            double best_load = 0.0;
            for (size_t c = 1; c < C; ++c) {
                if (!open[c]) continue;
                const double s = share[c] > 0.0 ? share[c] : 1.0 / (double) (C - 1);
                const double load = (double) taken[c] / s;
                if (best < 0 || load < best_load) {
                    best = (int) c;
                    best_load = load;
                }
            }
            if (best < 0) return;
            const size_t bc = (size_t) best;
            if (used[bc] + b > in.card_room[bc]) {
                open[bc] = 0;
                continue;
            }
            owner[idx] = best;
            used[bc] += b;
            ++taken[bc];
            break;
        }
    }
}

// Smooth monotone proxy weights from global profile rank, normalized per layer so every layer has total routing
// probability 1.0 (every token routes the same number of experts per layer). When window_tokens > 1, converts
// per-expert routing probability to expected distinct blob loads per window 1 - (1 - q)^T.
inline std::vector<double> rank_weights(const TierBalanceInput& in) {
    constexpr double kDecay = 6.0;
    const size_t n = in.profile.size();
    const size_t L = (size_t) in.n_layers;
    std::vector<double> raw(n, 0.0);
    std::vector<double> lsum(L, 0.0);
    const double inv_n = n > 0 ? 1.0 / (double) n : 1.0;
    for (size_t r = 0; r < n; ++r) {
        const int32_t l = in.profile[r].first;
        if (l < 0 || l >= in.n_layers) continue;
        const double w = std::exp(-kDecay * (double) r * inv_n);
        raw[r] = w;
        lsum[(size_t) l] += w;
    }
    const double T = std::max(1.0, in.window_tokens);
    const double K = (double) std::max<int32_t>(1, in.routed_k);
    std::vector<double> weight(n, 0.0);
    for (size_t r = 0; r < n; ++r) {
        const int32_t l = in.profile[r].first;
        if (l < 0 || l >= in.n_layers) continue;
        const double s = lsum[(size_t) l];
        if (s <= 0.0) continue;
        const double p = raw[r] / s;
        if (T <= 1.01) {
            weight[r] = p;
        } else {
            const double q = std::min(1.0, K * p);
            weight[r] = q >= 1.0 ? 1.0 : 1.0 - std::pow(1.0 - q, T);
        }
    }
    return weight;
}

inline void insert_sorted_by_weight(std::vector<size_t>& list, size_t idx, const std::vector<double>& weight) {
    const auto it = std::lower_bound(list.begin(), list.end(), idx, [&](size_t a, size_t b) {
        if (weight[a] != weight[b]) return weight[a] < weight[b];
        return a > b;   // colder rank first on weight ties
    });
    list.insert(it, idx);
}

// Core refinement over an arbitrary feasible initial assignment `owner` (values in {-1, 0..C-1}) and byte totals `used`.
// Only reassigns entries with owner[i] >= 0, preserving the exact GPU-resident expert set and card_room caps.
inline void refine_assignment(size_t L, size_t C, const std::span<const std::pair<int32_t, int32_t>>& profile,
                              const std::vector<uint64_t>& blob, std::span<const uint64_t> card_room,
                              const std::vector<double>& bw, const std::vector<double>& weight,
                              bool preserve_main_count, int64_t min_main_count,
                              std::vector<int32_t>& owner, std::vector<uint64_t>& used,
                              double& cost_before, double& cost_after) {
    const size_t n = profile.size();
    std::vector<double> W(L * C, 0.0);
    std::vector<std::vector<size_t>> by_lc(L * C);
    std::vector<int64_t> card_cnt(C, 0);
    for (size_t i = 0; i < n; ++i) {
        const int32_t c = owner[i];
        if (c < 0 || (size_t) c >= C) continue;
        const int32_t l = profile[i].first;
        if (l < 0 || (size_t) l >= L) continue;
        W[(size_t) l * C + (size_t) c] += weight[i];
        by_lc[(size_t) l * C + (size_t) c].push_back(i);
        ++card_cnt[(size_t) c];
    }
    for (size_t lc = 0; lc < L * C; ++lc) {
        std::sort(by_lc[lc].begin(), by_lc[lc].end(), [&](size_t a, size_t b) {
            if (weight[a] != weight[b]) return weight[a] < weight[b];
            return a > b;   // colder rank first, hottest at back()
        });
    }
    auto layer_cost = [&](size_t l) -> double {
        double m = 0.0;
        const double bl = (double) blob[l];
        for (size_t c = 0; c < C; ++c) {
            const double t = bl * W[l * C + c] / bw[c];
            if (t > m) m = t;
        }
        return m;
    };
    auto total_cost = [&]() -> double {
        double s = 0.0;
        for (size_t l = 0; l < L; ++l) s += layer_cost(l);
        return s;
    };

    cost_before = total_cost();

    // Compact unique blob-size table for fast cross-layer candidate grouping.
    std::vector<uint64_t> uniq_blobs;
    std::vector<size_t> layer_bidx(L, 0);
    for (size_t l = 0; l < L; ++l) {
        auto it = std::find(uniq_blobs.begin(), uniq_blobs.end(), blob[l]);
        if (it == uniq_blobs.end()) {
            layer_bidx[l] = uniq_blobs.size();
            uniq_blobs.push_back(blob[l]);
        } else {
            layer_bidx[l] = (size_t) (it - uniq_blobs.begin());
        }
    }
    const size_t B = uniq_blobs.size();
    const double eps = std::max(1e-12, cost_before * 1e-11);

    auto cross_layer_pass = [&]() {
        struct Donor { double gain = -1.0; size_t layer = 0, pos = 0; };
        struct Rec { double pen = 0.0; size_t layer = 0, pos = 0; };
        std::vector<Donor> best_don(B);
        std::vector<std::vector<Rec>> best_rec(B);

        const size_t max_iters = std::min<size_t>(n, 8192);
        for (size_t iter = 0; iter < max_iters; ++iter) {
            enum class Kind { None, Move, Swap1, Swap12 };
            Kind best_kind = Kind::None;
            double best_net = eps;
            size_t ba_l = 0, ba_pos = 0, bb_l1 = 0, bb_pos1 = 0, bb_l2 = 0, bb_pos2 = 0, best_a = 0, best_b = 0;

            for (size_t a = 0; a < C; ++a) {
                for (size_t b = 0; b < C; ++b) {
                    if (a == b) continue;
                    // Preserve within-layer heat ordering: a faster/equal card only sheds its coldest experts to a
                    // slower card, and only pulls the hottest experts from a slower card.
                    const bool a_slower = bw[a] < bw[b] * (1.0 - 1e-9);
                    const bool b_slower = bw[b] < bw[a] * (1.0 - 1e-9);
                    for (size_t bi = 0; bi < B; ++bi) {
                        best_don[bi] = {};
                        best_rec[bi].clear();
                    }
                    for (size_t l = 0; l < L; ++l) {
                        const size_t bi = layer_bidx[l];
                        const double c0 = layer_cost(l);
                        const auto& la = by_lc[l * C + a];
                        if (!la.empty()) {
                            const size_t pos = a_slower ? la.size() - 1 : 0;
                            const double wj = weight[la[pos]];
                            W[l * C + a] -= wj;
                            W[l * C + b] += wj;
                            const double gain = c0 - layer_cost(l);
                            W[l * C + a] += wj;
                            W[l * C + b] -= wj;
                            if (gain > eps && gain > best_don[bi].gain) {
                                best_don[bi] = {gain, l, pos};
                            }
                        }
                        const auto& lb = by_lc[l * C + b];
                        if (!lb.empty()) {
                            const size_t pos = b_slower ? lb.size() - 1 : 0;
                            const double wj = weight[lb[pos]];
                            W[l * C + b] -= wj;
                            W[l * C + a] += wj;
                            const double pen = layer_cost(l) - c0;
                            W[l * C + b] += wj;
                            W[l * C + a] -= wj;
                            best_rec[bi].push_back({pen, l, pos});
                        }
                    }
                    for (size_t bi = 0; bi < B; ++bi) {
                        auto& r = best_rec[bi];
                        if (r.size() > 3) {
                            std::partial_sort(r.begin(), r.begin() + 3, r.end(), [](const Rec& x, const Rec& y) {
                                return x.pen != y.pen ? x.pen < y.pen : x.layer < y.layer;
                            });
                            r.resize(3);
                        } else {
                            std::sort(r.begin(), r.end(), [](const Rec& x, const Rec& y) {
                                return x.pen != y.pen ? x.pen < y.pen : x.layer < y.layer;
                            });
                        }
                    }

                    for (size_t bia = 0; bia < B; ++bia) {
                        if (best_don[bia].gain <= eps) continue;
                        const uint64_t bsz_a = uniq_blobs[bia];
                        const double gain = best_don[bia].gain;
                        const size_t la = best_don[bia].layer;
                        const size_t posa = best_don[bia].pos;

                        // 1-move (a -> b) when destination has room and count preservation allows it.
                        const bool move_count_ok = !(preserve_main_count && a == 0 && card_cnt[0] - 1 < min_main_count);
                        if (move_count_ok && used[b] + bsz_a <= card_room[b] && gain > best_net) {
                            best_net = gain;
                            best_kind = Kind::Move;
                            ba_l = la; ba_pos = posa; best_a = a; best_b = b;
                        }

                        // 1-for-1 cross-layer swap (preserves card counts identically).
                        for (size_t bib = 0; bib < B; ++bib) {
                            const uint64_t bsz_b = uniq_blobs[bib];
                            if (used[b] + bsz_a > card_room[b] + bsz_b) continue;
                            if (used[a] + bsz_b > card_room[a] + bsz_a) continue;
                            for (const Rec& rc : best_rec[bib]) {
                                if (rc.layer == la) continue;
                                const double net = gain - rc.pen;
                                if (net > best_net) {
                                    best_net = net;
                                    best_kind = Kind::Swap1;
                                    ba_l = la; ba_pos = posa; bb_l1 = rc.layer; bb_pos1 = rc.pos; best_a = a; best_b = b;
                                }
                            }
                        }

                        // 1-for-2 cross-layer swap for mixed blob sizes (1 larger blob a->b, 2 smaller blobs b->a).
                        const bool swap12_count_ok = !(preserve_main_count && b == 0 && card_cnt[0] - 1 < min_main_count);
                        if (!swap12_count_ok) continue;
                        for (size_t bib = 0; bib < B; ++bib) {
                            const uint64_t bsz_b = uniq_blobs[bib];
                            if (bsz_b >= bsz_a) continue;
                            if (used[b] + bsz_a > card_room[b] + 2 * bsz_b) continue;
                            if (used[a] + 2 * bsz_b > card_room[a] + bsz_a) continue;
                            size_t r1 = L, rp1 = 0, r2 = L, rp2 = 0;
                            double p1 = 0.0, p2 = 0.0;
                            for (const Rec& rc : best_rec[bib]) {
                                if (rc.layer == la) continue;
                                if (r1 == L) { r1 = rc.layer; rp1 = rc.pos; p1 = rc.pen; }
                                else { r2 = rc.layer; rp2 = rc.pos; p2 = rc.pen; break; }
                            }
                            if (r2 < L) {
                                const double net = gain - p1 - p2;
                                if (net > best_net) {
                                    best_net = net;
                                    best_kind = Kind::Swap12;
                                    ba_l = la; ba_pos = posa; bb_l1 = r1; bb_pos1 = rp1; bb_l2 = r2; bb_pos2 = rp2;
                                    best_a = a; best_b = b;
                                }
                            }
                        }
                    }
                }
            }

            if (best_kind == Kind::None) break;
            if (best_kind == Kind::Move) {
                auto& src = by_lc[ba_l * C + best_a];
                const size_t ja = src[ba_pos];
                src.erase(src.begin() + (std::ptrdiff_t) ba_pos);
                insert_sorted_by_weight(by_lc[ba_l * C + best_b], ja, weight);
                W[ba_l * C + best_a] -= weight[ja];
                W[ba_l * C + best_b] += weight[ja];
                owner[ja] = (int32_t) best_b;
                used[best_a] -= blob[ba_l];
                used[best_b] += blob[ba_l];
                --card_cnt[best_a];
                ++card_cnt[best_b];
            } else if (best_kind == Kind::Swap1) {
                auto& sa = by_lc[ba_l * C + best_a];
                auto& sb = by_lc[bb_l1 * C + best_b];
                const size_t ja = sa[ba_pos];
                const size_t jb = sb[bb_pos1];
                sa.erase(sa.begin() + (std::ptrdiff_t) ba_pos);
                sb.erase(sb.begin() + (std::ptrdiff_t) bb_pos1);
                insert_sorted_by_weight(by_lc[ba_l * C + best_b], ja, weight);
                insert_sorted_by_weight(by_lc[bb_l1 * C + best_a], jb, weight);
                W[ba_l * C + best_a] -= weight[ja];
                W[ba_l * C + best_b] += weight[ja];
                W[bb_l1 * C + best_b] -= weight[jb];
                W[bb_l1 * C + best_a] += weight[jb];
                owner[ja] = (int32_t) best_b;
                owner[jb] = (int32_t) best_a;
                used[best_a] = used[best_a] - blob[ba_l] + blob[bb_l1];
                used[best_b] = used[best_b] + blob[ba_l] - blob[bb_l1];
            } else if (best_kind == Kind::Swap12) {
                auto& sa = by_lc[ba_l * C + best_a];
                auto& sb1 = by_lc[bb_l1 * C + best_b];
                auto& sb2 = by_lc[bb_l2 * C + best_b];
                const size_t ja = sa[ba_pos];
                const size_t jb1 = sb1[bb_pos1];
                const size_t jb2 = sb2[bb_pos2];
                sa.erase(sa.begin() + (std::ptrdiff_t) ba_pos);
                sb1.erase(sb1.begin() + (std::ptrdiff_t) bb_pos1);
                sb2.erase(sb2.begin() + (std::ptrdiff_t) bb_pos2);
                insert_sorted_by_weight(by_lc[ba_l * C + best_b], ja, weight);
                insert_sorted_by_weight(by_lc[bb_l1 * C + best_a], jb1, weight);
                insert_sorted_by_weight(by_lc[bb_l2 * C + best_a], jb2, weight);
                W[ba_l * C + best_a] -= weight[ja];
                W[ba_l * C + best_b] += weight[ja];
                W[bb_l1 * C + best_b] -= weight[jb1];
                W[bb_l1 * C + best_a] += weight[jb1];
                W[bb_l2 * C + best_b] -= weight[jb2];
                W[bb_l2 * C + best_a] += weight[jb2];
                owner[ja] = (int32_t) best_b;
                owner[jb1] = (int32_t) best_a;
                owner[jb2] = (int32_t) best_a;
                used[best_a] = used[best_a] - blob[ba_l] + blob[bb_l1] + blob[bb_l2];
                used[best_b] = used[best_b] + blob[ba_l] - blob[bb_l1] - blob[bb_l2];
                ++card_cnt[best_a];
                --card_cnt[best_b];
            }
        }
    };

    auto within_layer_pass = [&]() {
        // Only swap hot experts off a slower card onto a strictly faster card (e.g. slower main + faster peer); never
        // displace hot experts off a faster/equal main GPU onto a slower peer.
        for (size_t l = 0; l < L; ++l) {
            for (size_t step = 0; step < n; ++step) {
                const double c0 = layer_cost(l);
                size_t a = 0;
                double max_t = -1.0;
                const double bl = (double) blob[l];
                for (size_t c = 0; c < C; ++c) {
                    const double t = bl * W[l * C + c] / bw[c];
                    if (t > max_t) { max_t = t; a = c; }
                }
                auto& la = by_lc[l * C + a];
                if (la.empty()) break;
                const size_t ja_pos = la.size() - 1;
                const size_t ja = la[ja_pos];
                const double wa = weight[ja];
                double best_net = eps;
                size_t best_b = C;
                for (size_t b = 0; b < C; ++b) {
                    if (b == a || by_lc[l * C + b].empty() || !(bw[b] > bw[a] * 1.05)) continue;
                    const size_t jb = by_lc[l * C + b][0];
                    const double wb = weight[jb];
                    if (wa <= wb) continue;
                    W[l * C + a] += wb - wa;
                    W[l * C + b] += wa - wb;
                    const double net = c0 - layer_cost(l);
                    W[l * C + a] -= wb - wa;
                    W[l * C + b] -= wa - wb;
                    if (net > best_net) {
                        best_net = net;
                        best_b = b;
                    }
                }
                if (best_b == C) break;
                auto& lb = by_lc[l * C + best_b];
                const size_t jb = lb[0];
                const double wb = weight[jb];
                la.erase(la.begin() + (std::ptrdiff_t) ja_pos);
                lb.erase(lb.begin());
                insert_sorted_by_weight(lb, ja, weight);
                insert_sorted_by_weight(la, jb, weight);
                W[l * C + a] += wb - wa;
                W[l * C + best_b] += wa - wb;
                owner[ja] = (int32_t) best_b;
                owner[jb] = (int32_t) a;
            }
        }
    };

    // Cross-layer rebalancing runs first while hot experts stay concentrated on scarce-VRAM fast cards; within-layer
    // swaps then polish any card whose excess VRAM still leaves it over-loaded, followed by one final cross-layer pass.
    cross_layer_pass();
    within_layer_pass();
    cross_layer_pass();

    cost_after = total_cost();
}

}  // namespace tier_balance_detail

/// Rebalances the GPU-resident experts of `in.profile` across `in.card_room.size()` cards (card 0 = main, 1..C-1 =
/// peers) by minimizing sum_l max_c(expected_bytes(l, c) / bw(c)) while keeping the exact baseline GPU expert set and
/// strictly respecting every card's VRAM cap.
inline TierBalanceResult balance_expert_tiers(const TierBalanceInput& in) {
    TierBalanceResult res;
    const size_t C = in.card_room.size();
    const size_t n = in.profile.size();
    if (C < 2 || in.n_layers <= 0 || in.n_expert <= 0 || n == 0 ||
        in.layer_slot_bytes.size() < (size_t) in.n_layers) {
        return res;
    }
    const size_t L = (size_t) in.n_layers;
    std::vector<uint64_t> blob(L, 0);
    for (size_t l = 0; l < L; ++l) blob[l] = tier_balance_detail::align_slot_bytes(in.layer_slot_bytes[l]);

    std::vector<int32_t> owner;
    std::vector<uint64_t> used;
    tier_balance_detail::baseline_assign(in, blob, owner, used);

    int64_t main_cnt = 0, peer_cnt = 0;
    for (int32_t c : owner) {
        if (c == 0) ++main_cnt;
        else if (c > 0) ++peer_cnt;
    }
    if (main_cnt == 0 || peer_cnt == 0) return res;

    const std::vector<double> bw = tier_balance_detail::normalize_bw(in.card_bw, C);
    const std::vector<double> weight = tier_balance_detail::rank_weights(in);

    double cost_before = 0.0, cost_after = 0.0;
    tier_balance_detail::refine_assignment(L, C, in.profile, blob, in.card_room, bw, weight,
                                           in.preserve_main_count, main_cnt,
                                           owner, used, cost_before, cost_after);

    res.applied = true;
    res.owner = std::move(owner);
    res.card_count.assign(C, 0);
    res.card_bytes = std::move(used);
    for (int32_t c : res.owner)
        if (c >= 0 && (size_t) c < C) ++res.card_count[(size_t) c];
    res.baseline_cost = cost_before;
    res.balanced_cost = cost_after;

    // Order the profile: main experts hottest-first (so the elastic KV and prompt-loan tail holds the coldest main
    // experts), then peer experts hottest-first, then CPU experts hottest-first.
    res.ordered.reserve(n);
    for (size_t i = 0; i < n; ++i)
        if (res.owner[i] == 0) res.ordered.push_back(in.profile[i]);
    for (size_t i = 0; i < n; ++i)
        if (res.owner[i] > 0) res.ordered.push_back(in.profile[i]);
    for (size_t i = 0; i < n; ++i)
        if (res.owner[i] < 0) res.ordered.push_back(in.profile[i]);
    return res;
}

/// Rebalances an existing peer-only placement `peer_owner` (values in {-1, 0..P-1} indexing peers 0..P-1 over
/// `outside`) across `P >= 2` peer cards using their bandwidths and byte rooms, preserving the exact set of peer-held
/// experts and each peer's VRAM room.
inline bool balance_peer_cards(int64_t n_layers, int64_t n_expert,
                               std::span<const std::pair<int32_t, int32_t>> outside,
                               std::span<const uint64_t> layer_slot_bytes,
                               std::span<const uint64_t> peer_room,
                               std::span<const double> peer_bw,
                               std::vector<int32_t>& peer_owner,
                               int32_t routed_k = 10, double window_tokens = 1.0) {
    const size_t P = peer_room.size();
    const size_t n = outside.size();
    if (P < 2 || n_layers <= 0 || n_expert <= 0 || n == 0 || peer_owner.size() != n ||
        layer_slot_bytes.size() < (size_t) n_layers) {
        return false;
    }
    const size_t L = (size_t) n_layers;
    std::vector<uint64_t> blob(L, 0);
    for (size_t l = 0; l < L; ++l) blob[l] = tier_balance_detail::align_slot_bytes(layer_slot_bytes[l]);

    std::vector<uint64_t> used(P, 0);
    size_t held = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t c = peer_owner[i];
        const int32_t l = outside[i].first;
        if (c < 0 || (size_t) c >= P || l < 0 || (size_t) l >= L) continue;
        used[(size_t) c] += blob[(size_t) l];
        ++held;
    }
    if (held == 0) return false;
    for (size_t c = 0; c < P; ++c)
        if (used[c] > peer_room[c]) return false;

    TierBalanceInput in;
    in.n_layers = n_layers;
    in.n_expert = n_expert;
    in.profile = outside;
    in.routed_k = routed_k;
    in.window_tokens = window_tokens;
    const std::vector<double> bw = tier_balance_detail::normalize_bw(peer_bw, P);
    const std::vector<double> weight = tier_balance_detail::rank_weights(in);

    double before = 0.0, after = 0.0;
    tier_balance_detail::refine_assignment(L, P, outside, blob, peer_room, bw, weight,
                                           false, 0, peer_owner, used, before, after);
    return true;
}

}  // namespace basalt::models::qwen4exp::engine_local
