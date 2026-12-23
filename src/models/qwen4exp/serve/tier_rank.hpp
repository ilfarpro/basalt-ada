#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; bool lag_promo = false; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;
    std::span<const int32_t> layer_class = {};    ///< same value <=> same blob_bytes; empty => single class
    float peer_bw_share = 0.0f;                   ///< bw_peer / (bw_main + bw_peer) in (0, 1); <= 0 => legacy margin
    float window_tokens = 1.0f;                   ///< EMA decode window width (>= 1) for distinct-blob load estimate
    int32_t routed_k = 10;                        ///< routed experts per token
    std::span<const float> layer_peer_lag = {};   ///< optional measured per-layer peer lag (> 0: lagging)
    size_t max_lag_promos = 8;                    ///< per-round cap on lag-driven peer -> main promotions
    float max_peer_bw_share = 0.0f;               ///< max single-peer bw / (bw_main + bw_peer_i); <= 0 => peer_bw_share

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        if (input.layers <= 0 || input.experts <= 0 || input.usage.empty()) return 0 >= saturation;

        const bool has_classes = input.layer_class.size() == (size_t) input.layers;
        const bool has_lag_meas = !input.peer.empty() && input.layer_peer_lag.size() == (size_t) input.layers;
        const bool has_bw_lag = !input.peer.empty() && input.peer_bw_share > 0.0f && input.peer_bw_share < 1.0f;
        const bool peer_lag_active = has_lag_meas || has_bw_lag;

        if (!has_classes && !peer_lag_active) {
            return across_legacy(input, base, cap, saturation, swaps, once_bar, once_cap);
        }

        const size_t L = (size_t) input.layers;
        const size_t E = (size_t) input.experts;
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));

        // Map layer_class values to compact indices 0..C-1 so every swap preserves exact blob size.
        lcls_.assign(L, 0);
        size_t n_classes = 1;
        if (has_classes) {
            cls_ids_.clear();
            for (size_t l = 0; l < L; ++l) {
                const int32_t cid = input.layer_class[l];
                auto it = std::find(cls_ids_.begin(), cls_ids_.end(), cid);
                if (it == cls_ids_.end()) {
                    lcls_[l] = (uint32_t) cls_ids_.size();
                    cls_ids_.push_back(cid);
                } else {
                    lcls_[l] = (uint32_t) (it - cls_ids_.begin());
                }
            }
            n_classes = cls_ids_.size();
        }

        // Compute per-layer peer lag state, promotion budget, and donor headroom.
        compute_layer_lag(input, peer_lag_active, has_lag_meas, has_bw_lag);

        // Stage 1: primary swaps within each blob-size class (CPU misses; plus standard kPromoteMargin peer promotions
        // whenever the main GPU is at least as fast as every peer, so ultra-hot topic experts always reach the main card).
        const float single_s = input.max_peer_bw_share > 0.0f ? input.max_peer_bw_share : input.peer_bw_share;
        const bool peer_faster = has_bw_lag && single_s > 0.55f;
        stage1_.clear();
        victim_used_.assign(L * E, 0);
        for (size_t c = 0; c < n_classes; ++c) {
            cand_.clear();
            vict_.clear();
            for (size_t l = 0; l < L; ++l) {
                if (lcls_[l] != c) continue;
                const size_t off = l * E;
                for (size_t e = 0; e < E; ++e) {
                    const size_t i = off + e;
                    if (input.reserved(i)) continue;
                    const float u = input.usage[i];
                    if (input.res[i] >= 0) {
                        vict_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                    } else if (u >= 1.5f) {
                        if (!input.on_peer(i)) {
                            cand_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                        } else if (!peer_faster) {
                            cand_.push_back({u - kPromoteMargin, input.profile[i], (int32_t) l, (int32_t) e});
                        }
                    }
                }
            }
            const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
            if (pairs == 0) continue;
            sort_prefix(cand_, pairs, better);
            sort_prefix(vict_, pairs, worse);
            for (size_t j = 0; j < pairs; ++j) {
                const Entry& cd = cand_[j];
                const Entry& vc = vict_[j];
                if (cd.usage < vc.usage + 1.5f) break;
                stage1_.push_back({cd.usage - vc.usage, cd.layer, cd.expert, vc.expert, vc.layer, false});
            }
        }
        std::sort(stage1_.begin(), stage1_.end(), swap_better);
        const bool saturated = stage1_.size() >= saturation;
        const size_t take1 = std::min(stage1_.size(), cap);
        cand_used_.assign(L * E, 0);
        for (size_t j = 0; j < take1; ++j) {
            const Swap& s = stage1_[j];
            swaps.push_back(s);
            cand_used_[(size_t) s.layer * E + (size_t) s.in] = 1;
            victim_used_[(size_t) s.lout * E + (size_t) s.out] = 1;
        }

        // Stage 2: lag-driven peer -> main promotions within each blob-size class, drawing victims strictly from
        // non-lagging donor layers with low peer load and requiring a strict usage gain (never reducing GPU 0 hits).
        const size_t lag_room = peer_lag_active
            ? std::min({cap > swaps.size() ? cap - swaps.size() : size_t{0}, base, input.max_lag_promos})
            : size_t{0};
        if (lag_room > 0) {
            stage2_.clear();
            for (size_t c = 0; c < n_classes; ++c) {
                cand_.clear();
                vict_.clear();
                float max_cand_u = 0.0f;
                for (size_t l = 0; l < L; ++l) {
                    if (lcls_[l] != c) continue;
                    const size_t off = l * E;
                    const bool is_lag = lagging_[l] != 0 && promo_budget_[l] > 0.0f;
                    const bool is_don = donor_slack_[l] > 0.0f;
                    if (!is_lag && !is_don) continue;
                    for (size_t e = 0; e < E; ++e) {
                        const size_t i = off + e;
                        if (input.reserved(i)) continue;
                        const float u = input.usage[i];
                        if (input.res[i] >= 0) {
                            if (is_don && !victim_used_[i])
                                vict_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                        } else if (is_lag && input.on_peer(i) && !cand_used_[i] && u >= 1.5f) {
                            cand_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                            if (u > max_cand_u) max_cand_u = u;
                        }
                    }
                }
                if (cand_.empty() || vict_.empty()) continue;
                vict_.erase(std::remove_if(vict_.begin(), vict_.end(),
                                           [&](const Entry& v) { return max_cand_u < v.usage + 1.5f; }),
                            vict_.end());
                if (vict_.empty()) continue;
                std::sort(cand_.begin(), cand_.end(), better);
                std::sort(vict_.begin(), vict_.end(), worse);
                vict_picked_.assign(vict_.size(), 0);
                size_t class_picked = 0;
                for (const Entry& cd : cand_) {
                    if (class_picked >= lag_room) break;
                    if (promo_budget_[(size_t) cd.layer] <= 0.0f) continue;
                    size_t vidx = vict_.size();
                    for (size_t vi = 0; vi < vict_.size(); ++vi) {
                        if (vict_picked_[vi]) continue;
                        const Entry& vc = vict_[vi];
                        if (cd.usage < vc.usage + 1.5f) break;   // vict_ is sorted ascending by usage
                        if (donor_slack_[(size_t) vc.layer] >= vc.usage && donor_slack_[(size_t) vc.layer] > 0.0f) {
                            vidx = vi;
                            break;
                        }
                    }
                    if (vidx == vict_.size()) continue;
                    const Entry& vc = vict_[vidx];
                    vict_picked_[vidx] = 1;
                    promo_budget_[(size_t) cd.layer] -= cd.usage;
                    donor_slack_[(size_t) vc.layer] -= std::max(vc.usage, 0.5f);
                    stage2_.push_back({cd.usage - vc.usage, cd.layer, cd.expert, vc.expert, vc.layer, true});
                    ++class_picked;
                }
            }
            std::sort(stage2_.begin(), stage2_.end(), swap_better);
            const size_t take2 = std::min(stage2_.size(), lag_room);
            for (size_t j = 0; j < take2; ++j) {
                const Swap& s = stage2_[j];
                swaps.push_back(s);
                victim_used_[(size_t) s.lout * E + (size_t) s.out] = 1;
            }
        }

        // Stage 3: once fill within each blob-size class when base share isn't filled.
        if (swaps.size() < base) {
            const size_t once_room = std::min(base - swaps.size(), once_cap);
            stage3_.clear();
            for (size_t c = 0; c < n_classes; ++c) {
                once_.clear();
                vict_.clear();
                for (size_t l = 0; l < L; ++l) {
                    if (lcls_[l] != c) continue;
                    const size_t off = l * E;
                    for (size_t e = 0; e < E; ++e) {
                        const size_t i = off + e;
                        if (input.reserved(i)) continue;
                        const float u = input.usage[i];
                        if (input.res[i] >= 0) {
                            if (!victim_used_[i] && u < 1.5f - once_bar)
                                vict_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                        } else if (u >= once_bar && u < 1.5f && !input.on_peer(i)) {
                            once_.push_back({u, input.profile[i], (int32_t) l, (int32_t) e});
                        }
                    }
                }
                const size_t pairs = std::min({once_.size(), vict_.size(), once_room});
                if (pairs == 0) continue;
                sort_prefix(once_, pairs, better);
                sort_prefix(vict_, pairs, worse);
                for (size_t j = 0; j < pairs; ++j) {
                    const Entry& cd = once_[j];
                    const Entry& vc = vict_[j];
                    if (cd.usage < vc.usage + once_bar) break;
                    stage3_.push_back({cd.usage - vc.usage, cd.layer, cd.expert, vc.expert, vc.layer, false});
                }
            }
            std::sort(stage3_.begin(), stage3_.end(), swap_better);
            const size_t take3 = std::min(stage3_.size(), once_room);
            for (size_t j = 0; j < take3; ++j) swaps.push_back(stage3_[j]);
        }

        return saturated;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        const bool has_lag_meas = !input.peer.empty() && input.layer_peer_lag.size() == (size_t) input.layers;
        const bool has_bw_lag = !input.peer.empty() && input.peer_bw_share > 0.0f && input.peer_bw_share < 1.0f;
        const bool peer_lag_active = has_lag_meas || has_bw_lag;
        if (peer_lag_active) compute_layer_lag(input, true, has_lag_meas, has_bw_lag);

        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * (size_t) input.experts;
            float margin = kPromoteMargin;
            bool skip_peer = false;
            if (peer_lag_active) {
                const float single_s = input.max_peer_bw_share > 0.0f ? input.max_peer_bw_share : input.peer_bw_share;
                if (lagging_[(size_t) l] != 0) margin = 0.0f;
                else if (has_bw_lag && single_s > 0.55f) skip_peer = true;
            } else if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + (size_t) e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + (size_t) e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) {
                    if (input.on_peer(i)) {
                        if (!skip_peer) layer_cand_.emplace_back(u - margin, e);
                    } else {
                        layer_cand_.emplace_back(u, e);
                    }
                }
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                const bool lp = peer_lag_active && input.on_peer(off + (size_t) c.second);
                swaps.push_back({c.first - v.first, l, c.second, v.second, l, lp});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

private:
    struct Entry { float usage; int32_t rank, layer, expert; };
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;
    std::vector<uint32_t> lcls_;
    std::vector<int32_t> cls_ids_;
    std::vector<uint8_t> lagging_, victim_used_, cand_used_, vict_picked_;
    std::vector<float> promo_budget_, donor_slack_;
    std::vector<Swap> stage1_, stage2_, stage3_;

    static float one_minus_pow(float q, float T) {
        if (q >= 1.0f) return 1.0f;
        const float t = 1.0f - q;
        if (T == 4.0f) { const float t2 = t * t; return 1.0f - t2 * t2; }
        if (T == 3.0f) return 1.0f - t * t * t;
        if (T == 2.0f) return 1.0f - t * t;
        return 1.0f - std::pow(t, T);
    }

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    static bool swap_better(const Swap& a, const Swap& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        return std::tie(a.layer, a.in, a.lout, a.out) < std::tie(b.layer, b.in, b.lout, b.out);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }

    void compute_layer_lag(const SwapRankInput& input, bool active, bool has_lag_meas, bool has_bw_lag) {
        const size_t L = (size_t) input.layers;
        const size_t E = (size_t) input.experts;
        lagging_.assign(L, 0);
        promo_budget_.assign(L, 0.0f);
        donor_slack_.assign(L, 0.0f);
        if (!active) return;

        constexpr float kMinLayerUsage = 16.0f;
        constexpr float kLagHysteresis = 0.05f;
        const float s = has_bw_lag ? std::clamp(input.peer_bw_share, 0.01f, 0.99f) : 0.5f;
        const float T = std::max(1.0f, input.window_tokens);
        const float K = (float) std::max<int32_t>(1, input.routed_k);

        for (size_t l = 0; l < L; ++l) {
            const size_t off = l * E;
            float u_all = 0.0f, u_main = 0.0f, u_peer = 0.0f;
            for (size_t e = 0; e < E; ++e) {
                const size_t i = off + e;
                const float u = input.usage[i];
                u_all += u;
                if (input.res[i] >= 0) u_main += u;
                else if (input.on_peer(i)) u_peer += u;
            }
            const float u_gpu = u_main + u_peer;
            float l_main = u_main, l_peer = u_peer;
            if (T > 1.01f && u_all > 0.0f) {
                l_main = 0.0f;
                l_peer = 0.0f;
                const float inv_tok = K / u_all;
                for (size_t e = 0; e < E; ++e) {
                    const size_t i = off + e;
                    const float u = input.usage[i];
                    if (u <= 0.0f) continue;
                    const bool is_main = input.res[i] >= 0;
                    const bool is_peer = !is_main && input.on_peer(i);
                    if (!is_main && !is_peer) continue;
                    const float q = std::min(1.0f, u * inv_tok);
                    const float g = one_minus_pow(q, T);
                    if (is_main) l_main += g;
                    else l_peer += g;
                }
            }
            const float l_gpu = l_main + l_peer;
            const float peer_share = l_gpu > 0.0f ? l_peer / l_gpu : 0.0f;

            if (has_lag_meas) {
                const bool lag = input.layer_peer_lag[l] > 0.0f;
                lagging_[l] = lag ? 1 : 0;
                if (lag) {
                    promo_budget_[l] = has_bw_lag ? std::max(1.5f, u_peer - s * u_gpu)
                                                  : std::max(1.5f, u_peer * 0.25f);
                } else if (u_all < kMinLayerUsage || l_gpu <= 0.0f) {
                    donor_slack_[l] = 1e9f;
                } else {
                    donor_slack_[l] = has_bw_lag ? std::max(0.0f, s * u_gpu - u_peer)
                                                 : std::max(0.0f, 0.25f * u_gpu);
                }
            } else {
                // Only layers with genuinely low peer load act as donors (peer incurs fixed sync/PCIe overhead beyond
                // raw DRAM bandwidth, so a layer near the theoretical BW share is not spare donor capacity).
                const float single_s = has_bw_lag && input.max_peer_bw_share > 0.0f ? input.max_peer_bw_share : s;
                const float donor_bar = single_s <= 0.55f
                    ? std::min(s * 0.70f, std::max(0.28f, s * 0.65f))
                    : s * (1.0f - kLagHysteresis);
                if (u_all < kMinLayerUsage || l_gpu <= 0.0f) {
                    donor_slack_[l] = 1e9f;
                } else if (peer_share > s * (1.0f + kLagHysteresis)) {
                    lagging_[l] = 1;
                    promo_budget_[l] = std::max(1.5f, u_peer - s * u_gpu);
                } else if (peer_share < donor_bar) {
                    donor_slack_[l] = std::max(0.0f, donor_bar * u_gpu - u_peer);
                }
            }
        }
    }

    bool across_legacy(const SwapRankInput& input, size_t base, size_t cap, size_t saturation,
                       std::vector<Swap>& swaps, float once_bar, size_t once_cap) {
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(input.usage.size());
        vict_.reserve(input.usage.size());
        once_.reserve(input.usage.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * (size_t) input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + (size_t) e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (u >= once_bar && !input.on_peer(i)) once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }
};

// Plans peer-slot handoffs when elastic KV evicts CUDA0 experts `off`: returns (peer_slot, evicted_peer_expert,
// incoming_expert) tuples.  When `across` is true and `layer_class` covers every layer, experts are pooled strictly
// by exact blob-size class so a larger layer's blob never enters a smaller layer's peer slot; otherwise each layer
// uses its own pool.
inline std::vector<std::array<int32_t, 3>> plan_peer_take(
    int64_t n_layers, int64_t n_expert,
    std::span<const int32_t> off, std::span<const int32_t> pres,
    std::span<const float> usage, std::span<const int32_t> prof_rank,
    bool across, std::span<const int32_t> layer_class = {},
    std::span<const int32_t> host_res = {}) {
    std::vector<std::array<int32_t, 3>> due;
    if (off.empty() || n_layers <= 0 || n_expert <= 0 || pres.size() < (size_t) (n_layers * n_expert)) return due;
    auto used = [&](int32_t i) { return usage.empty() ? 0.0f : usage[(size_t) i]; };
    auto rank = [&](int32_t i) { return prof_rank.empty() ? 0 : prof_rank[(size_t) i]; };
    auto better = [&](int32_t a, int32_t b) {
        const float ua = used(a), ub = used(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    auto worth = [&](int32_t i) { return (size_t) i < host_res.size() && host_res[(size_t) i] >= 0 ? -1.0f : used(i); };
    auto outranks = [&](int32_t a, int32_t b) {
        const float ua = worth(a), ub = worth(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    const bool by_class = across && layer_class.size() == (size_t) n_layers;
    std::vector<size_t> layer_pool((size_t) n_layers, 0);
    size_t pools = (size_t) n_layers;
    if (by_class) {
        std::vector<int32_t> uniq;
        for (int64_t l = 0; l < n_layers; ++l) {
            const int32_t cid = layer_class[(size_t) l];
            auto it = std::find(uniq.begin(), uniq.end(), cid);
            if (it == uniq.end()) {
                layer_pool[(size_t) l] = uniq.size();
                uniq.push_back(cid);
            } else {
                layer_pool[(size_t) l] = (size_t) (it - uniq.begin());
            }
        }
        pools = uniq.size();
    } else {
        for (int64_t l = 0; l < n_layers; ++l) layer_pool[(size_t) l] = (size_t) l;
    }
    auto pool_of = [&](size_t i) -> size_t { return layer_pool[i / (size_t) n_expert]; };
    std::vector<std::vector<int32_t>> in(pools), on(pools);
    for (const int32_t i : off)
        if (i >= 0 && (size_t) i < pres.size() && pres[(size_t) i] < 0) in[pool_of((size_t) i)].push_back(i);
    for (size_t i = 0; i < pres.size(); ++i)
        if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
    for (size_t p = 0; p < pools; ++p) {
        std::vector<int32_t>& a = in[p];
        std::vector<int32_t>& b = on[p];
        const size_t n = std::min(a.size(), b.size());
        if (n == 0) continue;
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                          [&](int32_t x, int32_t y) { return outranks(y, x) || (!outranks(x, y) && x > y); });
        for (size_t k = 0; k < n && outranks(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
    }
    return due;
}

}  // namespace basalt::models::qwen4exp::serve
