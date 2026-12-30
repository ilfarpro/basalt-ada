#include "models/qwen4exp/serve/tier_rank.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
using basalt::models::qwen4exp::serve::Swap;
using basalt::models::qwen4exp::serve::SwapRankInput;
using basalt::models::qwen4exp::serve::SwapRanker;
using basalt::models::qwen4exp::serve::SwapRankSnapshot;

constexpr int kLayers = 40, kExperts = 256;   // Qwen4-35B-A3B

struct Fixture {
    int layers, experts;
    std::vector<float> usage;
    std::vector<int32_t> res, profile, peer;
    std::vector<uint8_t> protected_experts;

    Fixture(int l, int e)
        : layers(l), experts(e), usage((size_t) l * e), res(usage.size(), -1), profile(usage.size()) {}

    SwapRankInput input() const { return {layers, experts, usage, res, profile, peer, protected_experts}; }
};

struct LegacyEntry { float usage; int32_t rank, layer, expert; };

// The original across and once passes. The once pass visits the table again after the cap.
void legacy_global(const SwapRankInput& input, std::vector<Swap>& swaps, size_t once_room = 0) {
    const bool once = once_room != 0;
    std::vector<LegacyEntry> cand, vict;
    std::vector<uint8_t> taken;
    if (once) {
        taken.resize(input.res.size());
        for (const Swap& s : swaps) taken[(size_t) s.lout * input.experts + s.out] = 1;
    }
    for (int64_t l = 0; l < input.layers; ++l) {
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = (size_t) (l * input.experts + e);
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            const bool on_peer = !input.peer.empty() && input.peer[i] >= 0;
            if (input.res[i] >= 0) {
                if (!once || (!taken[i] && u < 1.5f - 1.0f))
                    vict.push_back({u, input.profile[i], (int32_t) l, e});
            } else if (once ? (u >= 1.0f && u < 1.5f && !on_peer) : u >= 1.5f) {
                cand.push_back({!once && on_peer ? u - 10.0f : u, input.profile[i], (int32_t) l, e});
            }
        }
    }
    size_t pairs = std::min(cand.size(), vict.size());
    if (once) pairs = std::min(pairs, once_room);
    if (pairs == 0) return;
    auto key = [](const LegacyEntry& x) { return std::make_tuple(x.rank, x.layer, x.expert); };
    std::sort(cand.begin(), cand.end(), [&](const LegacyEntry& a, const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) pairs, vict.end(), [&](const LegacyEntry& a,
                                                                                         const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    });
    const float margin = once ? 1.0f : 1.5f;
    for (size_t i = 0; i < pairs; ++i) {
        if (cand[i].usage < vict[i].usage + margin) break;
        swaps.push_back({cand[i].usage - vict[i].usage, cand[i].layer, cand[i].expert, vict[i].expert, vict[i].layer});
    }
    if (!once) std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

void legacy_layer(const SwapRankInput& input, float promote_load, std::vector<Swap>& swaps) {
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < input.layers; ++l) {
        cand.clear();
        vict.clear();
        const size_t off = (size_t) l * input.experts;
        float margin = 10.0f;
        if (promote_load > 0.0f && !input.peer.empty()) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
                all += input.usage[off + e];
                if (input.res[off + e] < 0 && input.peer[off + e] >= 0) on += input.usage[off + e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = off + e;
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            if (input.res[i] < 0) {
                if (u >= 2.0f) cand.emplace_back(!input.peer.empty() && input.peer[i] >= 0 ? u - margin : u, e);
            } else vict.emplace_back(u, e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

bool legacy_rank(const SwapRankInput& input, bool across, float promote_load, size_t base, size_t cap,
                 std::vector<Swap>& swaps) {
    swaps.clear();
    if (across) legacy_global(input, swaps);
    else legacy_layer(input, promote_load, swaps);
    const bool saturated = swaps.size() >= base * 2;
    if (swaps.size() > cap) swaps.resize(cap);
    if (across && swaps.size() < base) legacy_global(input, swaps, std::min(base - swaps.size(), size_t{16}));
    return saturated;
}

bool same(const Swap& a, const Swap& b) {
    return std::bit_cast<uint32_t>(a.gain) == std::bit_cast<uint32_t>(b.gain) &&
           a.layer == b.layer && a.in == b.in && a.out == b.out && a.lout == b.lout;
}

struct Comparison {
    SwapRanker ranker;
    std::vector<Swap> got;
    int comparisons = 0;

    bool check(const Fixture& f, const char* name, size_t base, float promote_load = 0.0f) {
        const auto input = f.input();
        for (bool across : {false, true}) {
            for (size_t boost : {size_t{1}, size_t{4}}) {
                const size_t cap = base * boost;
                std::vector<Swap> want;
                const bool old_sat = legacy_rank(input, across, promote_load, base, cap, want);
                const bool new_sat = across ? ranker.across(input, base, cap, 2 * base, got) :
                                              ranker.by_layer(input, promote_load, cap, 2 * base, got);
                ++comparisons;
                if (old_sat == new_sat && std::equal(want.begin(), want.end(), got.begin(), got.end(), same)) continue;
                std::printf("tier rank mismatch: %s comparison %d across=%d cap=%zu base=%zu swaps=%zu/%zu sat=%d/%d\n",
                            name, comparisons, (int) across, cap, base, want.size(), got.size(), (int) old_sat, (int) new_sat);
                return false;
            }
        }
        return true;
    }
};

// A snapshot matches the tables it took and nothing else: one changed bit in any of them, or a size, breaks it.
bool snapshot_checks(const Fixture& f) {
    SwapRankSnapshot snap;
    if (snap.matches(f.input())) {
        std::printf("tier rank snapshot: an empty snapshot matched\n");
        return false;
    }
    snap.take(f.input());
    if (!snap.matches(f.input())) {
        std::printf("tier rank snapshot: the tables it took do not match\n");
        return false;
    }
    const auto differs = [&](const char* what, auto change) {
        Fixture g = f;
        change(g);
        if (!snap.matches(g.input())) return true;
        std::printf("tier rank snapshot: a changed %s matched\n", what);
        return false;
    };
    const size_t k = f.usage.size() / 2;
    return differs("usage sign", [&](Fixture& g) { g.usage[k] = -g.usage[k]; }) &&
           differs("usage bit", [&](Fixture& g) { g.usage[k] = std::nextafter(g.usage[k], 1e30f); }) &&
           differs("residency", [&](Fixture& g) { g.res[k] = g.res[k] < 0 ? 0 : -1; }) &&
           differs("profile rank", [&](Fixture& g) { ++g.profile[k]; }) &&
           differs("peer table", [&](Fixture& g) { g.peer.assign(g.usage.size(), -1); }) &&
           differs("protected table", [&](Fixture& g) { g.protected_experts.assign(g.usage.size(), 0); }) &&
           differs("geometry", [&](Fixture& g) { g.layers = 1; g.experts = (int) g.usage.size(); });
}

void randomize(Fixture& f, std::mt19937& rng, unsigned kind, unsigned resident_percent, bool with_peer) {
    if (with_peer) f.peer.resize(f.res.size(), -1);
    for (size_t i = 0; i < f.usage.size(); ++i) {
        f.res[i] = rng() % 100 < resident_percent ? (int32_t) i : -1;
        if (with_peer) f.peer[i] = f.res[i] < 0 && rng() % 7 == 0 ? (int32_t) i : -1;
        f.profile[i] = (int32_t) (rng() % 8);
        const unsigned x = rng() % 1000;
        if (kind == 0) f.usage[i] = x < 800 ? (float) (x % 5) * 0.25f : (float) (x % 200) * 0.125f;
        else if (kind == 1) f.usage[i] = (float) (x % 17) * 0.25f;
        else f.usage[i] = std::generate_canonical<float, 24>(rng) * 30.0f;
    }
}

void benchmark(const std::vector<Fixture>& tables) {
    using Clock = std::chrono::steady_clock;
    constexpr int passes = 8;
    SwapRanker ranker;
    std::vector<Swap> current;
    (void) ranker.across(tables.front().input(), 96, 384, 192, current);
    auto sample = [&](bool fast) {
        size_t checksum = 0;
        const auto begin = Clock::now();
        for (int pass = 0; pass < passes; ++pass) {
            for (const Fixture& table : tables) {
                const auto input = table.input();
                if (fast) {
                    const bool sat = ranker.across(input, 96, 384, 192, current);
                    checksum += current.size() + (size_t) sat;
                    if (!current.empty()) checksum += (size_t) current.front().in;
                } else {
                    std::vector<Swap> old;
                    const bool sat = legacy_rank(input, true, 0.0f, 96, 384, old);
                    checksum += old.size() + (size_t) sat;
                    if (!old.empty()) checksum += (size_t) old.front().in;
                }
            }
        }
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / (passes * tables.size());
        return std::pair{us, checksum};
    };
    const auto old1 = sample(false), fast1 = sample(true), fast2 = sample(true), old2 = sample(false);
    std::printf("tier rank %dx%d (across, base 96, cap 384): %.2f -> %.2f us/call, checksums %zu/%zu\n",
                kLayers, kExperts, (old1.first + old2.first) / 2, (fast1.first + fast2.first) / 2,
                old1.second + old2.second, fast1.second + fast2.second);
}
}  // namespace

int main() {
    Comparison compare;
    if (!compare.check(Fixture(0, 0), "empty geometry", 96)) return 1;
    Fixture ties(kLayers, kExperts);
    for (size_t i = 0; i < ties.usage.size(); ++i) {
        ties.res[i] = i % 2 == 0 ? (int32_t) i : -1;
        ties.usage[i] = i % 2 == 0 ? 0.0f : 10.0f;
    }
    for (size_t cap : {0u, 1u, 16u, 96u, 128u})
        if (!compare.check(ties, "ties across all keys except ID", cap)) return 1;
    Fixture full = ties;
    std::fill(full.res.begin(), full.res.end(), 0);
    if (!compare.check(full, "full cache", 96)) return 1;
    for (size_t n : {191u, 192u, 193u}) {
        Fixture f = ties;
        for (size_t i = 1 + 2 * n; i < f.usage.size(); i += 2) f.usage[i] = 0;
        if (!compare.check(f, "saturation boundary", 96)) return 1;
    }
    Fixture once = ties;
    once.peer.resize(once.res.size(), -1);
    for (size_t i = 0; i < once.usage.size(); ++i) {
        if (once.res[i] < 0) {
            once.usage[i] = i % 3 == 0 ? 1.0f : std::nextafter(1.5f, 0.0f);
            if (i % 3 == 0) once.peer[i] = (int32_t) i;
        } else once.usage[i] = i % 4 == 0 ? 0.5f : 0.25f;
    }
    once.usage[1] = 3.0f;
    for (size_t base : {1u, 3u, 96u})
        if (!compare.check(once, "once fill excludes main victims, peer misses and warm residents", base)) return 1;
    Fixture returning(1, 8);
    returning.res = {0, 1, 2, 3, -1, -1, -1, -1};
    returning.usage = {0.0f, 0.125f, 0.25f, 0.375f, 40.0f, 6.0f, 1.49f, 1.375f};
    returning.protected_experts = {1, 0, 0, 0, 1, 0, 1, 0};
    for (size_t base : {1u, 3u})
        if (!compare.check(returning, "returning experts excluded before pairing, saturation and once fill", base))
            return 1;
    Fixture boundary(1, 8);
    boundary.res = {1, 1, 1, 1, -1, -1, -1, -1};
    boundary.usage = {0.0f, 1.0f, 1.0f, 2.0f, std::nextafter(2.5f, 0.0f), 2.5f, 1.5f, 1e20f};
    if (!compare.check(boundary, "representable neighbors at the exact gain threshold", 4)) return 1;

    std::mt19937 rng(0x701ace);
    std::vector<Fixture> bench_tables;
    for (unsigned i = 0; i < 256; ++i) {
        Fixture f(i % 2 == 0 ? kLayers : 1 + (int) (rng() % 9), i % 2 == 0 ? kExperts : 1 + (int) (rng() % 41));
        constexpr unsigned residency[] = {0, 5, 35, 65, 95, 100};
        constexpr size_t base[] = {0, 1, 6, 16, 27, 96, 129};
        randomize(f, rng, i % 3, residency[i % 6], i % 4 != 0);
        if (!compare.check(f, "random table", base[i % 7], i % 3 == 0 ? 1.0f : 0.0f)) return 1;
        if (i % 2 == 0 && bench_tables.size() < 16) {
            randomize(f, rng, 0, 45, false);
            f.peer.clear();
            bench_tables.push_back(std::move(f));
        }
    }
    if (!snapshot_checks(bench_tables.front())) return 1;
    benchmark(bench_tables);
    std::printf("tier rank: %d ordered parity comparisons passed\n", compare.comparisons);

    // ---- Step 2 tests: class-aware cross-layer swaps and hardware-bandwidth-aware peer-lag promotion ----
    auto check_cond = [](bool ok, const char* msg) -> bool {
        if (!ok) std::fprintf(stderr, "tier_rank_test failed: %s\n", msg);
        return ok;
    };

    // 1. Class-isolation + no-duplicate invariants across 64 random multi-class tables.
    {
        SwapRanker ranker;
        std::vector<Swap> out;
        for (unsigned t = 0; t < 64; ++t) {
            Fixture f(12, 32);
            randomize(f, rng, t % 3, 45, true);
            std::vector<int32_t> lcls(12, 0);
            for (int l = 0; l < 12; ++l) lcls[(size_t) l] = (l < 3 || l >= 10) ? 1 : (l == 5 ? 2 : 0);
            f.protected_experts.assign(f.usage.size(), 0);
            for (size_t i = 0; i < f.usage.size(); i += 17) f.protected_experts[i] = 1;
            SwapRankInput in = f.input();
            in.layer_class = lcls;
            in.peer_bw_share = (t % 3 == 0) ? 0.378f : (t % 3 == 1 ? 0.50f : 0.77f);
            in.window_tokens = (t % 2 == 0) ? 4.0f : 1.0f;
            (void) ranker.across(in, 16, 32, 32, out);
            if (!check_cond(out.size() <= 32, "cap respected")) return 1;
            std::vector<uint8_t> used_in(f.usage.size(), 0), used_out(f.usage.size(), 0);
            for (const Swap& s : out) {
                if (!check_cond(lcls[(size_t) s.layer] == lcls[(size_t) s.lout],
                                "cross-layer swap stayed inside blob-size class")) return 1;
                const size_t ii = (size_t) s.layer * (size_t) f.experts + (size_t) s.in;
                const size_t io = (size_t) s.lout * (size_t) f.experts + (size_t) s.out;
                if (!check_cond(!f.protected_experts[ii] && !f.protected_experts[io],
                                "protected experts excluded")) return 1;
                if (!check_cond(f.res[ii] < 0 && f.res[io] >= 0, "valid residency directions")) return 1;
                if (!check_cond(!used_in[ii] && !used_out[io], "no duplicate in/out")) return 1;
                used_in[ii] = 1;
                used_out[io] = 1;
            }
        }
    }

    // 2. Lagging-layer peer -> main promotion uses ONLY non-lagging donor layers in the same blob-size class.
    {
        // 4 layers, 16 experts: L0 (class 1, lagging), L1 (class 1, ALSO lagging),
        // L2 (class 0, non-lagging, WRONG class), L3 (class 1, non-lagging donor).
        Fixture f(4, 16);
        f.peer.assign(f.usage.size(), -1);
        std::vector<int32_t> lcls = {1, 1, 0, 1};
        // L0 & L1 (lagging): 2 main experts (usage 4 each = 8), 6 peer experts (usage 5 each = 30 -> 79% peer >> 38%).
        for (int l : {0, 1}) {
            for (int e = 0; e < 2; ++e) { f.res[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = 4.0f; }
            for (int e = 2; e < 8; ++e) { f.peer[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = 5.0f; }
        }
        // L2 (class 0, non-lagging donor with 0-usage cold main slots - must NOT be used by class 1).
        for (int e = 0; e < 8; ++e) { f.res[(size_t) (2 * 16 + e)] = 2 * 16 + e; f.usage[(size_t) (2 * 16 + e)] = e < 4 ? 10.0f : 0.0f; }
        for (int e = 8; e < 12; ++e) { f.peer[(size_t) (2 * 16 + e)] = 2 * 16 + e; f.usage[(size_t) (2 * 16 + e)] = 1.0f; }
        // L3 (class 1, non-lagging donor: 80% main, 20% peer << 38%, with cold main victims at e=4..7).
        for (int e = 0; e < 8; ++e) { f.res[(size_t) (3 * 16 + e)] = 3 * 16 + e; f.usage[(size_t) (3 * 16 + e)] = e < 4 ? 10.0f : 0.5f; }
        for (int e = 8; e < 12; ++e) { f.peer[(size_t) (3 * 16 + e)] = 3 * 16 + e; f.usage[(size_t) (3 * 16 + e)] = 2.0f; }

        SwapRanker ranker;
        std::vector<Swap> out;
        SwapRankInput in = f.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.378f;
        in.window_tokens = 1.0f;
        (void) ranker.across(in, 16, 16, 32, out);
        if (!check_cond(!out.empty(), "lagging class-1 layers emit peer promotions")) return 1;
        for (const Swap& s : out) {
            if (!check_cond(s.lag_promo, "swap marked as lag_promo")) return 1;
            if (!check_cond(s.layer == 0 || s.layer == 1, "only lagging layers promoted")) return 1;
            if (!check_cond(s.lout == 3, "victims drawn strictly from same-class non-lagging donor L3")) return 1;
        }
    }

    // 3. Fast-peer / non-lagging no-op: when peer holds 65% of traffic on a 77%-BW peer, zero peer promotions occur.
    {
        Fixture f(4, 16);
        f.peer.assign(f.usage.size(), -1);
        std::vector<int32_t> lcls = {0, 0, 0, 0};
        for (int l = 0; l < 4; ++l) {
            for (int e = 0; e < 4; ++e) { f.res[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = 2.0f; }
            for (int e = 4; e < 8; ++e) { f.peer[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = 3.7f; }
        }
        SwapRanker ranker;
        std::vector<Swap> out;
        SwapRankInput in = f.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.77f;   // faster peer (e.g. slow main + fast peer)
        (void) ranker.across(in, 16, 16, 32, out);
        if (!check_cond(out.empty(), "non-lagging faster peer produces zero promotions")) return 1;
        (void) ranker.by_layer(in, 0.0f, 16, 32, out);
        if (!check_cond(out.empty(), "by_layer also produces zero promotions on non-lagging faster peer")) return 1;
    }

    // 4. CPU-miss priority over lag-driven peer promotions when swap cap is tight.
    {
        Fixture f(2, 16);
        f.peer.assign(f.usage.size(), -1);
        std::vector<int32_t> lcls = {0, 0};
        // L0 lagging (peer heavy) + 2 hot CPU misses (usage 6.0).
        for (int e = 0; e < 2; ++e) { f.res[(size_t) e] = e; f.usage[(size_t) e] = 2.0f; }
        for (int e = 2; e < 8; ++e) { f.peer[(size_t) e] = e; f.usage[(size_t) e] = 10.0f; }
        f.usage[10] = 6.0f;
        f.usage[11] = 6.0f;
        // L1 non-lagging donor with 2 cold main victims.
        for (int e = 0; e < 6; ++e) { f.res[(size_t) (16 + e)] = 16 + e; f.usage[(size_t) (16 + e)] = e < 4 ? 10.0f : 0.0f; }
        SwapRanker ranker;
        std::vector<Swap> out;
        SwapRankInput in = f.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.378f;
        (void) ranker.across(in, 2, 2, 4, out);
        if (!check_cond(out.size() == 2, "cap=2 filled")) return 1;
        for (const Swap& s : out) {
            if (!check_cond(!s.lag_promo && (s.in == 10 || s.in == 11),
                            "CPU misses strictly beat peer promotions under tight cap")) return 1;
        }
    }

    // 5. Multi-round convergence without oscillation / ping-ponging.
    {
        Fixture f(2, 24);
        f.peer.assign(f.usage.size(), -1);
        std::vector<int32_t> lcls = {0, 0};
        // L0 starts starved on main (2 main, 10 peer), L1 starts heavy on main (10 main, 2 peer).
        for (int e = 0; e < 12; ++e) {
            f.usage[(size_t) e] = 4.0f;
            if (e < 2) f.res[(size_t) e] = e; else f.peer[(size_t) e] = e;
            f.usage[(size_t) (24 + e)] = (e < 6) ? 6.0f : 1.0f;
            if (e < 10) f.res[(size_t) (24 + e)] = 24 + e; else f.peer[(size_t) (24 + e)] = 24 + e;
        }
        SwapRanker ranker;
        std::vector<Swap> out;
        int rounds_active = 0;
        for (int r = 0; r < 16; ++r) {
            SwapRankInput in = f.input();
            in.layer_class = lcls;
            in.peer_bw_share = 0.378f;
            in.max_lag_promos = 2;
            (void) ranker.across(in, 8, 8, 16, out);
            if (out.empty()) break;
            ++rounds_active;
            for (const Swap& s : out) {
                const size_t ii = (size_t) s.layer * 24 + (size_t) s.in;
                const size_t io = (size_t) s.lout * 24 + (size_t) s.out;
                const int32_t mslot = f.res[io];
                const int32_t pslot = f.peer[ii];
                f.res[io] = -1; f.res[ii] = mslot;
                f.peer[ii] = -1; f.peer[io] = pslot;
            }
        }
        if (!check_cond(rounds_active > 0 && rounds_active < 10 && out.empty(),
                        "lag feedback converges cleanly and stops without oscillating")) return 1;
    }

    // 6. Explicit measured layer_peer_lag override.
    {
        Fixture f(2, 16);
        f.peer.assign(f.usage.size(), -1);
        std::vector<int32_t> lcls = {0, 0};
        for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < 4; ++e) { f.res[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = e < 2 ? 5.0f : 0.5f; }
            for (int e = 4; e < 8; ++e) { f.peer[(size_t) (l * 16 + e)] = l * 16 + e; f.usage[(size_t) (l * 16 + e)] = 4.0f; }
        }
        std::vector<float> lag = {120.0f, 0.0f};   // only L0 measured lagging
        SwapRanker ranker;
        std::vector<Swap> out;
        SwapRankInput in = f.input();
        in.layer_class = lcls;
        in.layer_peer_lag = lag;
        (void) ranker.across(in, 8, 8, 16, out);
        if (!check_cond(!out.empty(), "explicit layer_peer_lag triggers promotion")) return 1;
        for (const Swap& s : out) {
            if (!check_cond(s.lag_promo && s.layer == 0 && s.lout == 1,
                            "explicit lag promotes L0 from non-lagging L1")) return 1;
        }
    }

    // 7. Elastic KV peer_take pooling respects exact blob-size classes (never crosses mismatched classes).
    {
        // 4 layers x 8 experts: L0 & L1 share class 0 (small), L2 is class 1 (large), L3 is class 2 (medium).
        constexpr int64_t L = 4, E = 8;
        std::vector<int32_t> lcls = {0, 0, 1, 2};
        std::vector<int32_t> pres((size_t) (L * E), -1);
        std::vector<float> usage((size_t) (L * E), 0.0f);
        std::vector<int32_t> rank((size_t) (L * E), 100);
        // Peer holds cold class-0 slots on L0 (slots 0,1) and one hot class-1 slot on L2 (slot 2).
        pres[0 * E + 0] = 0; usage[0 * E + 0] = 0.5f;
        pres[0 * E + 1] = 1; usage[0 * E + 1] = 0.6f;
        pres[2 * E + 0] = 2; usage[2 * E + 0] = 10.0f;
        // Evicted from CUDA0: a hot class-1 expert (L2 e=1, u=5.0 - colder than L2's peer slot, hotter than L0's),
        // a hot class-2 expert (L3 e=0, u=9.0 - no class-2 peer slot at all), and a hot class-0 expert (L1 e=2, u=4.0).
        usage[2 * E + 1] = 5.0f;
        usage[3 * E + 0] = 9.0f;
        usage[1 * E + 2] = 4.0f;
        std::vector<int32_t> off = {2 * (int32_t) E + 1, 3 * (int32_t) E + 0, 1 * (int32_t) E + 2};
        const auto due = basalt::models::qwen4exp::serve::plan_peer_take(L, E, off, pres, usage, rank, true, lcls);
        if (!check_cond(due.size() == 1, "peer_take only pairs same-class experts")) return 1;
        if (!check_cond(due[0][0] == 0 && due[0][1] == 0 && due[0][2] == 1 * E + 2,
                        "class-0 L1 expert takes coldest class-0 L0 peer slot; L2/L3 do not enter L0's smaller slots"))
            return 1;
        // With empty layer_class, falls back to per-layer pooling (no cross-layer pairing at all).
        const auto due_fallback = basalt::models::qwen4exp::serve::plan_peer_take(L, E, off, pres, usage, rank, true, {});
        if (!check_cond(due_fallback.empty(), "peer_take falls back to per-layer pooling when layer_class is omitted"))
            return 1;
    }

    // 8. 3-GPU merged peer residency and aggregate vs single-peer BW shares.
    {
        // 8a. SwapRankSnapshot detects xpeer0 changes encoded as (1 << 20) | slot.
        Fixture f(2, 16);
        f.peer.assign(f.usage.size(), -1);
        f.peer[0] = (1 << 20) | 3;
        basalt::models::qwen4exp::serve::SwapRankSnapshot snap;
        SwapRankInput in0 = f.input();
        snap.take(in0);
        if (!check_cond(snap.matches(in0), "snapshot matches unchanged merged peer table")) return 1;
        f.peer[1] = (1 << 20) | 4;
        if (!check_cond(!snap.matches(f.input()), "snapshot detects xpeer0 residency change")) return 1;

        // 8b. CPU misses strictly beat xpeer0 experts under a tight cap, while ultra-hot xpeer0 experts still
        // promote in Stage 1 when max_peer_bw_share <= 0.55 even though aggregate peer_bw_share == 0.55.
        Fixture f2(2, 16);
        f2.peer.assign(f2.usage.size(), -1);
        std::vector<int32_t> lcls = {0, 0};
        // L0: 4 main (u=2 each = 8), 4 peer0/xpeer0 (u=2.45 each = 9.8 -> 55% peer share), plus 2 hot CPU misses (u=6).
        for (int e = 0; e < 4; ++e) { f2.res[(size_t) e] = e; f2.usage[(size_t) e] = 2.0f; }
        for (int e = 4; e < 8; ++e) { f2.peer[(size_t) e] = (1 << 20) | e; f2.usage[(size_t) e] = 2.45f; }
        f2.usage[10] = 6.0f;
        f2.usage[11] = 6.0f;
        // L1: same balanced 55% peer share, plus 2 cold main victims (u=0.0).
        for (int e = 0; e < 6; ++e) { f2.res[(size_t) (16 + e)] = 16 + e; f2.usage[(size_t) (16 + e)] = e < 4 ? 2.0f : 0.0f; }
        for (int e = 6; e < 10; ++e) { f2.peer[(size_t) (16 + e)] = (1 << 20) | e; f2.usage[(size_t) (16 + e)] = 2.45f; }
        SwapRanker ranker;
        std::vector<Swap> out;
        SwapRankInput in = f2.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.55f;
        in.max_peer_bw_share = 0.378f;
        (void) ranker.across(in, 2, 2, 4, out);
        if (!check_cond(out.size() == 2, "3-GPU cap=2 filled")) return 1;
        for (const Swap& s : out)
            if (!check_cond(!s.lag_promo && (s.in == 10 || s.in == 11),
                            "3-GPU CPU misses beat xpeer0 experts under tight cap")) return 1;

        // With no CPU misses, balanced 55% aggregate share produces zero lag promos; ultra-hot xpeer0 expert
        // (u=20 -> u-10=10 >> 0) promotes in Stage 1 because max_peer_bw_share (0.378) <= 0.55.
        f2.usage[10] = 0.0f;
        f2.usage[11] = 0.0f;
        in = f2.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.55f;
        in.max_peer_bw_share = 0.378f;
        (void) ranker.across(in, 8, 8, 16, out);
        if (!check_cond(out.empty(), "balanced 55% aggregate peer share emits zero lag promos")) return 1;
        f2.peer[12] = (1 << 20) | 12;
        f2.usage[12] = 20.0f;
        in = f2.input();
        in.layer_class = lcls;
        in.peer_bw_share = 0.55f;
        in.max_peer_bw_share = 0.378f;
        (void) ranker.across(in, 8, 8, 16, out);
        if (!check_cond(!out.empty() && !out[0].lag_promo && out[0].in == 12,
                        "ultra-hot xpeer0 expert promotes in Stage 1 when each peer is slower than main")) return 1;

        // 8c. Starved 75% peer layer draws victims strictly from non-lagging <35.75% same-class donor and converges.
        Fixture f3(2, 24);
        f3.peer.assign(f3.usage.size(), -1);
        for (int e = 0; e < 12; ++e) {
            f3.usage[(size_t) e] = 4.0f;
            if (e < 3) f3.res[(size_t) e] = e; else f3.peer[(size_t) e] = (1 << 20) | e;   // 75% peer
            f3.usage[(size_t) (24 + e)] = (e < 6) ? 6.0f : 1.0f;
            if (e < 9) f3.res[(size_t) (24 + e)] = 24 + e; else f3.peer[(size_t) (24 + e)] = (1 << 20) | e; // 3/42 = 7.1% peer
        }
        int rounds_active = 0;
        for (int r = 0; r < 16; ++r) {
            SwapRankInput in3 = f3.input();
            in3.layer_class = lcls;
            in3.peer_bw_share = 0.55f;
            in3.max_peer_bw_share = 0.378f;
            in3.max_lag_promos = 2;
            (void) ranker.across(in3, 8, 8, 16, out);
            if (out.empty()) break;
            ++rounds_active;
            for (const Swap& s : out) {
                if (!check_cond(s.lag_promo && s.layer == 0 && s.lout == 1,
                                "3-GPU lag promo draws strictly from non-lagging same-class donor")) return 1;
                const size_t ii = (size_t) s.layer * 24 + (size_t) s.in;
                const size_t io = (size_t) s.lout * 24 + (size_t) s.out;
                const int32_t mslot = f3.res[io];
                const int32_t pslot = f3.peer[ii];
                f3.res[io] = -1; f3.res[ii] = mslot;
                f3.peer[ii] = -1; f3.peer[io] = pslot;
            }
        }
        if (!check_cond(rounds_active > 0 && rounds_active < 10 && out.empty(),
                        "3-GPU lag feedback converges cleanly without oscillation")) return 1;
    }

    std::printf("tier rank: class-aware and peer-lag feedback tests passed\n");
    return 0;
}
