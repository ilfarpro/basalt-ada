#include "models/qwen4exp/load/tier_balance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {
using basalt::models::qwen4exp::engine_local::TierBalanceInput;
using basalt::models::qwen4exp::engine_local::TierBalanceResult;
using basalt::models::qwen4exp::engine_local::balance_expert_tiers;
using basalt::models::qwen4exp::engine_local::balance_peer_cards;
using basalt::models::qwen4exp::engine_local::tier_balance_detail::align_slot_bytes;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "tier_balance_test:%d: check failed: %s\n", __LINE__, #cond);  \
            return false;                                                                       \
        }                                                                                       \
    } while (0)

// Build a deterministic synthetic profile with early flat layers and late peaked layers so the test never depends on
// external files being in the current working directory.
void make_synthetic_profile(int64_t L, int64_t E, std::vector<std::pair<int32_t, int32_t>>& pairs) {
    struct Item { double score; int32_t l, e; };
    std::vector<Item> items;
    items.reserve((size_t) (L * E));
    for (int32_t l = 0; l < L; ++l) {
        // Early layers flat (alpha ~ 0.25), late layers peaked (alpha ~ 1.4).
        const double t = L > 1 ? (double) l / (double) (L - 1) : 0.0;
        const double alpha = 0.25 + 1.15 * t;
        double sum = 0.0;
        std::vector<double> w((size_t) E);
        for (int32_t e = 0; e < E; ++e) {
            w[(size_t) e] = 1.0 / std::pow((double) (e + 1), alpha);
            sum += w[(size_t) e];
        }
        for (int32_t e = 0; e < E; ++e) items.push_back({w[(size_t) e] / sum, l, e});
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.l != b.l ? a.l < b.l : a.e < b.e;
    });
    pairs.clear();
    pairs.reserve(items.size());
    for (const Item& it : items) pairs.emplace_back(it.l, it.e);
}

bool read_prof_if_present(const std::string& path, int64_t& L, int64_t& E,
                          std::vector<std::pair<int32_t, int32_t>>& pairs) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[5] = {};
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof hdr)) return false;
    L = (int64_t) hdr[1];
    E = (int64_t) hdr[2];
    const uint32_t n = hdr[4];
    pairs.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t le[2] = {};
        if (!f.read(reinterpret_cast<char*>(le), sizeof le)) return false;
        pairs[i] = {(int32_t) le[0], (int32_t) le[1]};
    }
    return true;
}

bool verify_invariants(const TierBalanceInput& in, const TierBalanceResult& res, int64_t expected_total_gpu) {
    const size_t n = in.profile.size();
    const size_t C = in.card_room.size();
    CHECK(res.applied);
    CHECK(res.owner.size() == n);
    CHECK(res.ordered.size() == n);
    CHECK(res.card_count.size() == C);
    CHECK(res.card_bytes.size() == C);
    CHECK(res.balanced_cost <= res.baseline_cost + 1e-12);

    // Every original (layer, expert) pair appears exactly once in ordered.
    std::vector<int32_t> orig_rank((size_t) (in.n_layers * in.n_expert), -1);
    for (size_t i = 0; i < n; ++i) {
        const size_t flat = (size_t) in.profile[i].first * (size_t) in.n_expert + (size_t) in.profile[i].second;
        orig_rank[flat] = (int32_t) i;
    }
    std::vector<uint8_t> seen((size_t) (in.n_layers * in.n_expert), 0);
    for (size_t i = 0; i < n; ++i) {
        const size_t flat = (size_t) res.ordered[i].first * (size_t) in.n_expert + (size_t) res.ordered[i].second;
        CHECK(!seen[flat]);
        seen[flat] = 1;
    }

    // Card byte caps and exact card counts/bytes match owner[].
    std::vector<uint64_t> bytes(C, 0);
    std::vector<int64_t> cnt(C, 0);
    int64_t total_gpu = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t c = res.owner[i];
        CHECK(c >= -1 && c < (int32_t) C);
        if (c >= 0) {
            bytes[(size_t) c] += align_slot_bytes(in.layer_slot_bytes[(size_t) in.profile[i].first]);
            ++cnt[(size_t) c];
            ++total_gpu;
        }
    }
    CHECK(total_gpu == expected_total_gpu);
    for (size_t c = 0; c < C; ++c) {
        CHECK(bytes[c] == res.card_bytes[c]);
        CHECK(cnt[c] == res.card_count[c]);
        CHECK(bytes[c] <= in.card_room[c]);
    }

    // Hottest-first ordering inside main prefix, peer slice, and CPU tail.
    const size_t n_main = (size_t) res.card_count[0];
    const size_t n_gpu = (size_t) total_gpu;
    auto check_sorted_ranks = [&](size_t lo, size_t hi) -> bool {
        int32_t prev = -1;
        for (size_t i = lo; i < hi; ++i) {
            const size_t flat = (size_t) res.ordered[i].first * (size_t) in.n_expert + (size_t) res.ordered[i].second;
            const int32_t r = orig_rank[flat];
            CHECK(r > prev);
            prev = r;
        }
        return true;
    };
    CHECK(check_sorted_ranks(0, n_main));
    CHECK(check_sorted_ranks(n_main, n_gpu));
    CHECK(check_sorted_ranks(n_gpu, n));
    return true;
}

bool test_noop_cases() {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    make_synthetic_profile(8, 32, pairs);
    std::vector<uint64_t> lbytes(8, 3000000);

    // 1-GPU -> no-op.
    {
        std::vector<uint64_t> room = {300ull << 20};
        std::vector<double> bw = {736.0};
        TierBalanceInput in{8, 32, pairs, lbytes, room, bw};
        const auto res = balance_expert_tiers(in);
        CHECK(!res.applied);
    }
    // Peer has 0 room -> no-op.
    {
        std::vector<uint64_t> room = {300ull << 20, 0};
        std::vector<double> bw = {736.0, 448.0};
        TierBalanceInput in{8, 32, pairs, lbytes, room, bw};
        const auto res = balance_expert_tiers(in);
        CHECK(!res.applied);
    }
    // Main holds every expert -> peer holds 0 -> no-op.
    {
        std::vector<uint64_t> room = {2ull << 30, 2ull << 30};
        std::vector<double> bw = {736.0, 448.0};
        TierBalanceInput in{8, 32, pairs, lbytes, room, bw};
        const auto res = balance_expert_tiers(in);
        CHECK(!res.applied);
    }
    return true;
}

bool test_topologies(int64_t L, int64_t E, const std::vector<std::pair<int32_t, int32_t>>& pairs,
                     const std::vector<uint64_t>& lbytes, const char* tag) {
    // Baseline total GPU expert count helper.
    auto baseline_total = [&](const std::vector<uint64_t>& rooms) -> std::pair<int64_t, int64_t> {
        std::vector<uint64_t> blob((size_t) L);
        for (int64_t l = 0; l < L; ++l) blob[(size_t) l] = align_slot_bytes(lbytes[(size_t) l]);
        TierBalanceInput tmp{L, E, pairs, lbytes, rooms, {}};
        std::vector<int32_t> ow;
        std::vector<uint64_t> u;
        basalt::models::qwen4exp::engine_local::tier_balance_detail::baseline_assign(tmp, blob, ow, u);
        int64_t m0 = 0, tot = 0;
        for (int32_t c : ow) {
            if (c == 0) ++m0;
            if (c >= 0) ++tot;
        }
        return {m0, tot};
    };

    const uint64_t all_bytes = [&]() {
        uint64_t s = 0;
        for (const auto& pr : pairs) s += align_slot_bytes(lbytes[(size_t) pr.first]);
        return s;
    }();

    struct Case {
        const char* name;
        std::vector<double> room_frac;
        std::vector<double> bw;
        bool preserve_main_count;
    };
    const std::vector<Case> cases = {
        {"fast-main + slow-peer",     {0.13, 0.21},       {736.0, 448.0},        false},
        {"big-main + small-peer",     {0.24, 0.16},       {1008.0, 504.0},       false},
        {"symmetric two-card",        {0.13, 0.21},       {736.0, 736.0},        false},
        {"slow-main + fast-peer",     {0.13, 0.21},       {288.0, 960.0},        false},
        {"three-card heterogeneous",  {0.13, 0.21, 0.21}, {736.0, 896.0, 448.0}, false},
        {"unknown-bw equal fallback", {0.13, 0.21},       {0.0, 0.0},            false},
        {"explicit main count cap",   {0.13, 0.21},       {736.0, 448.0},        true},
    };

    for (const Case& tc : cases) {
        std::vector<uint64_t> rooms;
        for (double f : tc.room_frac) rooms.push_back((uint64_t) (f * (double) all_bytes));
        const auto [base_m0, base_tot] = baseline_total(rooms);
        TierBalanceInput in{L, E, pairs, lbytes, rooms, tc.bw, tc.preserve_main_count, 10, 4.0};
        const TierBalanceResult res = balance_expert_tiers(in);
        CHECK(verify_invariants(in, res, base_tot));
        if (tc.preserve_main_count) CHECK(res.card_count[0] >= base_m0);

        // Determinism check: a second run produces bit-identical owner and ordered vectors.
        const TierBalanceResult res2 = balance_expert_tiers(in);
        CHECK(res.owner == res2.owner);
        CHECK(res.ordered == res2.ordered);

        // Fast-main + slow-peer must strictly relieve early flat layers (L0) relative to baseline AND preserve
        // within-layer heat ordering (never displace hot experts off the faster main GPU onto the slower peer).
        if (std::string(tc.name) == "fast-main + slow-peer") {
            CHECK(res.balanced_cost < res.baseline_cost * 0.96);
            int64_t base_l0 = 0, bal_l0 = 0;
            for (size_t i = 0; i < (size_t) base_m0; ++i)
                if (pairs[i].first == 0) ++base_l0;
            for (size_t i = 0; i < pairs.size(); ++i)
                if (res.owner[i] == 0 && pairs[i].first == 0) ++bal_l0;
            CHECK(bal_l0 > base_l0);
            std::vector<int32_t> worst_main((size_t) L, -1), best_peer((size_t) L, (int32_t) pairs.size());
            for (size_t i = 0; i < pairs.size(); ++i) {
                const size_t l = (size_t) pairs[i].first;
                if (res.owner[i] == 0) worst_main[l] = (int32_t) i;
                else if (res.owner[i] > 0 && (int32_t) i < best_peer[l]) best_peer[l] = (int32_t) i;
            }
            for (size_t l = 0; l < (size_t) L; ++l)
                if (worst_main[l] >= 0 && best_peer[l] < (int32_t) pairs.size())
                    CHECK(worst_main[l] < best_peer[l]);
        }
        // Slow-main + fast-peer must achieve a large bottleneck reduction by shifting hot work onto the faster peer.
        if (std::string(tc.name) == "slow-main + fast-peer") {
            CHECK(res.balanced_cost < res.baseline_cost * 0.65);
        }
        std::printf("  [%s] %-26s: cost %.4f -> %.4f (%+.1f%%), main=%lld/%lld\n",
                    tag, tc.name, res.baseline_cost, res.balanced_cost,
                    100.0 * (res.balanced_cost / res.baseline_cost - 1.0),
                    (long long) res.card_count[0], (long long) base_tot);
    }
    return true;
}

bool test_balance_peer_cards() {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    make_synthetic_profile(24, 128, pairs);
    std::vector<uint64_t> lbytes(24, 3000000);
    for (int l = 0; l < 3; ++l) lbytes[(size_t) l] = 4200000;
    // Simulate outside_ = tail after main took 700 experts.
    std::vector<std::pair<int32_t, int32_t>> outside(pairs.begin() + 700, pairs.end());
    std::vector<uint64_t> proom = {2200ull << 20, 2200ull << 20};
    std::vector<double> pbw = {896.0, 448.0};
    // Initial round-robin 50/50 peer_owner.
    std::vector<int32_t> owner(outside.size(), -1);
    std::vector<uint64_t> used(2, 0);
    for (size_t i = 0; i < outside.size(); ++i) {
        const size_t c = i % 2;
        const uint64_t b = align_slot_bytes(lbytes[(size_t) outside[i].first]);
        if (used[c] + b <= proom[c]) {
            owner[i] = (int32_t) c;
            used[c] += b;
        }
    }
    const size_t before_held = (size_t) std::count_if(owner.begin(), owner.end(), [](int32_t c) { return c >= 0; });
    CHECK(balance_peer_cards(24, 128, outside, lbytes, proom, pbw, owner, 10, 4.0));
    const size_t after_held = (size_t) std::count_if(owner.begin(), owner.end(), [](int32_t c) { return c >= 0; });
    CHECK(before_held == after_held);
    std::vector<uint64_t> after_bytes(2, 0);
    for (size_t i = 0; i < outside.size(); ++i)
        if (owner[i] >= 0) after_bytes[(size_t) owner[i]] += align_slot_bytes(lbytes[(size_t) outside[i].first]);
    CHECK(after_bytes[0] <= proom[0] && after_bytes[1] <= proom[1]);
    return true;
}

}  // namespace

int main() {
    if (!test_noop_cases()) return 1;

    // 1. Synthetic mixed-blob profile (always runs regardless of working directory).
    {
        constexpr int64_t L = 32, E = 256;
        std::vector<std::pair<int32_t, int32_t>> pairs;
        make_synthetic_profile(L, E, pairs);
        std::vector<uint64_t> mixed((size_t) L, 2900000);
        for (int64_t l = 0; l < 3; ++l) mixed[(size_t) l] = 4200000;
        for (int64_t l = L - 3; l < L; ++l) mixed[(size_t) l] = 4200000;
        if (!test_topologies(L, E, pairs, mixed, "synth-mixed")) return 1;
        std::vector<uint64_t> uniform((size_t) L, 3000000);
        if (!test_topologies(L, E, pairs, uniform, "synth-unif")) return 1;
    }

    // 2. Real model profiles when present in repo tree.
    for (const char* path : {"data/profiles/qwen4exp-48x512.prof", "data/profiles/qwen4exp-40x256.prof"}) {
        int64_t L = 0, E = 0;
        std::vector<std::pair<int32_t, int32_t>> pairs;
        if (read_prof_if_present(path, L, E, pairs)) {
            std::vector<uint64_t> mixed((size_t) L, 2900000);
            for (int64_t l = 0; l < 3 && l < L; ++l) mixed[(size_t) l] = 4200000;
            for (int64_t l = std::max<int64_t>(0, L - 3); l < L; ++l) mixed[(size_t) l] = 4200000;
            if (!test_topologies(L, E, pairs, mixed, path)) return 1;
        }
    }

    if (!test_balance_peer_cards()) return 1;
    std::printf("tier_balance_test: all checks passed\n");
    return 0;
}
