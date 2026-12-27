// tests/models/qwen4exp/peer_plan_test.cpp - how a prompt layer's pinned-RAM experts are dealt between the main card and the
// second cards (host only).
#include "models/qwen4exp/prefill/peer_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <set>

using namespace basalt::prefill;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

// the bench box: an RTX 4080 SUPER main card and RTX 5060 Ti peers, an UD-Q6_K_XL pack's experts
static MultiPeerPlanIn make(int peers, int64_t T, int ram_experts) {
    MultiPeerPlanIn in;
    in.n_peers = peers;
    in.T = T;
    in.blob_bytes = 5.2e6;
    in.act_bytes = (double) T * 2880.0;
    in.link_bps.push_back(25.7e9);
    in.sm_hz.push_back(80 * 2.5e9);
    for (int p = 0; p < peers; ++p) {
        in.link_bps.push_back(14.1e9);
        in.sm_hz.push_back(36 * 2.5e9);
    }
    const int64_t each = std::max<int64_t>(1, T * in.K / in.n_expert);
    in.main_fixed_rows = 100 * each;
    in.peer_fixed_rows.assign((size_t) peers, 100 * each);
    in.can_reduce.assign((size_t) peers, 1);
    in.ram_rows.assign((size_t) ram_experts, each);
    in.main_lead_s = T >= 2048 ? 0.012 : 0.0;
    return in;
}

// the layer's time with no second card computing: its own experts (resident on the peers) come through the main card's link
static double main_only(MultiPeerPlanIn in) {
    const int peers = in.n_peers;
    for (int p = 0; p < peers; ++p) {
        in.main_fixed_rows += in.peer_fixed_rows[(size_t) p];
        in.main_fixed_bytes += 100.0 * in.blob_bytes;   // (make() gives each peer 100 experts of its own)
    }
    in.n_peers = 0;
    in.peer_fixed_rows.clear();
    in.can_reduce.clear();
    in.link_bps.resize(1);
    in.sm_hz.resize(1);
    return plan_multi_peer_layer(in).est_seconds;
}

int main() {
    for (const int64_t T : {16, 256, 2048, 6656, 8192, 16384}) {
        for (const int peers : {1, 2, 3}) {
            const MultiPeerPlanIn in = make(peers, T, 250);
            const MultiPeerPlanOut out = plan_multi_peer_layer(in);
            CHECK(out.ram_owner.size() == in.ram_rows.size());
            CHECK(out.peer_enabled.size() == (size_t) peers);
            for (const int o : out.ram_owner) CHECK(o >= -1 && o < peers);
            CHECK(out.est_seconds <= main_only(in) + 1e-9);   // never worse than the main card alone
            if (T >= 2048) {
                // every peer that joins shortens the layer
                const double e1 = plan_multi_peer_layer(make(1, T, 250)).est_seconds;
                const double e3 = plan_multi_peer_layer(make(3, T, 250)).est_seconds;
                CHECK(e3 <= e1 + 1e-9);
                CHECK(e1 < main_only(make(1, T, 250)));
            }
        }
    }
    // a long chunk: three cards' links beat one by a wide margin
    {
        const MultiPeerPlanIn in = make(3, 16384, 250);
        const MultiPeerPlanOut out = plan_multi_peer_layer(in);
        CHECK(out.est_seconds < 0.7 * main_only(in));
        int on_peer = 0;
        for (const int o : out.ram_owner) on_peer += o >= 0;
        CHECK(on_peer > 50);
        for (int p = 0; p < 3; ++p) CHECK(out.peer_enabled[(size_t) p] == 1);
    }
    // no rates, no tokens: everything stays on the main card
    {
        MultiPeerPlanIn in = make(2, 4096, 50);
        in.link_bps.clear();
        const MultiPeerPlanOut out = plan_multi_peer_layer(in);
        CHECK(std::all_of(out.ram_owner.begin(), out.ram_owner.end(), [](int o) { return o == -1; }));
        in = make(2, 0, 50);
        const MultiPeerPlanOut zero = plan_multi_peer_layer(in);
        CHECK(std::all_of(zero.ram_owner.begin(), zero.ram_owner.end(), [](int o) { return o == -1; }));
    }
    // a peer without a reduction buffer returns its rows: dearer than a reduced sum, never chosen to take fewer than it would
    {
        MultiPeerPlanIn a = make(2, 8192, 250), b = a;
        b.can_reduce.assign(2, 0);
        CHECK(plan_multi_peer_layer(b).est_seconds >= plan_multi_peer_layer(a).est_seconds - 1e-9);
    }
    // the peer's order: the RAM experts that lead, then the rest interleaved with its own
    {
        const std::vector<int32_t> home = {1, 2, 3, 4, 5, 6, 7, 8}, ram = {101, 102, 103, 104, 105, 106};
        const std::vector<int32_t> o = order_peer_experts(home, ram, 2);
        CHECK(o.size() == home.size() + ram.size());
        CHECK(o[0] == 101 && o[1] == 102);
        std::set<int32_t> got(o.begin(), o.end()), want(home.begin(), home.end());
        want.insert(ram.begin(), ram.end());
        CHECK(got == want);
        // the leading two are RAM experts, the rest alternate: no run of RAM experts longer than the plan allows
        size_t run = 0, longest = 0;
        for (size_t i = 2; i < o.size(); ++i) {
            run = o[i] >= 100 ? run + 1 : 0;
            longest = std::max(longest, run);
        }
        CHECK(longest <= 2);
        CHECK(order_peer_experts(home, {}, 12) == home);
        CHECK(order_peer_experts({}, ram, 12) == ram);
        CHECK(order_peer_experts(home, ram, 100).size() == home.size() + ram.size());
    }
    // group_size = 6: pure-RAM and pure-home contiguous blocks after the prestage lead
    {
        std::vector<int32_t> home, ram;
        for (int32_t i = 0; i < 18; ++i) home.push_back(i);
        for (int32_t i = 0; i < 30; ++i) ram.push_back(100 + i);
        const std::vector<int32_t> o = order_peer_experts(home, ram, 18, 6);
        CHECK(o.size() == home.size() + ram.size());
        std::set<int32_t> got(o.begin(), o.end()), want(home.begin(), home.end());
        want.insert(ram.begin(), ram.end());
        CHECK(got == want);
        for (size_t i = 0; i < 18; ++i) CHECK(o[i] == 100 + (int32_t) i);
        // every block of 6 after the lead is either all-home or all-RAM
        for (size_t i = 18; i < o.size(); i += 6) {
            const bool is_ram = o[i] >= 100;
            for (size_t k = 1; k < 6 && i + k < o.size(); ++k) CHECK((o[i + k] >= 100) == is_ram);
        }
    }
    // peer prestage time is clamped by main_lead_s when attention is short
    {
        MultiPeerPlanIn a = make(1, 8192, 250), b = a;
        a.main_lead_s = 0.0005;
        a.peer_prestage_experts = 18;
        b.main_lead_s = 0.0005;
        b.peer_prestage_experts = 100;
        const double ea = plan_multi_peer_layer(a).est_seconds;
        const double eb = plan_multi_peer_layer(b).est_seconds;
        CHECK(ea >= eb - 1e-12 && ea <= eb + 1e-12);
    }
    // reduce_bf16 halves accumulator transport and lowers estimated layer time at T = 16384
    {
        MultiPeerPlanIn fp32 = make(3, 16384, 250), bf16 = fp32;
        fp32.reduce_bf16 = false;
        bf16.reduce_bf16 = true;
        CHECK(plan_multi_peer_layer(bf16).est_seconds < plan_multi_peer_layer(fp32).est_seconds - 1e-6);
    }
    if (g_fail == 0) std::printf("qwen4exp_peer_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
