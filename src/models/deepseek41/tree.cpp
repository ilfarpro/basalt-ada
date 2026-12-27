// src/models/deepseek41/tree.cpp - the fork windows' tree builder.
#include "models/deepseek41/tree.hpp"

#include "models/deepseek41/dspark.hpp"

namespace basalt::models::deepseek41 {
namespace {
constexpr int kMaxRows = 8;  // kernels::DraftTree holds 32 nodes; a session window stages at most kMaxT = 8 rows
}  // namespace

bool build_fork_tree(const int32_t* window, int t, int64_t pos, const DsparkDraft& d, kernels::DraftTree& tree,
                     int& alt_row, float min_ratio, const int* forbid, int n_forbid) {
    if (window == nullptr || t < 3 || min_ratio <= 0.f) return false;
    // the fork window keeps the engine's row count: the chain loses its deepest draft, the alternative takes that
    // row (the deepest drafts almost never verify anyway)
    const int n_chain = t - 2;
    // the first draft (of the drafter's own, whose runner-ups the head captured) with a candidate within reach
    const int lim = d.n < n_chain ? d.n : n_chain;
    int fork = -1;  // draft index (0-based): its position is depth fork + 1
    for (int i = 0; i < lim; ++i) {
        if (d.alt[i] < 0 || d.alt_r[i] < min_ratio) continue;
        if (d.alt[i] == window[i + 1]) continue;  // the chain already carries it
        // the alternative's position: a group it closes was written with the chain's token and cannot be rewritten
        const int64_t p1 = pos + i + 2;  // one past the alternative's position
        bool closes = false;
        for (int f = 0; f < n_forbid; ++f)
            if (forbid[f] > 1 && p1 % forbid[f] == 0) closes = true;
        if (closes) continue;
        fork = i;
        break;
    }
    if (fork < 0) return false;
    for (int r = 0; r <= n_chain; ++r) {
        tree.tokens[r] = window[r];
        tree.parent[r] = r == 0 ? -1 : r - 1;
        tree.depth[r] = r;
        tree.mask[r] = (1u << (r + 1)) - 1u;  // the chain's prefix, itself included
        tree.edge_p[r] = 1.0f;
    }
    const int a = n_chain + 1;  // rows: the anchor, the chain drafts and the alternative last
    tree.tokens[a] = d.alt[fork];
    tree.parent[a] = fork;             // the chain node the alternative branches from
    tree.depth[a] = fork + 1;          // the position the chain's draft fork occupies
    tree.mask[a] = ((1u << (fork + 1)) - 1u) | (1u << a);
    tree.edge_p[a] = d.alt_r[fork];
    tree.n_nodes = a + 1;
    alt_row = a;
    return true;
}

}  // namespace basalt::models::deepseek41
