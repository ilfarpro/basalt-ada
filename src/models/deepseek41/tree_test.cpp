// src/models/deepseek41/tree_test.cpp - CPU checks for the fork windows' tree builder.
#include <cstdio>
#include <cstring>

#include "basalt/kernels/dense_ops.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/tree.hpp"

namespace {

using namespace basalt::models::deepseek41;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

DsparkDraft make_draft(int n, float alt_r, int32_t alt0 = 100) {
    DsparkDraft d;
    d.n = n > kDsparkBlock ? kDsparkBlock : n;  // a draft block never exceeds its arrays
    for (int i = 0; i < n; ++i) {
        d.token[i] = 10 + i;
        d.conf[i] = 0.9f;
        d.alt[i] = i == 0 ? alt0 : 100 + i;
        d.alt_r[i] = i == 0 ? alt_r : alt_r;
    }
    return d;
}

void test_fork_at_first_qualifier() {
    // window: anchor 1, chain 11,12,13; the drafter's row-1 runner-up qualifies
    const int32_t w[4] = {1, 11, 12, 13};
    DsparkDraft d = make_draft(3, 0.5f);
    d.alt[0] = 77;
    basalt::kernels::DraftTree t;
    int alt = -1;
    check(build_fork_tree(w, 4, 100, d, t, alt, 0.2f, nullptr, 0), "a qualifying runner-up forks");
    check(alt == 3, "the alternative takes the deepest draft's row");
    check(t.n_nodes == 4, "the fork window keeps the row count of the chain window");
    check(t.tokens[alt] == 77, "the alternative carries the runner-up");
    check(t.parent[alt] == 0, "the alternative rides on the node before its position");
    check(t.depth[alt] == 1, "the alternative sits at the fork's position");
    check(t.mask[alt] == (((1u << 1) - 1u) | (1u << 3)), "the alternative sees its prefix and itself");
    check(t.tokens[0] == 1 && t.tokens[1] == 11 && t.tokens[3] == 77, "row order: chain then alternative");
    check(t.mask[2] == 0b111u, "chain masks stay prefix masks");
}

void test_no_qualifier() {
    const int32_t w[4] = {1, 11, 12, 13};
    DsparkDraft d = make_draft(3, 0.05f);  // below the 0.2 bar
    basalt::kernels::DraftTree t;
    int alt = -1;
    check(!build_fork_tree(w, 4, 100, d, t, alt, 0.2f, nullptr, 0), "a weak runner-up keeps the window a chain");
    // every runner-up is the chain's own token
    DsparkDraft e = make_draft(3, 0.5f);
    for (int i = 0; i < 3; ++i) e.alt[i] = w[i + 1];
    check(!build_fork_tree(w, 4, 100, e, t, alt, 0.2f, nullptr, 0), "a runner-up the chain carries is no alternative");
    // only drafts past the window's chain
    DsparkDraft f = make_draft(3, 0.5f);
    for (int i = 0; i < 3; ++i) f.alt[i] = -1;
    check(!build_fork_tree(w, 4, 100, f, t, alt, 0.2f, nullptr, 0), "no captured runner-up: no fork");
}

void test_longest_window() {
    const int forbid4[1] = {4};
    // a full window of 8 rows: the chain gives 6 drafts of room and the fork fits
    int32_t w[8];
    for (int i = 0; i < 8; ++i) w[i] = 20 + i;
    DsparkDraft d = make_draft(4, 0.9f);
    basalt::kernels::DraftTree t;
    int alt = -1;
    check(build_fork_tree(w, 8, 100, d, t, alt, 0.2f, forbid4, 1), "a full window forks within the row limit");
    check(t.n_nodes == 8, "six drafts, the anchor and the alternative");
    check(alt == 7 && t.depth[alt] == 1 && t.parent[alt] == 0, "the first draft's fork rides on the anchor");
    // no captured runner-up at all: a chain window even when the chain has room
    DsparkDraft e = make_draft(4, 0.9f);
    for (int i = 0; i < 4; ++i) e.alt[i] = -1;
    check(!build_fork_tree(w, 8, 100, e, t, alt, 0.2f, forbid4, 1), "no runner-up, no fork");
}

void test_closing_positions_are_skipped() {
    // pos 102: draft 0 sits at position 103, one past it is 104: a group of 4 closes there
    int32_t w[5] = {50, 51, 52, 53, 54};
    const int forbid4[1] = {4};
    DsparkDraft d = make_draft(4, 0.9f);
    basalt::kernels::DraftTree t;
    int alt = -1;
    check(build_fork_tree(w, 5, 102, d, t, alt, 0.2f, forbid4, 1), "the fork moves past the closing position");
    check(alt == 4 && t.depth[alt] == 2, "the first non-closing draft takes the fork");
    // every candidate position closes a group: no fork at all
    DsparkDraft e = make_draft(1, 0.9f);
    check(!build_fork_tree(w, 3, 102, e, t, alt, 0.2f, forbid4, 1), "a closing-only window stays a chain");
}

}  // namespace

int main() {
    test_fork_at_first_qualifier();
    test_no_qualifier();
    test_longest_window();
    test_closing_positions_are_skipped();
    if (g_fail == 0) std::printf("ds41_tree_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
