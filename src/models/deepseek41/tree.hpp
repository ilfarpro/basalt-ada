#pragma once
// src/models/deepseek41/tree.hpp - fork windows: a verify window whose chain gets one alternative row.
//
// The DSpark head leaves a runner-up candidate per drafted row (dspark.hpp DsparkDraft::alt). When the window's
// chain is likely to be cut short, the session verifies one extra row: the alternative token of the shallowest
// draft whose runner-up is within reach, riding on the accepted prefix of its parent. A cut chain costs the whole
// rest of the window; one more row of a width-8 window is marginal on the decode path, and the cliff of acceptance
// sits at the chain's second position.
//
// Enabled by BASALT_DS41_TREE = the minimum runner-up probability ratio (0.05 .. 1.0); unset or 0: chain windows.
//
// STATUS: closed, not merged. Measured on the four-card Ada rig (ABBA, greedy gate green, --diag-tier-frozen):
// the alternative is built for 0.26% of windows (the draft head is overconfident - its runner-up rarely reaches
// even 5% of the top token) and wins 27% of those, worth ~+0.1% of tokens; the runner-up pass costs 0.1-2.5%
// every window, and the decode here is PCIe/expert-streaming bound (~30 tok/s, ~38 ms windows) so draft gains
// cannot pay it back. Revisit only when decode turns draft-bound: smaller MoE, fatter cards, short contexts.
#include <cstdlib>

#include <cstdint>

#include "basalt/kernels/dense_ops.hpp"  // kernels::DraftTree

namespace basalt::models::deepseek41 {

struct DsparkDraft;

/// The fork windows' minimum runner-up ratio, read once per process; 0: fork windows off.
inline float ds41_tree_ratio() {
    static const float v = [] {
        const char* e = std::getenv("BASALT_DS41_TREE");
        const float r = e ? std::strtof(e, nullptr) : 0.f;
        return r > 0.f && r <= 1.f ? r : 0.f;
    }();
    return v;
}

/// Build a fork window's tree from a verify window `window[0 .. t)` (row 0 the anchor) and the session's last draft.
/// Rows 0 .. n_chain are the window's chain, one alternative row rides on the first draft whose runner-up qualifies
/// (depth = its position, parent = the chain node before it). Qualifying means: the runner-up differs from the
/// chain's token and its ratio reaches `min_ratio`. A group the alternative's position closes lands in the virtual
/// rows during the window; the settle copies it into the cache when the alternative is accepted (see
/// KernelOps::compact_tree). Fills `tree` and `alt_row`; returns false when no draft qualifies.
bool build_fork_tree(const int32_t* window, int t, int64_t pos, const DsparkDraft& d, kernels::DraftTree& tree,
                     int& alt_row, float min_ratio);

}  // namespace basalt::models::deepseek41
