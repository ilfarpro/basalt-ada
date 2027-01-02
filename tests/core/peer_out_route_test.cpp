// CPU tests for where a launched STQ/FITQ peer share's rows go.
#include "core/peer_out_route.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(basalt::core::PeerOutRoute got, basalt::core::PeerOutRoute want, const char* what) {
    if (got == want) {
        std::printf("ok %s\n", what);
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

}  // namespace

int main() {
    using namespace basalt::core;

    // Regression: a direct FITQ write into h_out_map_ must not fall through into the scatter into rows_map_.
    check(peer_out_route(false, true, true), PeerOutRoute::DirectOut,
          "no override, direct eligible and DMA: rows stay in h_out_");
    check(peer_out_route(false, true, false), PeerOutRoute::DmaCopy,
          "no override, not direct eligible: DMA copies d_out_");
    check(peer_out_route(false, false, true), PeerOutRoute::ScatterRows,
          "direct eligible but not DMA: scatter writes the rows buffer");
    check(peer_out_route(false, false, false), PeerOutRoute::ScatterRows,
          "no DMA: scatter writes the rows buffer");

    // An explicit destination wins over both DMA paths.
    check(peer_out_route(true, true, true), PeerOutRoute::Override, "override beats direct eligible DMA");
    check(peer_out_route(true, true, false), PeerOutRoute::Override, "override beats DMA copy");
    check(peer_out_route(true, false, true), PeerOutRoute::Override, "override beats non-DMA rows");
    check(peer_out_route(true, false, false), PeerOutRoute::Override, "override wins without DMA");

    return g_fail == 0 ? 0 : 1;
}
