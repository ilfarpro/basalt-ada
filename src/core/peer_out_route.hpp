// src/core/peer_out_route.hpp - where a launched STQ/FITQ peer share's rows go, without CUDA types.
#pragma once

namespace basalt::core {

enum class PeerOutRoute { Override, DirectOut, DmaCopy, ScatterRows };

/// The first destination rule that applies: an explicit `out_override`, a direct write into the mapped `h_out_` buffer
/// (`use_dma && direct_eligible`), the DMA copy out of `d_out_`, or a scatter into the peer's rows buffer.
inline PeerOutRoute peer_out_route(bool has_override, bool use_dma, bool direct_eligible) noexcept {
    if (has_override) return PeerOutRoute::Override;
    if (use_dma && direct_eligible) return PeerOutRoute::DirectOut;
    if (use_dma) return PeerOutRoute::DmaCopy;
    return PeerOutRoute::ScatterRows;
}

}  // namespace basalt::core
