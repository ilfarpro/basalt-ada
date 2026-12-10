// src/models/qwen4exp/kernels/dec_moe_peer_kq_m0.cu - dedicated K-quant peer window kernel, MIX = false (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer_kq.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_kq_m0() { return (const void*) dm_peer_kq_kernel<false>; }
}  // namespace basalt::kernels
