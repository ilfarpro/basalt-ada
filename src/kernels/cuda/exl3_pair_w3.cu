// src/kernels/cuda/exl3_pair_w3.cu - the multi-rate PAIR1 products with 3 warps a block: inputs of a multiple of three 128-value blocks
// (pair_v8_warps), e.g. DeepSeek V4.1 n_ff = 2304 (nb = 18).
#include "exl3_pair_launch.cuh"

namespace basalt::kernels {
EXL3_PAIR_WARPS(3)
EXL3_PAIR_DEV_WARPS(3)
}  // namespace basalt::kernels
