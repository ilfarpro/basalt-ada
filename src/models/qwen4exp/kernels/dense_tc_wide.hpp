// src/models/qwen4exp/kernels/dense_tc_wide.hpp - native sm_89 wide-window (ncols > 8) dense_tc kernels.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {

enum DenseTcWideTree {
    kDtcWideTile = 0,
    kDtcWideOne = 1,
    kDtcWideS1 = 2,
    kDtcWideS2 = 3,
};

bool dense_tc_wide_ada_ok(int type, const void* w, const void* x, int n_in) noexcept;
void dense_tc_wide_ada(int type, int tree, const void* w, const void* x, float* y, int n_in, int n_out, int ncols,
                       cudaStream_t s);
void dense_tc_wide_ada_pair(int type, int tree, const void* w0, float* y0, int n_out0, const void* w1, float* y1,
                            int n_out1, const void* x, int n_in, int ncols, cudaStream_t s);

}  // namespace basalt::kernels
