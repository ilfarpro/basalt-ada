// src/kernels/cuda/fitq_dense_tiled.cu - Launch wrappers for sm_89 block-tiled INT8 MMA FITQ 2.0 prefill GEMM.
#include "fitq_dense_tiled.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {
namespace {

template <int CodeIdx, bool Plain8>
__global__ void __launch_bounds__(256, 2) fitq_dense_tiled_128_kernel(FitqDenseRowsArgs a) {
    fitq_dev::fitq_dense_tiled_stage<CodeIdx, Plain8, 128, 4>(a);
}

template <int CodeIdx, bool Plain8>
__global__ void __launch_bounds__(128, 2) fitq_dense_tiled_64_kernel(FitqDenseRowsArgs a) {
    fitq_dev::fitq_dense_tiled_stage<CodeIdx, Plain8, 64, 2>(a);
}

template <typename Fn>
void ensure_carveout(Fn fn, uint32_t& dev_mask) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    if (dev_mask & (1u << dev)) return;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
        cudaGetLastError();
    }
    dev_mask |= (1u << dev);
}

template <int CodeIdx, bool Plain8>
void launch_tiled(const FitqDenseRowsArgs& a, cudaStream_t s) {
    static uint32_t mask_128 = 0;
    static uint32_t mask_64 = 0;
    const int bands_per_group = a.n_out / 16;
    const int m_blocks = a.n_groups * ((bands_per_group + 3) / 4);
    const int n128 = (a.T + 127) / 128;
    if (a.T >= 128 && m_blocks * n128 >= 120) {
        ensure_carveout(fitq_dense_tiled_128_kernel<CodeIdx, Plain8>, mask_128);
        const dim3 grid((unsigned) m_blocks, (unsigned) n128);
        launch_pdl(fitq_dense_tiled_128_kernel<CodeIdx, Plain8>, grid, dim3(256), 0, s, a);
    } else {
        ensure_carveout(fitq_dense_tiled_64_kernel<CodeIdx, Plain8>, mask_64);
        const dim3 grid((unsigned) m_blocks, (unsigned) ((a.T + 63) / 64));
        launch_pdl(fitq_dense_tiled_64_kernel<CodeIdx, Plain8>, grid, dim3(128), 0, s, a);
    }
}

}  // namespace

bool fitq_launch_dense_tiled(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T < 64) return false;
    cudaStream_t s = (cudaStream_t) stream;
    if (type == cpu::kFitqPlain8) {
        launch_tiled<0, true>(a, s);
        return true;
    }
    switch (type - cpu::kFitqTypeBase) {
#define CASE_TILED(I) case I: launch_tiled<I, false>(a, s); return true;
        CASE_TILED(0)  CASE_TILED(1)  CASE_TILED(2)  CASE_TILED(3)  CASE_TILED(4)
        CASE_TILED(5)  CASE_TILED(6)  CASE_TILED(7)  CASE_TILED(8)  CASE_TILED(9)
        CASE_TILED(10) CASE_TILED(11) CASE_TILED(12) CASE_TILED(13) CASE_TILED(14)
#undef CASE_TILED
        default: return false;
    }
}

}  // namespace basalt::kernels
