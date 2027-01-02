// src/kernels/cuda/fitq_dense_tiled.cu - Launch wrappers for sm_89 block-tiled INT8 MMA FITQ 2.0 prefill GEMM.
#include "fitq_dense_tiled.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {
namespace {

using fitq_dev::TiledMode;

template <int CodeIdx, TiledMode Mode>
__global__ void __launch_bounds__(256, 2) fitq_dense_tiled_128_kernel(FitqDenseRowsArgs a) {
    fitq_dev::fitq_dense_tiled_stage<CodeIdx, Mode, 128, 4>(a);
}

template <int CodeIdx, TiledMode Mode>
__global__ void __launch_bounds__(128, 2) fitq_dense_tiled_64_kernel(FitqDenseRowsArgs a) {
    fitq_dev::fitq_dense_tiled_stage<CodeIdx, Mode, 64, 2>(a);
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

template <int CodeIdx, TiledMode Mode>
void launch_tiled(const FitqDenseRowsArgs& a, cudaStream_t s) {
    static uint32_t mask_128 = 0;
    static uint32_t mask_64 = 0;
    const int bands_per_group = a.n_out / 16;
    const int m_blocks = a.n_groups * ((bands_per_group + 3) / 4);
    const int n128 = (a.T + 127) / 128;
    if (a.T >= 128 && m_blocks * n128 >= 120) {
        ensure_carveout(fitq_dense_tiled_128_kernel<CodeIdx, Mode>, mask_128);
        const dim3 grid((unsigned) m_blocks, (unsigned) n128);
        launch_pdl(fitq_dense_tiled_128_kernel<CodeIdx, Mode>, grid, dim3(256), 0, s, a);
    } else {
        ensure_carveout(fitq_dense_tiled_64_kernel<CodeIdx, Mode>, mask_64);
        const dim3 grid((unsigned) m_blocks, (unsigned) ((a.T + 63) / 64));
        launch_pdl(fitq_dense_tiled_64_kernel<CodeIdx, Mode>, grid, dim3(128), 0, s, a);
    }
}

template <int CodeIdx>
void launch_decode_and_tiled_s8(const FitqDenseRowsArgs& a, void* w_s8_tmp, cudaStream_t s) {
    const int total_bands = (a.n_groups * a.n_out) / 16;
    const dim3 dgrid((unsigned) (a.n_in / 128), (unsigned) ((total_bands + 3) / 4));
    launch_pdl(fitq_dev::fitq_decode_s8_kernel<CodeIdx>, dgrid, dim3(128), 0, s,
               reinterpret_cast<const uint32_t*>(a.w), reinterpret_cast<int8_t*>(w_s8_tmp), a.n_in, total_bands);
    FitqDenseRowsArgs s8a = a;
    s8a.w = reinterpret_cast<const uint8_t*>(w_s8_tmp);
    s8a.c_eff = fitq_dev::FitqTraits<CodeIdx>::c_eff;
    launch_tiled<0, TiledMode::PreSignedS8>(s8a, s);
}

}  // namespace

bool fitq_launch_dense_tiled(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T < 64) return false;
    cudaStream_t s = (cudaStream_t) stream;
    if (type == cpu::kFitqPlain8) {
        launch_tiled<0, TiledMode::Plain8>(a, s);
        return true;
    }
    switch (type - cpu::kFitqTypeBase) {
#define CASE_TILED(I) case I: launch_tiled<I, TiledMode::Fq>(a, s); return true;
        CASE_TILED(0)  CASE_TILED(1)  CASE_TILED(2)  CASE_TILED(3)  CASE_TILED(4)
        CASE_TILED(5)  CASE_TILED(6)  CASE_TILED(7)  CASE_TILED(8)  CASE_TILED(9)
        CASE_TILED(10) CASE_TILED(11) CASE_TILED(12) CASE_TILED(13) CASE_TILED(14)
#undef CASE_TILED
        default: return false;
    }
}

bool fitq_launch_dense_tiled_s8(int type, const FitqDenseRowsArgs& a, void* w_s8_tmp, size_t w_s8_bytes, void* stream) {
    if (a.T < 256 || type == cpu::kFitqPlain8 || w_s8_tmp == nullptr) return false;
    const size_t need = (size_t) a.n_groups * (size_t) a.n_out * (size_t) a.n_in;
    if (w_s8_bytes < need) return false;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
#define CASE_S8(I) case I: launch_decode_and_tiled_s8<I>(a, w_s8_tmp, s); return true;
        CASE_S8(0)  CASE_S8(1)  CASE_S8(2)  CASE_S8(3)  CASE_S8(4)
        CASE_S8(5)  CASE_S8(6)  CASE_S8(7)  CASE_S8(8)  CASE_S8(9)
        CASE_S8(10) CASE_S8(11) CASE_S8(12) CASE_S8(13) CASE_S8(14)
#undef CASE_S8
        default: return false;
    }
}

}  // namespace basalt::kernels
