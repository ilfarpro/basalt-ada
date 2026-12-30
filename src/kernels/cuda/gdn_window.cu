// src/kernels/cuda/gdn_window.cu - see include/basalt/kernels/gdn_window.hpp: one window's recurrence and its norm.
#include "gdn_window_launch.cuh"

namespace basalt::kernels {
namespace {
// one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}
}  // namespace

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 2048 || n_embd == 2560 || n_embd == 3072 || n_embd == 5120; }

#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct PairK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, false>; };
template<int MAXT, int NJ> struct PairTreeK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, true>; };
#endif
template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };

#if DM_REC_NO_CLUSTERS
static float* rec_scratch(int which, size_t n_floats, cudaStream_t s) {   // 0: raw outputs, 1: gates
    static float* buf[2] = {nullptr, nullptr};
    static size_t cap[2] = {0, 0};
    if (n_floats > cap[which]) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(s, &st);
        if (st != cudaStreamCaptureStatusNone) {
            basalt::log::error("basalt", "gdn rec scratch: cannot grow to %zu floats inside a graph capture", n_floats);
            std::exit(1);
        }
        cudaFree(buf[which]);
        if (const cudaError_t e = cudaMalloc(&buf[which], n_floats * sizeof(float)); e != cudaSuccess) {
            basalt::log::error("basalt", "gdn rec scratch: no room for %zu floats (%s)", n_floats, cudaGetErrorString(e));
            std::exit(1);
        }
        cap[which] = n_floats;
    }
    return buf[which];
}
#endif

// Pair 48 heads into one wave on 48..95 SMs, except when collecting per-block timestamps.
[[maybe_unused]] static bool pair_heads() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int previous = -1, sms = 0;
    if (dev != previous) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
        previous = dev;
    }
    return sms >= 48 && sms < 96;
}

#if !DM_REC_NO_CLUSTERS
template<int NJ>
static void launch_tree32(const DecRecArgs& a, int n_tok, dim3 grid, dim3 block, cudaStream_t s) {
    constexpr size_t smem = sizeof(RecSmem<NJ, 32>);
    static thread_local int previous = -1;   // the opt-in is per device and kernel
    int dev;
    check_gdn(cudaGetDevice(&dev), "dec_gdn_rec");
    if (dev != previous) {
        check_gdn(cudaFuncSetAttribute(rec_tree32_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "dec_gdn_rec");
        previous = dev;
    }
    launch_pdl(rec_tree32_kernel<NJ>, grid, block, smem, s, a, n_tok);
}
#endif

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
    gdn_files::load_modules();
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
#if !DM_REC_NO_CLUSTERS
    if (n_tok > kSegMaxT) {
        by_nj(a.n_embd, [&](auto nj) { launch_tree32<decltype(nj)::value>(a, n_tok, grid, block, s); });
    } else if (a.n_embd == 5120 && mapped_heads(a) == 48 && !a.stamps && pair_heads()) {
        const auto launch = [&](auto k) { launch_pdl(k, dim3(grid.x / 2), dim3(2 * S), 0, s, a, n_tok); };
        if (a.tree_parent) by_rows<PairTreeK, 20>(n_tok, launch);
        else by_rows<PairK, 20>(n_tok, launch);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    check_gdn(cudaGetLastError(), "dec_gdn_rec");
#else
    DecRecArgs b = a;
    if (!b.o) b.o = rec_scratch(0, (size_t) n_tok * mapped_heads(a) * S, s);
    if (n_tok > kSegMaxT) {
        basalt::log::error("basalt", "dec_gdn_rec: n_tok=%d > %d requires thread-block clusters (sm_90+)", n_tok, kSegMaxT);
        std::exit(1);
    }
    by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, b, n_tok); });
    check_gdn(cudaGetLastError(), "dec_gdn_rec");
    dec_gdn_rec_norm(b, n_tok, stream);
#endif
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    gdn_files::load_modules();
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    check_gdn(cudaGetLastError(), "dec_gdn_rec_norm");
}

void gdn_files::load_window() { cuda_launch::load_module<rec_norm_kernel>(); }

}  // namespace basalt::kernels
