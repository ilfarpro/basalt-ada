#pragma once

#include "common.hpp"
#include "layout.hpp"
#include "peer_balance.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// A peer group buffer: gate/up of up to kPeerLaunchExperts experts and a zeroed tail, then from this offset their down
// matrices, a zeroed tail and the NVFP4 scale tails (peer_scales).
inline size_t peer_down_at(const MmqPlan& mp) { return al256((size_t) kPeerLaunchExperts * mp.gu_max + MMQ_TAIL); }
inline float* peer_scales(uint8_t* grp_d) {
    return (float*) (grp_d + (size_t) kPeerLaunchExperts * mmq_plan().d_max + MMQ_TAIL);
}

// Persistent lightweight thread pool that sums N-1 peer BF16 host_acc buffers into the first peer's slice in FP32.
struct HostReducer {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool quit = false;
    uint64_t gen = 0;
    int pending = 0;
    uint16_t* dst = nullptr;
    const uint16_t* const* srcs = nullptr;
    int n_src = 0;
    size_t n_elems = 0;

    explicit HostReducer(int n_threads);
    ~HostReducer();
    HostReducer(const HostReducer&) = delete;
    HostReducer& operator=(const HostReducer&) = delete;

    void reduce_slice_bf16(uint16_t* dst_p, const uint16_t* const* srcs_p, int n_src_p, size_t n_elems_p);
};

// multi-GPU: every peer GPU's share of a prompt chunk's MMQ experts, over prefill::PeerShare with a single shared
// activation broadcast and pipelined host-side FP32 reduction when 2+ peers reduce.
struct MultiPeerPrefill {
    struct PeerCard {
        core::PeerExperts* peer = nullptr;
        int dev = -1;
        double link_gbps = 0.0;
        double sm_hz = 0.0;
        std::unique_ptr<PeerShare> share;
        uint16_t* host_acc_bf16 = nullptr;      // portable pinned [T_max, N] BF16 (allocated for every peer)
        std::vector<cudaEvent_t> slice_ev;      // peer-side event per kPeerReduceSlice
        std::vector<void*> slice_ev_ptrs;       // parallel void* array for PeerShare::Reduce::host_slice_events
    };

    std::vector<PeerCard> cards;
    int main_dev = 0;
    int64_t T_max = 0, routed_T_max = 0, cap_rows = 0;
    int64_t n_embd = 0, n_ff = 0, k_used = 0;
    double main_link_gbps = 0.0, main_sm_hz = 0.0;

    // Shared main-GPU broadcast and reduced-sum upload resources.
    cudaStream_t s_bcast = nullptr, s_upload = nullptr;
    cudaEvent_t ev_x = nullptr, ev_xq = nullptr, ev_upload_done = nullptr;
    void* dxq = nullptr;       // main GPU: q8_bytes(2048, n_embd)
    void* hxq = nullptr;       // portable pinned: q8_bytes(T_max, n_embd)
    float* hw = nullptr;       // portable pinned: T_max * k_used * sizeof(float)

    std::unique_ptr<HostReducer> reducer;   // created only when cards.size() >= 2

    MultiPeerPrefill() = default;
    ~MultiPeerPrefill();
    MultiPeerPrefill(const MultiPeerPrefill&) = delete;
    MultiPeerPrefill& operator=(const MultiPeerPrefill&) = delete;
};

// Exact q8_1 activation payload bytes PeerShare::run transfers per layer (excluding mmq::q8_bytes's 18 KiB allocation tail).
inline uint64_t peer_act_payload_bytes(int64_t tokens, int64_t n_embd) {
    return (uint64_t) tokens * (uint64_t) (mmq::q8_bytes(1, n_embd) - mmq::q8_bytes(0, n_embd));
}

// Copies a blob from the peer card's memory to the primary through pinned host buffers with only asynchronous calls:
// the peer's device-to-host copies run ahead of the primary's host-to-device ones, and no host thread blocks in a
// synchronous staged peer copy.
struct PeerStage {
    // a failed call here would let a buffer be reused early and corrupt weights silently: stop instead
    static void must(cudaError_t e, const char* what);
    static constexpr int kBufs = 16;
    uint8_t* buf[kBufs] = {};
    cudaEvent_t d2h[kBufs] = {}, h2d[kBufs] = {};
    cudaStream_t stream = nullptr;
    int dev = -1, primary_dev = -1, n = 0;
    bool ok = false;
    size_t bytes = 0;
    bool setup(int peer_dev, size_t blob_bytes);
    // queue `src` (on the peer) into `dst` (on the current device) behind `copy_stream`'s earlier work
    void copy(void* dst, const void* src, size_t nbytes, cudaStream_t copy_stream);
    void release();
    ~PeerStage() { release(); }
};

}  // namespace basalt::prefill
