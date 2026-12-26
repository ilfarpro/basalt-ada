// src/models/deepseek41/stq_peer_prefill.hpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer). The main card gathers the chunk's activations once and copies them over; the second card runs
// the same fused (small experts) and FP16-dequant + GEMM (large experts) products as the single-card prompt path with
// the existing kernels only, and copies each expert's rows back into the main card's row block. The split of the RAM
// experts is priced by the caller (prefill::peer_take); this class only executes what it is given.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::deepseek41 {

class StqPeerPrefill {
public:
    struct Dims {
        int main_device = 0;
        int peer_device = 1;
        int n_embd = 0;
        int n_ff = 0;
        int max_tokens = 0;               // prompt chunk cap (e.g. 4096)
        int64_t max_rows = 0;             // max total rows peer may compute in one layer
        size_t max_blob_bytes = 0;        // largest expert blob across layers
        uint64_t peer_reserve_bytes = 0;  // keep at least this free on peer after open()
        float* host_ret = nullptr;        // optional shared portable pinned return buffer (non-P2P)
        int64_t host_ret_rows = 0;        // row capacity of host_ret
        void* host_ret_free_ev = nullptr; // optional cudaEvent_t on main_device guarding host_ret reuse
    };

    struct Expert {
        const uint8_t* blob = nullptr;    // peer device ptr if on_peer, else pinned host ptr
        bool on_peer = false;
        kernels::NativeExpertLayout L{};
        uint64_t ebytes = 0;
        const int32_t* tok = nullptr;     // [n] token indices in [0, n_tokens)
        int n = 0;                        // row count (> 0)
        int64_t out_off = 0;              // row offset into dst_main (relative to dst_main)
        int pre_slot = -1;                // >= 0 when blob resides in d_pre_blobs_[pre_slot] from prefetch()
    };

    struct PrefetchItem {
        const uint8_t* host_blob = nullptr;
        uint64_t bytes = 0;
        int slot = 0;
    };

    /// Optional per-call controls for host-staged activation broadcast (non-P2P multi-peer) and peer-side FP32
    /// weighted reduction into `[n_tokens, n_embd]`.
    struct RunOptions {
        const float* w_rows = nullptr;    // [total_rows] router weights matching experts[i].tok order
        const void* h_x_src = nullptr;    // optional portable pinned host x (fp32) or x_f16 (fp16) for non-P2P H2D
        bool h_x_is_f16 = false;
        void* h_x_ready_ev = nullptr;     // cudaEvent_t recorded on main_device after h_x_src is written
        bool force_reduce = false;        // reduce into [n_tokens, n_embd] even when total_rows <= n_tokens
        int64_t reduce_min_rows = 0;      // non-forced reduction triggers only when total_rows > this (0 => n_tokens)
        int64_t host_ret_off = 0;         // row offset into shared host_ret buffer (non-P2P multi-peer)
    };

    StqPeerPrefill();
    ~StqPeerPrefill();
    StqPeerPrefill(const StqPeerPrefill&) = delete;
    StqPeerPrefill& operator=(const StqPeerPrefill&) = delete;

    /// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so open() can fit at least its smallest chunk
    /// candidate plus runtime slack after peer slot/scratch allocation overhead (0 on invalid dimensions).
    static uint64_t min_reserve_bytes(const Dims& d);

    /// Picks the largest chunk_rows in {2048, 1024, 512} (clamped to max_rows) whose exact buffer footprint plus
    /// 64 MiB fits in the peer's free VRAM beside d.peer_reserve_bytes (preferring peer-side FP32 reduction buffers
    /// when they fit, falling back cleanly without them so open() never shrinks decode slots). On tight peer VRAM or
    /// any CUDA/cuBLAS allocation failure: cleans up completely (0 leaked allocations) and returns false so callers
    /// fall back gracefully to single-GPU copy.
    bool open(const Dims& d, std::string& err);
    void close();
    bool is_open() const;

    bool can_reduce() const;
    bool can_p2p() const;
    int peer_device() const;
    void* x_done_event() const;       // cudaEvent_t recorded on copy_st_ after reading h_x_src into d_x_
    void* layer_done_event() const;   // cudaEvent_t recorded on out_st_ after peer outputs are ready
    void* ret_free_event() const;     // cudaEvent_t on main_device guarding host_ret_ptr() reuse
    void* acc_free_event() const;     // cudaEvent_t on main_device guarding P2P dev_acc_ptr() reuse
    const float* host_ret_ptr() const;
    const float* dev_acc_ptr() const;
    bool last_reduced() const;
    int64_t last_rows() const;
    int last_tokens() const;
    int pre_slots() const;
    const uint8_t* pre_blob_ptr(int slot) const;
    /// Queues opportunistic cross-layer H2D blob prefetches on `copy_st_` into `d_pre_blobs_[slot]`.
    /// Must be called while no layer is actively queueing (after wait_queued() or between chunks).
    bool prefetch(const std::vector<PrefetchItem>& items, std::string& err);

    /// Launches one layer asynchronously on an internal worker thread (one persistent worker thread created in open(),
    /// joined in close() — never spawn a fresh std::thread per layer!).
    /// `x_main` is [n_tokens][n_embd] fp32 on main_device, ready on `main_stream`.
    /// Copies `experts` metadata, all `tok` indices, and `opts.w_rows` (if any) synchronously into internal pinned
    /// staging BEFORE returning, so caller vectors may be destroyed right after `run()` returns.
    /// Writes each expert's output rows to `dst_main + e.out_off * n_embd` on main_device when `dst_main != nullptr`,
    /// or leaves results in `host_ret_ptr()` / `dev_acc_ptr()` for chunked collection after `wait_queued()` when
    /// `dst_main == nullptr`.
    /// When `x_f16_main` (or `opts.h_x_src` with `h_x_is_f16`) is non-null and every expert in `experts` uses the
    /// large FP16 GEMM path (> 24 rows), transfers pre-converted FP16 activations and gathers directly in FP16.
    bool run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
             float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main = nullptr);
    bool run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
             float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main,
             const RunOptions& opts);

    /// Waits on host only until the worker thread finishes queuing peer work & copies, without touching main_stream.
    /// Returns false with `err` if any CUDA/cuBLAS call failed on the worker.
    bool wait_queued(std::string& err);

    /// Waits on host only until the worker thread finishes queuing peer work & D2Main copies, then orders
    /// `main_stream` (on main_device) behind `layer_done_ev_` via `cudaStreamWaitEvent` (or, on non-P2P host-return,
    /// stages the contiguous host buffer back to `dst_main` on `copy_stream` or `main_stream`).
    /// Returns false with `err` if any CUDA/cuBLAS call failed on the worker.
    bool join(void* main_stream, std::string& err, void* copy_stream = nullptr);

private:
    struct Impl;
    Impl* m_ = nullptr;
};

}  // namespace basalt::models::deepseek41