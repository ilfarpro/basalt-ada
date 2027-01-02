// src/models/deepseek41/stq_peer_prefill.cpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer), with the existing CUDA kernels only: small experts (<= kFusedRows rows) run the fused
// exl3_expert_grouped over the compressed blob, large experts dequantize to FP16 and run cuBLAS GEMMs, exactly as the
// single-card prompt path does. The chunk's activations cross to the peer card once per layer; each expert's rows cross
// back into the main card's row block. One persistent worker thread queues the peer-side work so run() returns without
// blocking on the GPU; join() orders the main stream behind the peer's row copies.
//
// Every buffer is double-buffered with explicit events: the blob staging ring (copy_st_ writes, the consumer reads),
// the dequant ring (dq_st_ writes, comp_st_ reads), the output ring (comp_st_ writes, out_st_ copies back) and the
// fused-plan and token-index staging (host writes, streams read) - no in-flight staging is ever overwritten.
#include "models/deepseek41/stq_peer_prefill.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "models/deepseek41/prefill_ffn.hpp"   // gather_f32_to_f16, swiglu_interleaved_clamped_f16
#include "models/deepseek41/prefill_plan.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

using basalt::core::OnDevice;

constexpr int kFusedRows = prefillp::kStqPeerFusedRows;
constexpr int64_t kChunkCandidates[3] = {2048, 1024, prefillp::kStqPeerMinChunkRows};
constexpr uint64_t kSlackBytes = prefillp::kStqPeerSlackBytes;

// The fused plan the grouped kernel reads: one group of rows over one blob, its entries writing contiguously.
struct alignas(32) FusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

// Per-layer double-buffered plans: enough for every expert of a layer without per-expert host syncs.
constexpr size_t kFusedPlanCap = 512;
constexpr size_t kFusedPlanBytes = 2 * kFusedPlanCap * sizeof(FusedPlan);
constexpr size_t kV8PlanWords = (16 * kFusedPlanCap + 16) & ~size_t(1);
constexpr size_t kV8PlanBytes = 2 * kV8PlanWords * sizeof(uint32_t);

prefillp::StqPeerDims to_plan_dims(const StqPeerPrefill::Dims& d) {
    prefillp::StqPeerDims pd;
    pd.n_embd = d.n_embd;
    pd.n_ff = d.n_ff;
    pd.max_tokens = d.max_tokens;
    pd.max_rows = d.max_rows;
    pd.max_blob_bytes = d.max_blob_bytes;
    pd.fused_scratch_bytes =
        (d.n_embd > 0 && d.n_ff > 0)
            ? (uint64_t) std::max(basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, d.n_embd, d.n_ff),
                                  basalt::kernels::fitq_expert_scratch_bytes(kFusedRows, d.n_embd, d.n_ff))
            : 0;
    pd.fused_plan_bytes = kFusedPlanBytes + kV8PlanBytes;
    return pd;
}

}  // namespace

struct StqPeerPrefill::Impl {
    StqPeerPrefill::Dims d{};
    bool open_ = false;
    bool fp16_x_only_ = false;
    bool can_p2p_ = false;
    bool can_reduce_ = false;
    int64_t chunk_rows_ = 0;
    int main_device = 0, peer_device = 0;

    float* h_ret_ = nullptr;
    int64_t h_ret_rows_ = 0;
    bool h_ret_owned_ = false;
    cudaEvent_t ret_free_ev_ = nullptr;
    bool ret_free_ev_owned_ = false;
    cudaEvent_t acc_free_ev_ = nullptr;

    cudaStream_t copy_st_ = nullptr, dq_st_ = nullptr, comp_st_ = nullptr, out_st_ = nullptr;
    cublasHandle_t blas_ = nullptr;

    float* d_x_ = nullptr;
    float* d_acc_ = nullptr;
    float* d_w_ = nullptr;
    int32_t *d_u_tok_ = nullptr, *d_u_start_ = nullptr, *d_u_row_ = nullptr;
    float* d_u_w_ = nullptr;
    size_t u_start_cap_ = 0;
    int32_t *d_tok_ = nullptr, *d_ident_ = nullptr;
    uint16_t *d_xq1_ = nullptr, *d_xq2_ = nullptr;
    float *d_gu_ = nullptr, *d_out_[2] = {nullptr, nullptr};
    uint8_t* d_blob_[2] = {nullptr, nullptr};
    std::vector<uint8_t*> d_pre_blobs_;
    std::vector<cudaEvent_t> pre_ready_ev_, pre_free_ev_;
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    void* d_fused_scr_ = nullptr;
    FusedPlan* d_fused_plan_ = nullptr;
    FusedPlan* h_fused_plan_[2] = {nullptr, nullptr};   // pinned, kFusedPlanCap entries each
    uint32_t* d_v8_plan_ = nullptr;
    uint32_t* h_v8_plan_[2] = {nullptr, nullptr};       // pinned, kV8PlanWords each
    int64_t v8_max_rows_ = 0;
    int32_t* h_tok_[2] = {nullptr, nullptr};            // pinned
    float* h_w_[2] = {nullptr, nullptr};                // pinned, max_rows floats
    int32_t *h_u_tok_[2] = {nullptr, nullptr}, *h_u_start_[2] = {nullptr, nullptr}, *h_u_row_[2] = {nullptr, nullptr};
    float* h_u_w_[2] = {nullptr, nullptr};              // pinned, for V8Batch unique-token reduction

    cudaEvent_t x_ready_ev_ = nullptr, x_free_ev_ = nullptr, x_on_peer_ev_ = nullptr, layer_done_ev_ = nullptr;
    cudaEvent_t tok_safe_ev_[2] = {nullptr, nullptr};
    cudaEvent_t plan_safe_ev_[2] = {nullptr, nullptr};
    cudaEvent_t blob_free_ev_[2] = {nullptr, nullptr}, blob_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t dq_free_ev_[2] = {nullptr, nullptr}, dq_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t out_free_ev_[2] = {nullptr, nullptr}, out_ready_ev_[2] = {nullptr, nullptr};

    // the persistent worker thread and the one layer in flight
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_ = false, in_flight_ = false;
    std::string worker_err_;
    uint64_t tok_seq_ = 0, blob_seq_ = 0, dq_seq_ = 0, out_seq_ = 0;
    bool tok_used_[2] = {false, false}, plan_used_[2] = {false, false};

    struct Job {
        const float* x_main = nullptr;
        const uint16_t* x_f16_main = nullptr;
        const void* h_x_src = nullptr;
        void* h_x_ready_ev = nullptr;
        bool use_f16_x = false;
        bool use_host_x = false;
        bool use_host_ret = false;
        bool use_reduce = false;
        int64_t host_ret_off = 0;
        float* dst_main = nullptr;
        void* main_stream = nullptr;
        int n_tokens = 0;
        float clamp_limit = 0;
        int tok_slot = 0;
        int64_t tok_rows = 0;
        std::vector<StqPeerPrefill::Expert> experts;   // run() copies the caller's vector in synchronously
    };
    Job job_;

    std::vector<void*> dev_, pin_;   // every allocation, for a leak-free cleanup

    template <class P>
    bool dv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool pv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pin_.push_back(v);
        p = (P*) v;
        return true;
    }

    // worker_err_ is sticky until close(): the first failure is the root cause, a later CUDA call on the failed
    // context reports only a generic error, and prefill aborts the layer on the first join() failure anyway.
    bool ck(cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            if (worker_err_.empty())
                worker_err_ = std::string("deepseek41: stq peer prefill: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    void failc(const char* what) {
        if (worker_err_.empty()) worker_err_ = std::string("deepseek41: stq peer prefill: ") + what;
    }

    bool open(const StqPeerPrefill::Dims& dims, std::string& err) {
        if (open_) {
            err = "deepseek41: stq peer prefill: already open";
            return false;
        }
        d = dims;
        main_device = d.main_device;
        peer_device = d.peer_device;
        if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) {
            err = "deepseek41: stq peer prefill: invalid dimensions";
            return false;
        }
        if (main_device == peer_device) {
            err = "deepseek41: stq peer prefill: main and peer device are the same";
            return false;
        }
        size_t free_b = 0, total_b = 0;
        {
            OnDevice od(peer_device);
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                err = "deepseek41: stq peer prefill: gpu_mem_info failed on the peer card";
                return false;
            }
        }
        // Prefer enabling peer-side FP32 weighted reduction (d_acc_ + d_w_ + grouping scratch) across both FP32 and
        // half-size FP16 d_x_ before falling back without reduction so open() never shrinks decode slots.
        const uint64_t avail = free_b > d.peer_reserve_bytes ? free_b - d.peer_reserve_bytes : 0;
        const size_t n_u_start = (size_t) d.max_rows + kFusedPlanCap + 1;
        const uint64_t reduce_extra = (uint64_t) d.max_tokens * (uint64_t) d.n_embd * 4ull +
                                      (uint64_t) d.max_rows * 4ull +
                                      (uint64_t) d.max_rows * 12ull +
                                      (uint64_t) n_u_start * 4ull;
        constexpr int64_t kReduceChunkCandidates[4] = {2048, 1024, prefillp::kStqPeerMinChunkRows, 256};
        int64_t picked = 0;
        bool want_reduce = false;
        bool want_out1 = true;
        bool want_f16 = false;
        uint64_t best_need = 0;
        const prefillp::StqPeerDims pd = to_plan_dims(d);
        if (d.enable_reduce) {
            for (const bool try_f16 : {false, true}) {
                if (try_f16 && !d.allow_fp16_x) continue;
                for (const int64_t c : kReduceChunkCandidates) {
                    const uint64_t need = prefillp::stq_peer_footprint(pd, c, false, try_f16) + reduce_extra;
                    best_need = need;
                    if (need + kSlackBytes <= avail) {
                        picked = c;
                        want_reduce = true;
                        want_out1 = true;
                        want_f16 = try_f16;
                        break;
                    }
                }
                if (picked > 0) break;
                for (const int64_t c : kReduceChunkCandidates) {
                    const int64_t cr_cand = std::min<int64_t>(c, d.max_rows);
                    const uint64_t d_out1_saved = (uint64_t) cr_cand * (uint64_t) d.n_embd * 4ull;
                    const uint64_t need =
                        prefillp::stq_peer_footprint(pd, c, false, try_f16) - d_out1_saved + reduce_extra;
                    best_need = need;
                    if (need + kSlackBytes <= avail) {
                        picked = c;
                        want_reduce = true;
                        want_out1 = false;
                        want_f16 = try_f16;
                        break;
                    }
                }
                if (picked > 0) break;
            }
        }
        if (picked == 0) {
            for (const bool try_f16 : {false, true}) {
                if (try_f16 && !d.allow_fp16_x) continue;
                for (const int64_t c : kChunkCandidates) {
                    const uint64_t need = prefillp::stq_peer_footprint(pd, c, false, try_f16);
                    best_need = need;
                    if (need + kSlackBytes <= avail) {
                        picked = c;
                        want_out1 = true;
                        want_f16 = try_f16;
                        break;
                    }
                }
                if (picked > 0) break;
            }
        }
        if (picked == 0) {
            err = "deepseek41: stq peer prefill: not enough free VRAM on the peer card (free " +
                  std::to_string(free_b >> 20) + " MiB, reserve " +
                  std::to_string(d.peer_reserve_bytes >> 20) + " MiB, need " +
                  std::to_string((best_need + kSlackBytes) >> 20) + " MiB)";
            return false;
        }
        chunk_rows_ = std::min<int64_t>(picked, d.max_rows);
        fp16_x_only_ = want_f16;
        can_reduce_ = want_reduce;
        u_start_cap_ = n_u_start;

        // Peer access is opportunistic: where the cards reach each other's memory with verified P2P the copies cross
        // the link directly, elsewhere D2H into a portable pinned buffer + main-device H2D avoids CUDA's blocking non-P2P bounce path.
        can_p2p_ = core::enable_peer_access_pair(peer_device, main_device) &&
                   core::enable_peer_access_pair(main_device, peer_device);

        OnDevice od(peer_device);
        const int64_t n = d.n_embd, ff = d.n_ff, cr = chunk_rows_;
        if (!can_p2p_) {
            if (d.host_ret != nullptr && d.host_ret_rows > 0) {
                h_ret_ = d.host_ret;
                h_ret_rows_ = d.host_ret_rows;
                h_ret_owned_ = false;
            } else {
                void* v = nullptr;
                const int64_t rr = can_reduce_ ? (int64_t) d.max_tokens : d.max_rows;
                const size_t ret_bytes = (size_t) rr * (size_t) n * sizeof(float);
                if (cudaHostAlloc(&v, ret_bytes, cudaHostAllocPortable) == cudaSuccess) {
                    pin_.push_back(v);
                    h_ret_ = (float*) v;
                    h_ret_rows_ = rr;
                    h_ret_owned_ = true;
                } else {
                    cudaGetLastError();
                    h_ret_ = nullptr;
                    h_ret_rows_ = 0;
                    h_ret_owned_ = false;
                }
            }
        }
        bool ok = dv(d_x_, (size_t) d.max_tokens * (size_t) n * (fp16_x_only_ ? 2 : 4)) &&
                  dv(d_tok_, (size_t) d.max_rows * 4) && dv(d_ident_, (size_t) cr * 4) &&
                  dv(d_xq1_, (size_t) cr * (size_t) n * 2) && dv(d_xq2_, (size_t) cr * (size_t) ff * 2) &&
                  dv(d_gu_, (size_t) cr * 2 * (size_t) ff * 4) &&
                  (d.max_blob_bytes == 0 || (dv(d_blob_[0], d.max_blob_bytes) && dv(d_blob_[1], d.max_blob_bytes))) &&
                  dv(dq_gu_[0], 2 * (size_t) ff * (size_t) n * 2) && dv(dq_gu_[1], 2 * (size_t) ff * (size_t) n * 2) &&
                  dv(dq_dn_[0], (size_t) n * (size_t) ff * 2) && dv(dq_dn_[1], (size_t) n * (size_t) ff * 2) &&
                  dv(d_out_[0], (size_t) cr * (size_t) n * 4) &&
                  (!want_out1 || dv(d_out_[1], (size_t) cr * (size_t) n * 4)) &&
                  (fp16_x_only_ ||
                   (dv(d_fused_scr_, std::max(basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff),
                                              basalt::kernels::fitq_expert_scratch_bytes(kFusedRows, n, ff))) &&
                    dv(d_fused_plan_, kFusedPlanBytes) && dv(d_v8_plan_, kV8PlanBytes))) &&
                  pv(h_fused_plan_[0], kFusedPlanCap * sizeof(FusedPlan)) &&
                  pv(h_fused_plan_[1], kFusedPlanCap * sizeof(FusedPlan)) &&
                  pv(h_v8_plan_[0], kV8PlanWords * sizeof(uint32_t)) &&
                  pv(h_v8_plan_[1], kV8PlanWords * sizeof(uint32_t)) &&
                  pv(h_tok_[0], (size_t) d.max_rows * 4) &&
                  pv(h_tok_[1], (size_t) d.max_rows * 4);
        if (ok && can_reduce_) {
            ok = dv(d_acc_, (size_t) d.max_tokens * (size_t) n * 4) &&
                 dv(d_w_, (size_t) d.max_rows * 4) &&
                 dv(d_u_tok_, (size_t) d.max_rows * 4) &&
                 dv(d_u_start_, u_start_cap_ * 4) &&
                 dv(d_u_row_, (size_t) d.max_rows * 4) &&
                 dv(d_u_w_, (size_t) d.max_rows * 4) &&
                 pv(h_w_[0], (size_t) d.max_rows * 4) &&
                 pv(h_w_[1], (size_t) d.max_rows * 4) &&
                 pv(h_u_tok_[0], (size_t) d.max_rows * 4) &&
                 pv(h_u_tok_[1], (size_t) d.max_rows * 4) &&
                 pv(h_u_start_[0], u_start_cap_ * 4) &&
                 pv(h_u_start_[1], u_start_cap_ * 4) &&
                 pv(h_u_row_[0], (size_t) d.max_rows * 4) &&
                 pv(h_u_row_[1], (size_t) d.max_rows * 4) &&
                 pv(h_u_w_[0], (size_t) d.max_rows * 4) &&
                 pv(h_u_w_[1], (size_t) d.max_rows * 4);
        }
        if (ok) {
            const size_t gu_bytes = (size_t) cr * 2 * (size_t) ff * 4;
            int64_t lo = 0, hi = std::min<int64_t>(cr, 65535);
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                const size_t need = std::max(basalt::kernels::exl3_expert_scratch_bytes(mid, n, ff),
                                             basalt::kernels::fitq_expert_scratch_bytes(mid, n, ff));
                if (need <= gu_bytes) lo = mid;
                else hi = mid - 1;
            }
            v8_max_rows_ = lo;
        }
        // the fused plan's entries write contiguously: the destination rows are 0 .. chunk_rows - 1
        if (ok) {
            std::vector<int32_t> ident((size_t) cr);
            for (int64_t i = 0; i < cr; ++i) ident[(size_t) i] = (int32_t) i;
            ok = cudaMemcpy(d_ident_, ident.data(), (size_t) cr * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (ok) {
            ok = cudaStreamCreateWithFlags(&copy_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&comp_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&out_st_, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (ok) {
            cudaEvent_t* evs[] = {&x_free_ev_, &x_on_peer_ev_, &layer_done_ev_, &tok_safe_ev_[0], &tok_safe_ev_[1],
                                  &plan_safe_ev_[0], &plan_safe_ev_[1], &blob_free_ev_[0], &blob_free_ev_[1],
                                  &blob_ready_ev_[0], &blob_ready_ev_[1], &dq_free_ev_[0], &dq_free_ev_[1],
                                  &dq_ready_ev_[0], &dq_ready_ev_[1], &out_free_ev_[0], &out_free_ev_[1],
                                  &out_ready_ev_[0], &out_ready_ev_[1]};
            for (cudaEvent_t* e : evs) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            OnDevice main_od(main_device);
            ok = cudaEventCreateWithFlags(&x_ready_ev_, cudaEventDisableTiming) == cudaSuccess;
            if (ok && can_reduce_)
                ok = cudaEventCreateWithFlags(&acc_free_ev_, cudaEventDisableTiming) == cudaSuccess;
            if (ok && h_ret_ != nullptr) {
                if (d.host_ret_free_ev != nullptr) {
                    ret_free_ev_ = (cudaEvent_t) d.host_ret_free_ev;
                    ret_free_ev_owned_ = false;
                } else {
                    ok = cudaEventCreateWithFlags(&ret_free_ev_, cudaEventDisableTiming) == cudaSuccess;
                    ret_free_ev_owned_ = ok;
                }
            }
        }
        if (ok) ok = cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
        if (ok && d.max_blob_bytes > 0) {
            // Opportunistic cross-layer prefetch slots from leftover peer VRAM (never threatens core allocs or reserve).
            size_t pf_free = 0, pf_tot = 0;
            if (basalt::core::gpu_mem_info(&pf_free, &pf_tot) == cudaSuccess) {
                const uint64_t pre_keep = d.peer_reserve_bytes + kSlackBytes + (32ull << 20);
                const size_t n_pre = pf_free > pre_keep
                                         ? std::min<size_t>(16, (pf_free - pre_keep) / d.max_blob_bytes)
                                         : 0;
                for (size_t k = 0; k < n_pre; ++k) {
                    uint8_t* pb = nullptr;
                    cudaEvent_t ev_r = nullptr, ev_f = nullptr;
                    if (cudaMalloc((void**) &pb, d.max_blob_bytes) != cudaSuccess ||
                        cudaEventCreateWithFlags(&ev_r, cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming) != cudaSuccess) {
                        cudaGetLastError();
                        if (pb) cudaFree(pb);
                        if (ev_r) cudaEventDestroy(ev_r);
                        if (ev_f) cudaEventDestroy(ev_f);
                        break;
                    }
                    dev_.push_back(pb);
                    d_pre_blobs_.push_back(pb);
                    pre_ready_ev_.push_back(ev_r);
                    pre_free_ev_.push_back(ev_f);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (!ok) {
            destroy_all();
            err = "deepseek41: stq peer prefill: peer-card allocation failed";
            return false;
        }
        stop_ = false;
        in_flight_ = false;
        worker_err_.clear();
        tok_seq_ = blob_seq_ = dq_seq_ = out_seq_ = 0;
        tok_used_[0] = tok_used_[1] = plan_used_[0] = plan_used_[1] = false;
        try {
            worker = std::thread([this] { worker_loop(); });
        } catch (...) {
            destroy_all();
            err = "deepseek41: stq peer prefill: worker thread failed to start";
            return false;
        }
        open_ = true;
        return true;
    }

    void close() {
        if (!open_) return;
        {
            std::unique_lock<std::mutex> lk(mu);
            stop_ = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
        destroy_all();
        open_ = false;
    }

    void destroy_all() {
        OnDevice od(peer_device);
        if (copy_st_) cudaStreamSynchronize(copy_st_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
        if (comp_st_) cudaStreamSynchronize(comp_st_);
        if (out_st_) cudaStreamSynchronize(out_st_);
        if (x_ready_ev_ || acc_free_ev_ || (ret_free_ev_ && ret_free_ev_owned_)) {
            OnDevice main_od(main_device);
            if (x_ready_ev_) {
                cudaEventDestroy(x_ready_ev_);
                x_ready_ev_ = nullptr;
            }
            if (acc_free_ev_) {
                cudaEventDestroy(acc_free_ev_);
                acc_free_ev_ = nullptr;
            }
            if (ret_free_ev_ && ret_free_ev_owned_) {
                cudaEventDestroy(ret_free_ev_);
            }
        }
        ret_free_ev_ = nullptr;
        ret_free_ev_owned_ = false;
        cudaEvent_t evs[] = {x_free_ev_, x_on_peer_ev_, layer_done_ev_, tok_safe_ev_[0], tok_safe_ev_[1],
                             plan_safe_ev_[0], plan_safe_ev_[1], blob_free_ev_[0], blob_free_ev_[1], blob_ready_ev_[0],
                             blob_ready_ev_[1], dq_free_ev_[0], dq_free_ev_[1], dq_ready_ev_[0], dq_ready_ev_[1],
                             out_free_ev_[0], out_free_ev_[1], out_ready_ev_[0], out_ready_ev_[1]};
        for (cudaEvent_t e : evs)
            if (e) cudaEventDestroy(e);
        x_free_ev_ = x_on_peer_ev_ = layer_done_ev_ = nullptr;
        for (cudaEvent_t& e : tok_safe_ev_) e = nullptr;
        for (cudaEvent_t& e : plan_safe_ev_) e = nullptr;
        for (cudaEvent_t& e : blob_free_ev_) e = nullptr;
        for (cudaEvent_t& e : blob_ready_ev_) e = nullptr;
        for (cudaEvent_t& e : dq_free_ev_) e = nullptr;
        for (cudaEvent_t& e : dq_ready_ev_) e = nullptr;
        for (cudaEvent_t& e : out_free_ev_) e = nullptr;
        for (cudaEvent_t& e : out_ready_ev_) e = nullptr;
        for (cudaEvent_t e : pre_ready_ev_)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : pre_free_ev_)
            if (e) cudaEventDestroy(e);
        pre_ready_ev_.clear();
        pre_free_ev_.clear();
        d_pre_blobs_.clear();
        if (copy_st_) cudaStreamDestroy(copy_st_);
        if (dq_st_) cudaStreamDestroy(dq_st_);
        if (comp_st_) cudaStreamDestroy(comp_st_);
        if (out_st_) cudaStreamDestroy(out_st_);
        copy_st_ = dq_st_ = comp_st_ = out_st_ = nullptr;
        if (blas_) cublasDestroy(blas_);
        blas_ = nullptr;
        for (void* p : dev_) cudaFree(p);
        for (void* p : pin_) cudaFreeHost(p);
        dev_.clear();
        pin_.clear();
        d_x_ = nullptr;
        d_acc_ = nullptr;
        d_w_ = nullptr;
        d_u_tok_ = d_u_start_ = d_u_row_ = nullptr;
        d_u_w_ = nullptr;
        u_start_cap_ = 0;
        d_tok_ = d_ident_ = nullptr;
        d_xq1_ = d_xq2_ = nullptr;
        d_gu_ = nullptr;
        d_out_[0] = d_out_[1] = nullptr;
        d_blob_[0] = d_blob_[1] = nullptr;
        dq_gu_[0] = dq_gu_[1] = nullptr;
        dq_dn_[0] = dq_dn_[1] = nullptr;
        d_fused_scr_ = nullptr;
        d_fused_plan_ = nullptr;
        h_fused_plan_[0] = h_fused_plan_[1] = nullptr;
        d_v8_plan_ = nullptr;
        h_v8_plan_[0] = h_v8_plan_[1] = nullptr;
        v8_max_rows_ = 0;
        h_tok_[0] = h_tok_[1] = nullptr;
        h_w_[0] = h_w_[1] = nullptr;
        h_u_tok_[0] = h_u_tok_[1] = nullptr;
        h_u_start_[0] = h_u_start_[1] = nullptr;
        h_u_row_[0] = h_u_row_[1] = nullptr;
        h_u_w_[0] = h_u_w_[1] = nullptr;
        can_p2p_ = false;
        can_reduce_ = false;
        h_ret_ = nullptr;
        h_ret_rows_ = 0;
        h_ret_owned_ = false;
        ret_free_ev_ = nullptr;
        ret_free_ev_owned_ = false;
        job_ = Job();
        stop_ = in_flight_ = false;
        tok_used_[0] = tok_used_[1] = plan_used_[0] = plan_used_[1] = false;
        worker_err_.clear();
    }

    void worker_loop() {
        OnDevice od(peer_device);
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop_ || in_flight_; });
                if (stop_) break;
                job = job_;
            }
            queue_layer(job);
            {
                std::unique_lock<std::mutex> lk(mu);
                in_flight_ = false;
            }
            cv.notify_one();
        }
    }

    struct V8Batch {
        size_t plan_off = 0;
        int ng = 0;
        int64_t batch_rows = 0;
        int64_t tok_off0 = 0;
        int64_t out_off0 = 0;
        size_t off_start = 0, off_ng = 0, off_vec = 0, off_dn = 0, off_gui = 0, off_di = 0;
        bool is_fitq = false;
        basalt::kernels::Exl3RateBucket gu_b[32]{};
        basalt::kernels::Exl3RateBucket d_b[32]{};
        basalt::kernels::FitqRateBucket fgu_b[32]{};
        basalt::kernels::FitqRateBucket fd_b[32]{};
        int n_gu = 0, n_d = 0;
        size_t u_tok_off = 0, u_start_off = 0, u_row_off = 0;
        int n_utok = 0;
    };

    bool queue_return(const Job& job, int ob, int64_t dst_row_off, int64_t rows) {
        const size_t n = (size_t) d.n_embd;
        const size_t bytes = (size_t) rows * n * sizeof(float);
        if (!ck(cudaEventRecord(out_ready_ev_[ob], comp_st_), "record out_ready")) return false;
        if (!ck(cudaStreamWaitEvent(out_st_, out_ready_ev_[ob], 0), "out wait ready")) return false;
        if (job.use_host_ret) {
            if (!ck(cudaMemcpyAsync(h_ret_ + (size_t) (job.host_ret_off + dst_row_off) * n, d_out_[ob], bytes,
                                    cudaMemcpyDeviceToHost, out_st_),
                    "copy rows to host"))
                return false;
        } else if (job.dst_main != nullptr) {
            if (!ck(cudaMemcpyPeerAsync(job.dst_main + (size_t) dst_row_off * n, main_device, d_out_[ob], peer_device,
                                        bytes, out_st_),
                    "copy rows to main"))
                return false;
        }
        if (!ck(cudaEventRecord(out_free_ev_[ob], out_st_), "record out_free")) return false;
        return true;
    }

    bool queue_v8_batch(const V8Batch& vb, const Job& job) {
        const int n = d.n_embd, ff = d.n_ff;
        const int ob = (job.use_reduce || d_out_[1] == nullptr) ? 0 : (int) (out_seq_++ & 1);
        if (!job.use_reduce && !ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        uint32_t* const dp = d_v8_plan_ + (size_t) job.tok_slot * kV8PlanWords + vb.plan_off;
        if (vb.is_fitq) {
            basalt::kernels::fitq_expert_grouped_v8(
                n, ff, (const unsigned long long*) dp, (const int32_t*) (dp + vb.off_start),
                (const int32_t*) (dp + vb.off_ng), d_ident_, d_tok_ + vb.tok_off0, dp + vb.off_vec, dp + vb.off_dn,
                (const int32_t*) (dp + vb.off_gui), vb.fgu_b, vb.n_gu, (const int32_t*) (dp + vb.off_di), vb.fd_b,
                vb.n_d, vb.batch_rows, d_x_, d_gu_, d_out_[ob], comp_st_, job.clamp_limit);
        } else {
            basalt::kernels::exl3_expert_grouped_v8(
                n, ff, (const unsigned long long*) dp, (const int32_t*) (dp + vb.off_start),
                (const int32_t*) (dp + vb.off_ng), d_ident_, d_tok_ + vb.tok_off0, dp + vb.off_vec, dp + vb.off_dn,
                (const int32_t*) (dp + vb.off_gui), vb.gu_b, vb.n_gu, (const int32_t*) (dp + vb.off_di), vb.d_b,
                vb.n_d, vb.batch_rows, d_x_, d_gu_, d_out_[ob], comp_st_, job.clamp_limit);
        }
        if (job.use_reduce) {
            gather_weighted_add_grouped(d_out_[0], d_u_tok_ + vb.u_tok_off, d_u_start_ + vb.u_start_off,
                                        d_u_row_ + vb.u_row_off, d_u_w_ + vb.u_row_off, vb.n_utok, n, d_acc_, comp_st_);
            return true;
        }
        return queue_return(job, ob, vb.out_off0, vb.batch_rows);
    }

    // One expert with at most kFusedRows rows: the fused grouped kernel over the compressed blob, using a
    // pre-uploaded plan slot in `dplan`, its rows landing contiguously in d_out_[ob][0 .. n), then one D2Main copy
    // (or in-place weighted accumulation into d_acc_ when job.use_reduce).
    bool queue_fused(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off, FusedPlan* dplan) {
        // a pinned blob crosses to VRAM once; the fused kernel never reads host memory
        int blob_slot = -1;
        if (!e.on_peer) {
            if (d.max_blob_bytes == 0 || e.ebytes > d.max_blob_bytes) {
                failc("expert blob exceeds the staged blob size");
                return false;
            }
            const int b = (int) (blob_seq_++ & 1);
            blob_slot = b;
            if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[b], 0), "wait blob_free")) return false;
            const cudaError_t ce = e.on_main
                                       ? cudaMemcpyPeerAsync(d_blob_[b], peer_device, e.blob, main_device,
                                                             (size_t) e.ebytes, copy_st_)
                                       : cudaMemcpyAsync(d_blob_[b], e.blob, (size_t) e.ebytes,
                                                         cudaMemcpyHostToDevice, copy_st_);
            if (!ck(ce, "stage blob"))
                return false;
            if (!ck(cudaEventRecord(blob_ready_ev_[b], copy_st_), "record blob_ready")) return false;
        }
        const int ob = (job.use_reduce || d_out_[1] == nullptr) ? 0 : (int) (out_seq_++ & 1);
        if (!job.use_reduce && !ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(comp_st_, blob_ready_ev_[blob_slot], 0), "comp wait blob"))
            return false;
        if (e.pre_slot >= 0 && (size_t) e.pre_slot < pre_ready_ev_.size() &&
            !ck(cudaStreamWaitEvent(comp_st_, pre_ready_ev_[(size_t) e.pre_slot], 0), "comp wait pre_ready"))
            return false;
        if (basalt::kernels::cpu::fitq_supported(e.L.gu_type))
            basalt::kernels::fitq_expert_grouped(e.L, &dplan->ptr, dplan->start, &dplan->ng, d_ident_,
                                                 d_tok_ + tok_off, 1, e.n, d_x_, d_fused_scr_, d_out_[ob], comp_st_,
                                                 1, job.clamp_limit);
        else
            basalt::kernels::exl3_expert_grouped(e.L, &dplan->ptr, dplan->start, &dplan->ng, d_ident_,
                                                 d_tok_ + tok_off, 1, e.n, d_x_, d_fused_scr_, d_out_[ob], comp_st_,
                                                 1, job.clamp_limit);
        if (e.pre_slot >= 0 && (size_t) e.pre_slot < pre_free_ev_.size() &&
            !ck(cudaEventRecord(pre_free_ev_[(size_t) e.pre_slot], comp_st_), "record pre_free"))
            return false;
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], comp_st_), "record blob_free"))
            return false;
        if (job.use_reduce) {
            scatter_weighted_add(d_out_[0], d_tok_ + tok_off, d_w_ + tok_off, e.n, d.n_embd, d_acc_, comp_st_);
            return true;
        }
        return queue_return(job, ob, e.out_off, e.n);
    }

    // One expert with more than kFusedRows rows: FP16 dequant on dq_st_, clamped-SwiGLU GEMMs on comp_st_ in row
    // chunks, each chunk's rows copied back on out_st_ right behind its products (or accumulated into d_acc_).
    bool queue_large(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const float one = 1.0f, zero = 0.0f;
        // the blob crosses over the peer's link once, or is read in place when it already lives on the peer card
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
            if (d.max_blob_bytes == 0 || e.ebytes > d.max_blob_bytes) {
                failc("expert blob exceeds the staged blob size");
                return false;
            }
            const int b = (int) (blob_seq_++ & 1);
            blob_slot = b;
            if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[b], 0), "wait blob_free")) return false;
            const cudaError_t ce = e.on_main
                                       ? cudaMemcpyPeerAsync(d_blob_[b], peer_device, e.blob, main_device,
                                                             (size_t) e.ebytes, copy_st_)
                                       : cudaMemcpyAsync(d_blob_[b], e.blob, (size_t) e.ebytes,
                                                         cudaMemcpyHostToDevice, copy_st_);
            if (!ck(ce, "stage blob"))
                return false;
            if (!ck(cudaEventRecord(blob_ready_ev_[b], copy_st_), "record blob_ready")) return false;
            blob_dev = d_blob_[b];
        }
        const int dq = (int) (dq_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(dq_st_, dq_free_ev_[dq], 0), "wait dq_free")) return false;
        if (e.pre_slot >= 0 && (size_t) e.pre_slot < pre_ready_ev_.size() &&
            !ck(cudaStreamWaitEvent(dq_st_, pre_ready_ev_[(size_t) e.pre_slot], 0), "dq wait pre_ready"))
            return false;
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(dq_st_, blob_ready_ev_[blob_slot], 0), "dq wait blob"))
            return false;
        if (basalt::kernels::cpu::fitq_supported(e.L.gu_type)) {
            basalt::kernels::fitq_dequant_gu_f16(e.L, blob_dev, dq_gu_[dq], dq_st_);
            basalt::kernels::fitq_dequant_down_f16(e.L, blob_dev, dq_dn_[dq], dq_st_);
        } else {
            basalt::kernels::exl3_dequant_gu_f16(e.L, blob_dev, dq_gu_[dq], dq_st_);
            basalt::kernels::exl3_dequant_down_f16(e.L, blob_dev, dq_dn_[dq], dq_st_);
        }
        if (!ck(cudaEventRecord(dq_ready_ev_[dq], dq_st_), "record dq_ready")) return false;
        if (e.pre_slot >= 0 && (size_t) e.pre_slot < pre_free_ev_.size() &&
            !ck(cudaEventRecord(pre_free_ev_[(size_t) e.pre_slot], dq_st_), "record pre_free"))
            return false;
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], dq_st_), "record blob_free"))
            return false;

        if (!ck(cudaStreamWaitEvent(comp_st_, dq_ready_ev_[dq], 0), "comp wait dq")) return false;
        for (int64_t r0 = 0; r0 < e.n; r0 += chunk_rows_) {
            const int nc = (int) std::min<int64_t>(chunk_rows_, e.n - r0);
            const int ob = (job.use_reduce || d_out_[1] == nullptr) ? 0 : (int) (out_seq_++ & 1);
            if (!job.use_reduce && !ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free"))
                return false;
            if (job.use_f16_x)
                gather_f16((const uint16_t*) d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            else
                gather_f32_to_f16(d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[dq], CUDA_R_16F, n, d_xq1_,
                             CUDA_R_16F, n, &zero, d_gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                failc("gate/up GEMM");
                return false;
            }
            swiglu_interleaved_clamped_f16(d_gu_, d_xq2_, nc, ff, job.clamp_limit, comp_st_);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[dq], CUDA_R_16F, ff, d_xq2_,
                             CUDA_R_16F, ff, &zero, d_out_[ob], CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                failc("down GEMM");
                return false;
            }
            if (job.use_reduce)
                scatter_weighted_add(d_out_[0], d_tok_ + tok_off + r0, d_w_ + tok_off + r0, nc, n, d_acc_, comp_st_);
            else if (!queue_return(job, ob, e.out_off + r0, nc))
                return false;
        }
        if (!ck(cudaEventRecord(dq_free_ev_[dq], comp_st_), "record dq_free")) return false;
        return true;
    }

    void queue_layer(const Job& job) {
        // worker thread: the peer card is current (OnDevice at the thread's start)
        const int n = d.n_embd;
        const cudaEvent_t wait_x = job.use_host_x ? (cudaEvent_t) job.h_x_ready_ev : x_ready_ev_;
        if (!ck(cudaStreamWaitEvent(copy_st_, wait_x, 0), "wait x_ready")) return;
        if (!ck(cudaStreamWaitEvent(copy_st_, x_free_ev_, 0), "wait x_free")) return;
        const size_t x_bytes = (size_t) job.n_tokens * (size_t) n * (job.use_f16_x ? sizeof(uint16_t) : sizeof(float));
        if (job.use_host_x) {
            if (!ck(cudaMemcpyAsync(d_x_, job.h_x_src, x_bytes, cudaMemcpyHostToDevice, copy_st_),
                    "copy staged x to peer"))
                return;
        } else if (job.use_f16_x) {
            if (!ck(cudaMemcpyPeerAsync(d_x_, peer_device, job.x_f16_main, main_device, x_bytes, copy_st_),
                    "copy x_f16 to peer"))
                return;
        } else {
            if (!ck(cudaMemcpyPeerAsync(d_x_, peer_device, job.x_main, main_device, x_bytes, copy_st_),
                    "copy x to peer"))
                return;
        }
        if (!ck(cudaMemcpyAsync(d_tok_, h_tok_[job.tok_slot], (size_t) job.tok_rows * 4, cudaMemcpyHostToDevice,
                                copy_st_),
                "upload tok"))
            return;
        if (job.use_reduce) {
            if (!ck(cudaMemcpyAsync(d_w_, h_w_[job.tok_slot], (size_t) job.tok_rows * 4, cudaMemcpyHostToDevice,
                                    copy_st_),
                    "upload weights"))
                return;
        }
        if (!ck(cudaEventRecord(x_on_peer_ev_, copy_st_), "record x_on_peer")) return;
        if (!ck(cudaEventRecord(tok_safe_ev_[job.tok_slot], copy_st_), "record tok_safe")) return;
        if (!ck(cudaStreamWaitEvent(comp_st_, x_on_peer_ev_, 0), "comp wait x_on_peer")) return;
        if (job.use_host_ret && ret_free_ev_ &&
            !ck(cudaStreamWaitEvent(out_st_, ret_free_ev_, 0), "out wait ret_free"))
            return;
        if (cublasSetStream(blas_, comp_st_) != CUBLAS_STATUS_SUCCESS) {
            failc("cublasSetStream");
            return;
        }
        if (job.use_reduce) {
            if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[0], 0), "comp wait acc out_free")) return;
            if (can_p2p_ && job.dst_main == nullptr && acc_free_ev_ &&
                !ck(cudaStreamWaitEvent(comp_st_, acc_free_ev_, 0), "comp wait acc_free"))
                return;
            if (!ck(cudaMemsetAsync(d_acc_, 0, (size_t) job.n_tokens * (size_t) n * sizeof(float), comp_st_),
                    "zero d_acc"))
                return;
        }
        const int slot = job.tok_slot;
        // Double-buffered per-layer plan staging: synchronize once per layer for L+2 reuse instead of per expert.
        if (plan_used_[slot] && !ck(cudaEventSynchronize(plan_safe_ev_[slot]), "wait plan_safe")) return;
        plan_used_[slot] = true;

        const size_t n_ex = job.experts.size();
        std::vector<int64_t> tok_offs(n_ex, 0);
        for (size_t i = 1; i < n_ex; ++i) tok_offs[i] = tok_offs[i - 1] + job.experts[i - 1].n;

        // Batch contiguous on_peer small runs (length >= 2) into multi-rate exl3_expert_grouped_v8 launches.
        std::vector<uint8_t> batched(n_ex, 0);
        std::vector<V8Batch> v8_batches;
        uint32_t* const hv8 = h_v8_plan_[slot];
        size_t plan_off = 0;
        if (!fp16_x_only_ && v8_max_rows_ >= kFusedRows) {
            const size_t stq_vec_bytes = basalt::kernels::cpu::exl3_vec_bytes(n, d.n_ff);
            const size_t fitq_vec_bytes = basalt::kernels::cpu::fitq_expert_tail_bytes(n, d.n_ff);
            for (size_t i = 0; i < n_ex;) {
                const StqPeerPrefill::Expert& ei = job.experts[i];
                if (!ei.on_peer || ei.pre_slot >= 0 || ei.n > kFusedRows) {
                    ++i;
                    continue;
                }
                const bool run_fitq = basalt::kernels::cpu::fitq_supported(ei.L.gu_type);
                const size_t vec_bytes = run_fitq ? fitq_vec_bytes : stq_vec_bytes;
                size_t run_end = i + 1;
                while (run_end < n_ex) {
                    const StqPeerPrefill::Expert& prev = job.experts[run_end - 1];
                    const StqPeerPrefill::Expert& cur = job.experts[run_end];
                    if (!cur.on_peer || cur.pre_slot >= 0 || cur.n > kFusedRows ||
                        cur.out_off != prev.out_off + prev.n ||
                        basalt::kernels::cpu::fitq_supported(cur.L.gu_type) != run_fitq)
                        break;
                    ++run_end;
                }
                for (size_t b0 = i; b0 < run_end;) {
                    size_t b1 = b0;
                    int64_t batch_rows = 0;
                    int gu_types[32], d_types[32];
                    int n_gu_t = 0, n_d_t = 0;
                    while (b1 < run_end) {
                        const StqPeerPrefill::Expert& ec = job.experts[b1];
                        if (batch_rows + ec.n > v8_max_rows_) break;
                        bool gu_seen = false, d_seen = false;
                        for (int k = 0; k < n_gu_t; ++k)
                            if (gu_types[k] == ec.L.gu_type) { gu_seen = true; break; }
                        for (int k = 0; k < n_d_t; ++k)
                            if (d_types[k] == ec.L.d_type) { d_seen = true; break; }
                        if ((!gu_seen && n_gu_t >= 32) || (!d_seen && n_d_t >= 32)) break;
                        if (!gu_seen) gu_types[n_gu_t++] = ec.L.gu_type;
                        if (!d_seen) d_types[n_d_t++] = ec.L.d_type;
                        batch_rows += ec.n;
                        ++b1;
                    }
                    const int ng = (int) (b1 - b0);
                    if (ng < 2) {
                        ++b0;
                        continue;
                    }
                    // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
                    const size_t off_start = 2 * (size_t) ng;
                    const size_t off_ng = off_start + (size_t) ng + 1;
                    const size_t off_vec = off_ng + 1;
                    const size_t off_dn = off_vec + (size_t) ng;
                    const size_t off_gui = off_dn + (size_t) ng;
                    const size_t off_di = off_gui + (size_t) ng;
                    const size_t total_words = off_di + (size_t) ng;
                    if (plan_off + total_words > kV8PlanWords) {
                        b0 = b1;
                        continue;
                    }
                    std::vector<unsigned long long> ptr((size_t) ng);
                    std::vector<int32_t> gstart((size_t) ng + 1);
                    std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
                    std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
                    std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
                    int32_t row_cur = 0;
                    for (int g = 0; g < ng; ++g) {
                        const StqPeerPrefill::Expert& ec = job.experts[b0 + (size_t) g];
                        ptr[(size_t) g] = (unsigned long long) ec.blob;
                        gstart[(size_t) g] = row_cur;
                        row_cur += ec.n;
                        vec_off[(size_t) g] = (uint32_t) (ec.L.bytes - vec_bytes);
                        dn_off[(size_t) g] = (uint32_t) ec.L.down_off;
                    }
                    gstart[(size_t) ng] = row_cur;
                    V8Batch vb;
                    vb.plan_off = plan_off;
                    vb.ng = ng;
                    vb.batch_rows = batch_rows;
                    vb.tok_off0 = tok_offs[b0];
                    vb.out_off0 = job.experts[b0].out_off;
                    vb.off_start = off_start;
                    vb.off_ng = off_ng;
                    vb.off_vec = off_vec;
                    vb.off_dn = off_dn;
                    vb.off_gui = off_gui;
                    vb.off_di = off_di;
                    vb.is_fitq = run_fitq;
                    int gpos = 0, dpos = 0;
                    for (int g0 = 0; g0 < ng; ++g0) {
                        if (!gdone[(size_t) g0]) {
                            const int t = job.experts[b0 + (size_t) g0].L.gu_type;
                            const int off = gpos;
                            for (int g = g0; g < ng; ++g)
                                if (!gdone[(size_t) g] && job.experts[b0 + (size_t) g].L.gu_type == t) {
                                    gdone[(size_t) g] = 1;
                                    gu_idx[(size_t) gpos++] = g;
                                }
                            if (run_fitq)
                                vb.fgu_b[vb.n_gu] = {t, off, gpos - off, job.experts[b0 + (size_t) g0].L.up_off};
                            else
                                vb.gu_b[vb.n_gu] = {t, off, gpos - off, job.experts[b0 + (size_t) g0].L.up_off};
                            ++vb.n_gu;
                        }
                        if (!ddone[(size_t) g0]) {
                            const int t = job.experts[b0 + (size_t) g0].L.d_type;
                            const int off = dpos;
                            for (int g = g0; g < ng; ++g)
                                if (!ddone[(size_t) g] && job.experts[b0 + (size_t) g].L.d_type == t) {
                                    ddone[(size_t) g] = 1;
                                    d_idx[(size_t) dpos++] = g;
                                }
                            if (run_fitq) vb.fd_b[vb.n_d] = {t, off, dpos - off, 0};
                            else vb.d_b[vb.n_d] = {t, off, dpos - off, 0};
                            ++vb.n_d;
                        }
                    }
                    uint32_t* const hp = hv8 + plan_off;
                    std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
                    std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
                    hp[off_ng] = (uint32_t) ng;
                    std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
                    std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
                    std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
                    std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
                    plan_off = (plan_off + total_words + 1) & ~size_t(1);
                    v8_batches.push_back(vb);
                    for (size_t k = b0; k < b1; ++k) batched[k] = 1;
                    b0 = b1;
                }
                i = run_end;
            }
        }

        // Interleave RAM (!on_peer) and remaining peer-resident experts 1:1, starting with RAM so copy_st_
        // saturates H2D while dq_st_/comp_st_ execute peer-resident work.
        std::vector<size_t> rem_ram, rem_peer;
        rem_ram.reserve(n_ex);
        rem_peer.reserve(n_ex);
        for (size_t i = 0; i < n_ex; ++i) {
            if (batched[i]) continue;
            if (job.experts[i].on_peer) rem_peer.push_back(i);
            else rem_ram.push_back(i);
        }
        std::vector<size_t> order;
        order.reserve(rem_ram.size() + rem_peer.size());
        size_t ri = 0, pi = 0;
        while (ri < rem_ram.size() || pi < rem_peer.size()) {
            if (ri < rem_ram.size()) order.push_back(rem_ram[ri++]);
            if (pi < rem_peer.size()) order.push_back(rem_peer[pi++]);
        }

        // Pre-populate single-expert fused plans using the exact blob_seq_ slot each !on_peer expert will use.
        std::vector<FusedPlan> fused_plans;
        fused_plans.reserve(order.size());
        uint64_t plan_blob_seq = blob_seq_;
        for (size_t idx : order) {
            const StqPeerPrefill::Expert& e = job.experts[idx];
            const void* blob_dev = e.blob;
            if (!e.on_peer) blob_dev = d_blob_[plan_blob_seq++ & 1];
            if (!fp16_x_only_ && e.n <= kFusedRows) {
                FusedPlan fp;
                fp.ptr = (unsigned long long) blob_dev;
                fp.start[0] = 0;
                fp.start[1] = e.n;
                fp.ng = 1;
                fused_plans.push_back(fp);
            }
        }

        // Upload v8 and initial single-fused plan slices once for the layer.
        size_t u_tok_off = 0, u_start_off = 0, u_row_off = 0;
        if (job.use_reduce && !v8_batches.empty()) {
            const int32_t* const htok = h_tok_[slot];
            const float* const hw = h_w_[slot];
            int32_t* const hut = h_u_tok_[slot];
            int32_t* const hus = h_u_start_[slot];
            int32_t* const hur = h_u_row_[slot];
            float* const huw = h_u_w_[slot];
            std::vector<std::pair<int32_t, int32_t>> pairs;
            for (V8Batch& vb : v8_batches) {
                pairs.resize((size_t) vb.batch_rows);
                for (int32_t r = 0; r < (int32_t) vb.batch_rows; ++r)
                    pairs[(size_t) r] = {htok[vb.tok_off0 + r], r};
                std::sort(pairs.begin(), pairs.end());
                vb.u_tok_off = u_tok_off;
                vb.u_start_off = u_start_off;
                vb.u_row_off = u_row_off;
                int n_utok = 0;
                for (size_t k = 0; k < pairs.size();) {
                    const int32_t t = pairs[k].first;
                    hus[u_start_off + (size_t) n_utok] = (int32_t) (k);
                    hut[u_tok_off + (size_t) n_utok] = t;
                    while (k < pairs.size() && pairs[k].first == t) {
                        const int32_t r = pairs[k].second;
                        hur[u_row_off + k] = r;
                        huw[u_row_off + k] = hw[vb.tok_off0 + r];
                        ++k;
                    }
                    ++n_utok;
                }
                hus[u_start_off + (size_t) n_utok] = (int32_t) pairs.size();
                vb.n_utok = n_utok;
                u_tok_off += (size_t) n_utok;
                u_start_off += (size_t) n_utok + 1;
                u_row_off += pairs.size();
            }
            if (!ck(cudaMemcpyAsync(d_u_tok_, hut, u_tok_off * 4, cudaMemcpyHostToDevice, comp_st_), "upload u_tok") ||
                !ck(cudaMemcpyAsync(d_u_start_, hus, u_start_off * 4, cudaMemcpyHostToDevice, comp_st_), "upload u_start") ||
                !ck(cudaMemcpyAsync(d_u_row_, hur, u_row_off * 4, cudaMemcpyHostToDevice, comp_st_), "upload u_row") ||
                !ck(cudaMemcpyAsync(d_u_w_, huw, u_row_off * 4, cudaMemcpyHostToDevice, comp_st_), "upload u_w"))
                return;
        }
        if (plan_off > 0) {
            if (!ck(cudaMemcpyAsync(d_v8_plan_ + (size_t) slot * kV8PlanWords, hv8,
                                    plan_off * sizeof(uint32_t), cudaMemcpyHostToDevice, comp_st_),
                    "upload v8 plans"))
                return;
        }
        size_t fused_cursor = 0;
        const size_t init_fused = std::min(fused_plans.size(), kFusedPlanCap);
        if (init_fused > 0) {
            std::memcpy(h_fused_plan_[slot], fused_plans.data(), init_fused * sizeof(FusedPlan));
            if (!ck(cudaMemcpyAsync(d_fused_plan_ + (size_t) slot * kFusedPlanCap, h_fused_plan_[slot],
                                    init_fused * sizeof(FusedPlan), cudaMemcpyHostToDevice, comp_st_),
                    "upload fused plans"))
                return;
        }

        for (const V8Batch& vb : v8_batches) {
            if (!queue_v8_batch(vb, job)) return;
        }
        size_t fused_idx = 0;
        for (size_t idx : order) {
            const StqPeerPrefill::Expert& e = job.experts[idx];
            bool ok = false;
            if (!fp16_x_only_ && e.n <= kFusedRows) {
                if (fused_idx == kFusedPlanCap) {
                    if (!ck(cudaStreamSynchronize(comp_st_), "flush fused plans")) return;
                    fused_cursor += kFusedPlanCap;
                    const size_t chunk = std::min(fused_plans.size() - fused_cursor, kFusedPlanCap);
                    std::memcpy(h_fused_plan_[slot], fused_plans.data() + fused_cursor, chunk * sizeof(FusedPlan));
                    if (!ck(cudaMemcpyAsync(d_fused_plan_ + (size_t) slot * kFusedPlanCap, h_fused_plan_[slot],
                                            chunk * sizeof(FusedPlan), cudaMemcpyHostToDevice, comp_st_),
                            "upload fused plans"))
                        return;
                    fused_idx = 0;
                }
                FusedPlan* const dplan = d_fused_plan_ + (size_t) slot * kFusedPlanCap + fused_idx++;
                ok = queue_fused(e, job, tok_offs[idx], dplan);
            } else {
                ok = queue_large(e, job, tok_offs[idx]);
            }
            if (!ok) return;
        }
        if (job.use_reduce) {
            if (!ck(cudaEventRecord(out_ready_ev_[0], comp_st_), "record acc_ready")) return;
            if (!ck(cudaStreamWaitEvent(out_st_, out_ready_ev_[0], 0), "out wait acc_ready")) return;
            const size_t bytes = (size_t) job.n_tokens * (size_t) n * sizeof(float);
            if (job.use_host_ret) {
                if (!ck(cudaMemcpyAsync(h_ret_ + (size_t) job.host_ret_off * (size_t) n, d_acc_, bytes,
                                        cudaMemcpyDeviceToHost, out_st_),
                        "copy reduced acc to host"))
                    return;
            } else if (job.dst_main != nullptr) {
                if (!ck(cudaMemcpyPeerAsync(job.dst_main, main_device, d_acc_, peer_device, bytes, out_st_),
                        "copy reduced acc to main"))
                    return;
            }
            if (!ck(cudaEventRecord(out_free_ev_[0], out_st_), "record acc out_free")) return;
        }
        // the plans and activations are free once the products have run; the peer's row copies complete the layer
        if (!ck(cudaEventRecord(plan_safe_ev_[slot], comp_st_), "record plan_safe")) return;
        if (!ck(cudaEventRecord(x_free_ev_, comp_st_), "record x_free")) return;
        if (!ck(cudaEventRecord(layer_done_ev_, out_st_), "record layer_done")) return;
    }
};

StqPeerPrefill::StqPeerPrefill() : m_(new Impl) {}

StqPeerPrefill::~StqPeerPrefill() {
    if (m_) {
        m_->close();
        delete m_;
        m_ = nullptr;
    }
}

uint64_t StqPeerPrefill::min_reserve_bytes(const Dims& d) {
    return prefillp::stq_peer_reserve_bytes(to_plan_dims(d));
}

bool StqPeerPrefill::is_open() const { return m_ && m_->open_; }

int StqPeerPrefill::max_tokens() const { return (m_ && m_->open_) ? m_->d.max_tokens : 0; }

bool StqPeerPrefill::has_reduce() const { return m_ && m_->can_reduce_; }

bool StqPeerPrefill::fp16_x_only() const { return m_ && m_->fp16_x_only_; }

bool StqPeerPrefill::can_reduce() const { return m_ && m_->can_reduce_; }

bool StqPeerPrefill::can_p2p() const { return m_ && m_->can_p2p_; }

int StqPeerPrefill::peer_device() const { return m_ ? m_->peer_device : -1; }

void StqPeerPrefill::set_host_ret(float* ptr, int64_t rows) {
    if (!m_ || m_->h_ret_owned_ || m_->can_p2p_) return;
    m_->h_ret_ = ptr;
    m_->h_ret_rows_ = rows;
}

void* StqPeerPrefill::x_done_event() const { return m_ ? (void*) m_->x_on_peer_ev_ : nullptr; }

void* StqPeerPrefill::layer_done_event() const { return m_ ? (void*) m_->layer_done_ev_ : nullptr; }

void* StqPeerPrefill::ret_free_event() const { return m_ ? (void*) m_->ret_free_ev_ : nullptr; }

void* StqPeerPrefill::acc_free_event() const { return m_ ? (void*) m_->acc_free_ev_ : nullptr; }

const float* StqPeerPrefill::host_ret_ptr() const {
    return (m_ && m_->h_ret_) ? (m_->h_ret_ + (size_t) m_->job_.host_ret_off * (size_t) m_->d.n_embd) : nullptr;
}

const float* StqPeerPrefill::dev_acc_ptr() const { return m_ ? m_->d_acc_ : nullptr; }

bool StqPeerPrefill::last_reduced() const { return m_ && m_->job_.use_reduce; }

int64_t StqPeerPrefill::last_rows() const { return m_ ? m_->job_.tok_rows : 0; }

int StqPeerPrefill::last_tokens() const { return m_ ? m_->job_.n_tokens : 0; }

int StqPeerPrefill::pre_slots() const { return m_ ? (int) m_->d_pre_blobs_.size() : 0; }

const uint8_t* StqPeerPrefill::pre_blob_ptr(int slot) const {
    if (!m_ || slot < 0 || (size_t) slot >= m_->d_pre_blobs_.size()) return nullptr;
    return m_->d_pre_blobs_[(size_t) slot];
}

bool StqPeerPrefill::prefetch(const std::vector<PrefetchItem>& items, std::string& err) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "deepseek41: stq peer prefill: not open";
        return false;
    }
    if (items.empty() || m->d_pre_blobs_.empty()) return true;
    {
        std::unique_lock<std::mutex> lk(m->mu);
        m->cv.wait(lk, [&] { return !m->in_flight_ || m->stop_; });
        if (m->stop_) return false;
        if (!m->worker_err_.empty()) {
            err = m->worker_err_;
            return false;
        }
    }
    OnDevice od(m->peer_device);
    for (const PrefetchItem& it : items) {
        if (it.slot < 0 || (size_t) it.slot >= m->d_pre_blobs_.size() || !it.host_blob ||
            it.bytes == 0 || it.bytes > m->d.max_blob_bytes)
            continue;
        const size_t s = (size_t) it.slot;
        cudaError_t e = cudaStreamWaitEvent(m->copy_st_, m->pre_free_ev_[s], 0);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(m->d_pre_blobs_[s], it.host_blob, (size_t) it.bytes, cudaMemcpyHostToDevice,
                                m->copy_st_);
        if (e == cudaSuccess) e = cudaEventRecord(m->pre_ready_ev_[s], m->copy_st_);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: stq peer prefill: prefetch failed: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool StqPeerPrefill::open(const Dims& d, std::string& err) { return m_->open(d, err); }

void StqPeerPrefill::close() { m_->close(); }

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
                         float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main) {
    return run(x_main, n_tokens, clamp_limit, experts, dst_main, main_stream, err, x_f16_main, RunOptions{});
}

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
                         float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main,
                         const RunOptions& opts) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "deepseek41: stq peer prefill: not open";
        return false;
    }
    if (experts.empty()) return true;   // nothing for the peer to do this layer
    if (n_tokens <= 0 || (int64_t) n_tokens > m->d.max_tokens) {
        err = "deepseek41: stq peer prefill: token count outside the chunk cap";
        return false;
    }
    int64_t total = 0;
    for (const Expert& e : experts) {
        if (e.n <= 0 || e.blob == nullptr || e.tok == nullptr || e.out_off < 0) {
            err = "deepseek41: stq peer prefill: invalid expert";
            return false;
        }
        total += e.n;
    }
    if (total > m->d.max_rows) {
        err = "deepseek41: stq peer prefill: layer rows exceed the peer's row budget";
        return false;
    }
    std::unique_lock<std::mutex> lk(m->mu);
    m->cv.wait(lk, [&] { return !m->in_flight_ || m->stop_; });
    if (m->stop_) {
        err = "deepseek41: stq peer prefill: closed while a layer was queued";
        return false;
    }
    if (!m->worker_err_.empty()) {
        err = m->worker_err_;
        return false;
    }
    bool any_fused = false;
    bool contiguous = true;
    int64_t exp_off = 0;
    for (const Expert& e : experts) {
        if (e.n <= kFusedRows) any_fused = true;
        if (e.out_off != exp_off) contiguous = false;
        exp_off += e.n;
    }
    if (m->fp16_x_only_ && x_f16_main == nullptr && !(opts.h_x_src != nullptr && opts.h_x_is_f16)) {
        err = "deepseek41: stq peer prefill: fp16_x_only mode requires x_f16_main";
        return false;
    }
    const bool use_f16_x =
        m->fp16_x_only_ ||
        ((!any_fused) && ((m->can_p2p_ && x_f16_main != nullptr) ||
                          (!m->can_p2p_ && ((opts.h_x_src != nullptr && opts.h_x_is_f16) || x_f16_main != nullptr))));
    const bool use_host_x = (!m->can_p2p_ && opts.h_x_src != nullptr && opts.h_x_ready_ev != nullptr &&
                             opts.h_x_is_f16 == use_f16_x);
    const int64_t min_red = opts.reduce_min_rows > 0 ? opts.reduce_min_rows : (int64_t) n_tokens;
    const bool need_reduce_for_ret =
        (!m->can_p2p_ && m->can_reduce_ && opts.w_rows != nullptr && dst_main == nullptr && total > m->h_ret_rows_);
    const bool use_reduce =
        (m->can_reduce_ && opts.w_rows != nullptr && (total > min_red || opts.force_reduce || need_reduce_for_ret));
    if (!use_host_x) {
        OnDevice od(m->main_device);
        if (cudaEventRecord(m->x_ready_ev_, (cudaStream_t) main_stream) != cudaSuccess) {
            err = "deepseek41: stq peer prefill: recording x_ready failed";
            return false;
        }
    }
    // the previous layer using this slot must have crossed its token copy
    const int slot = (int) (m->tok_seq_++ & 1);
    if (m->tok_used_[slot] && cudaEventSynchronize(m->tok_safe_ev_[slot]) != cudaSuccess) {
        err = "deepseek41: stq peer prefill: waiting for the token slot failed";
        return false;
    }
    m->tok_used_[slot] = true;
    int32_t* const ht = m->h_tok_[slot];
    int64_t off = 0;
    for (const Expert& e : experts) {
        for (int i = 0; i < e.n; ++i) {
            const int32_t t = e.tok[i];
            if (t < 0 || t >= n_tokens) {
                err = "deepseek41: stq peer prefill: token index outside the chunk";
                return false;
            }
            ht[off + (size_t) i] = t;
        }
        off += e.n;
    }
    if (use_reduce) std::memcpy(m->h_w_[slot], opts.w_rows, (size_t) total * sizeof(float));
    const int64_t ret_rows = use_reduce ? (int64_t) n_tokens : total;
    m->job_.x_main = x_main;
    m->job_.x_f16_main = x_f16_main;
    m->job_.h_x_src = opts.h_x_src;
    m->job_.h_x_ready_ev = opts.h_x_ready_ev;
    m->job_.use_f16_x = use_f16_x;
    m->job_.use_host_x = use_host_x;
    m->job_.use_reduce = use_reduce;
    m->job_.host_ret_off = opts.host_ret_off;
    const bool use_host_ret = (!m->can_p2p_ && m->h_ret_ != nullptr && opts.host_ret_off >= 0 &&
                               opts.host_ret_off + ret_rows <= m->h_ret_rows_ && (use_reduce || contiguous));
    if (!use_host_ret && dst_main == nullptr && !m->can_p2p_) {
        err = "deepseek41: stq peer prefill: non-P2P return buffer too small for unreduced rows";
        return false;
    }
    m->job_.use_host_ret = use_host_ret;
    m->job_.dst_main = dst_main;
    m->job_.main_stream = main_stream;
    m->job_.n_tokens = n_tokens;
    m->job_.clamp_limit = clamp_limit;
    m->job_.tok_slot = slot;
    m->job_.tok_rows = total;
    m->job_.experts = experts;   // the synchronous copy: the caller may destroy its vector right away
    m->in_flight_ = true;
    lk.unlock();
    m->cv.notify_one();
    return true;
}

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
                         float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main,
                         const float* w_main, int w_len, void* x_ready_ev) {
    RunOptions opts;
    std::vector<float> wrows;
    if (x_ready_ev != nullptr) {
        OnDevice od(m_->main_device);
        const cudaError_t ew = cudaStreamWaitEvent((cudaStream_t) main_stream, (cudaEvent_t) x_ready_ev, 0);
        if (ew != cudaSuccess) {
            err = std::string("deepseek41: stq peer prefill: waiting for x_ready_ev failed: ") + cudaGetErrorString(ew);
            return false;
        }
    }
    if (w_main != nullptr && w_len > 0) {
        int64_t total = 0;
        for (const Expert& e : experts) {
            if (e.n <= 0) {
                err = "deepseek41: stq peer prefill: invalid expert";
                return false;
            }
            total += e.n;
        }
        std::vector<float> h_w((size_t) w_len);
        {
            OnDevice od(m_->main_device);
            const cudaStream_t ms = (cudaStream_t) main_stream;
            const cudaError_t ec =
                cudaMemcpyAsync(h_w.data(), w_main, (size_t) w_len * sizeof(float), cudaMemcpyDeviceToHost, ms);
            const cudaError_t es = ec == cudaSuccess ? cudaStreamSynchronize(ms) : ec;
            if (es != cudaSuccess) {
                err = std::string("deepseek41: stq peer prefill: reading w_main failed: ") + cudaGetErrorString(es);
                return false;
            }
        }
        wrows.reserve((size_t) total);
        for (const Expert& e : experts) {
            if (e.pair == nullptr) {
                err = "deepseek41: stq peer prefill: weight pair missing";
                return false;
            }
            for (int i = 0; i < e.n; ++i) {
                const int32_t p = e.pair[i];
                if (p < 0 || p >= w_len) {
                    err = "deepseek41: stq peer prefill: weight index outside w_main";
                    return false;
                }
                wrows.push_back(h_w[(size_t) p]);
            }
        }
        opts.w_rows = wrows.data();
        opts.force_reduce = true;
    }
    return run(x_main, n_tokens, clamp_limit, experts, dst_main, main_stream, err, x_f16_main, opts);
}

bool StqPeerPrefill::wait_queued(std::string& err) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "deepseek41: stq peer prefill: not open";
        return false;
    }
    std::unique_lock<std::mutex> lk(m->mu);
    m->cv.wait(lk, [&] { return !m->in_flight_; });
    if (!m->worker_err_.empty()) {
        err = m->worker_err_;
        return false;
    }
    return true;
}

bool StqPeerPrefill::join(void* main_stream, std::string& err, void* copy_stream) {
    Impl* const m = m_;
    if (!wait_queued(err)) return false;
    OnDevice od(m->main_device);
    if (m->job_.use_host_ret) {
        if (m->job_.dst_main == nullptr) return true;
        cudaStream_t st_main = (cudaStream_t) main_stream;
        cudaStream_t st_h2d = copy_stream ? (cudaStream_t) copy_stream : st_main;
        cudaError_t e = cudaStreamWaitEvent(st_h2d, m->layer_done_ev_, 0);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: stq peer prefill: ordering host-return H2D failed: ") + cudaGetErrorString(e);
            return false;
        }
        const int64_t rr = m->job_.use_reduce ? (int64_t) m->job_.n_tokens : m->job_.tok_rows;
        const size_t bytes = (size_t) rr * (size_t) m->d.n_embd * sizeof(float);
        e = cudaMemcpyAsync(m->job_.dst_main, m->h_ret_ + (size_t) m->job_.host_ret_off * (size_t) m->d.n_embd,
                            bytes, cudaMemcpyHostToDevice, st_h2d);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: stq peer prefill: host-return H2D copy failed: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaEventRecord(m->ret_free_ev_, st_h2d);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: stq peer prefill: recording ret_free failed: ") + cudaGetErrorString(e);
            return false;
        }
        if (st_h2d != st_main) {
            e = cudaStreamWaitEvent(st_main, m->ret_free_ev_, 0);
            if (e != cudaSuccess) {
                err = std::string("deepseek41: stq peer prefill: ordering main stream behind host-return failed: ") +
                      cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    const cudaError_t e = cudaStreamWaitEvent((cudaStream_t) main_stream, m->layer_done_ev_, 0);
    if (e != cudaSuccess) {
        err = std::string("deepseek41: stq peer prefill: ordering the main stream failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41