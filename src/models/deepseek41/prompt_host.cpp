// src/models/deepseek41/prompt_host.cpp - see prompt_host.hpp.
#include "models/deepseek41/prompt_host.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/models/deepseek41/vision.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace basalt::models::deepseek41 {

uint64_t staged_stride(const ExpertLayer& e) {
    // Keep every staged expert slot (and its down_off) 16-byte aligned as well as a multiple of both block sizes,
    // so 16-byte cp.async loads in gate_up never overlap concurrent down-weight H2D writes on mixed-format layers.
    uint64_t unit = 16;
    auto take = [&](int t) {
        // EXL3 / STQ-Trellis / FITQ 2.0 types are outside ggml's type table (ggml_type_size == 0): align to 256 bytes.
        const uint64_t bs = is_trellis_type(t)
                                ? 256ull
                                : (uint64_t) ggml_type_size((ggml_type) t);
        if (bs > 1) unit = unit / std::gcd(unit, bs) * bs;
    };
    take(e.gu_type);
    take(e.d_type);
    return (e.blob_bytes + unit - 1) / unit * unit;
}

bool PromptHost::read_cpu_inputs(const float* x, size_t n, const std::vector<int32_t>& tokens, void* stream) const {
    const size_t count = tokens.size();
    if (count == 0) return true;
    if (count > (size_t) share_rows) return false;
    std::vector<void*> dst(count);
    std::vector<const void*> src(count);
    std::vector<size_t> bytes(count, n * sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        dst[i] = hrows + i * n;
        src[i] = x + (size_t) tokens[i] * n;
    }
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    const auto st = (cudaStream_t) stream;
    const cudaError_t submitted = cudaMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), count, &attr, &first, 1, st);
    // Drain even on a failed submission before the caller can reuse the shared pinned rows.
    const cudaError_t completed = cudaStreamSynchronize(st);
    return submitted == cudaSuccess && completed == cudaSuccess;
}

PromptHost::~PromptHost() {
    for (void* p : {(void*) ring, (void*) stage[0], (void*) stage[1], (void*) hrows, (void*) engram_rows,
                    (void*) stq_h_x, (void*) stq_h_x_f16, (void*) stq_peer_ret})
        if (p) cudaFreeHost(p);
    platform::free_aligned(act);
}

bool PromptHost::open(const DsModel& m, int pieces, int slots, bool vision, std::string& err) {
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd;
    bool has_stq = false;
    bool all_stq = !m.pack().experts.empty();
    for (const ExpertLayer& e : m.pack().experts) {
        slot = std::max<size_t>(slot, (size_t) staged_stride(e));
        const bool stq = layer_is_trellis(e);
        has_stq |= stq;
        all_stq &= stq;
    }
    const size_t stage_cap = all_stq ? 1 : (size_t) prefillp::kStageExperts;
    const bool wide_cpu = prefillp::adaptive_cpu_allowed(m.cards(), m.tiers().gpus.cards.size() > 1, has_stq,
                                                        m.tiers().reproducible, m.tiers().pool_workers) &&
                          !core::any_integrated_device();
    auto pin = [&](auto*& p, size_t bytes, unsigned flags) {
        if (bytes == 0) return true;
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        p = (std::remove_reference_t<decltype(p)>) v;
        pinned_ += bytes;
        return true;
    };
    constexpr unsigned kPortable = cudaHostAllocPortable;
    ring_pieces = pieces;
    bool ok = pin(ring, (size_t) pieces * slot, kPortable) &&
              pin(stage[0], stage_cap * slot, kPortable) &&
              pin(stage[1], stage_cap * slot, kPortable);
    // Each distinct input serves at least one pair. Quantize all inputs before overwriting them with outputs.
    auto cpu_buffers = [&](int rows) {
        if (pin(hrows, (size_t) rows * n * sizeof(float), kPortable)) {
            act = (uint8_t*) platform::alloc_aligned(kernels::cpu::kNativeActBytes * (size_t) rows, 64);
            if (act) {
                share_rows = rows;
                return true;
            }
            cudaFreeHost(hrows);
            hrows = nullptr;
            pinned_ -= (size_t) rows * n * sizeof(float);
        }
        cudaGetLastError();
        return false;
    };
    if (ok) ok = (wide_cpu && cpu_buffers(prefillp::kCpuShareRows)) ||
                 cpu_buffers(std::min(g.n_expert, prefillp::kShareRows));
    if (!ok || !act) {
        cudaGetLastError();
        err = "deepseek41: out of host memory for the prompt path's buffers";
        return false;
    }
    bytes_ = pinned_ + kernels::cpu::kNativeActBytes * (size_t) share_rows;
    // pages written once now, so the free memory the tier reads already lacks them
    auto take = [&](auto& v, size_t count) {
        v.assign(count, 0);
        bytes_ += count * sizeof(v[0]);
    };
    take(embed, (size_t) prefillp::kEmbedRows * n);
    const EngramInfo& en = m.pack().engram;
    if (!en.layers.empty()) {
        const size_t cols = (size_t) en.hash.n_cols();
        // pinned: the staging pieces' H2D copies must be able to run under the layers beside them
        const size_t rows_bytes = (size_t) prefillp::kEngramRows * cols * en.row_values * sizeof(float);
        if (!pin(engram_rows, rows_bytes, kPortable)) {
            err = "deepseek41: out of host memory for the Engram staging pieces";
            return false;
        }
        bytes_ += rows_bytes;
        engram_layer = (size_t) prefillp::kMaxChunk * cols * en.row_bytes;
        for (std::vector<uint8_t>& r : engram_raw) take(r, engram_layer * en.layers.size());
    }
    // a picture's decode and patch rows grow in its slot's vectors while it is read and are freed with images_done: standing
    // buffers sized for the largest picture would take RAM from the experts' homes at rest
    if (vision) images_.resize((size_t) slots);
    if (all_stq && m.cards() == 1 && m.gpus().cards.size() > 1) {
        bool any_non_p2p = false;
        const int main_dev = m.device();
        for (size_t i = 1; i < m.gpus().cards.size(); ++i) {
            const int pdev = m.gpus().cards[i].device;
            int can_01 = 0, can_10 = 0;
            if (cudaDeviceCanAccessPeer(&can_01, main_dev, pdev) != cudaSuccess || !can_01 ||
                cudaDeviceCanAccessPeer(&can_10, pdev, main_dev) != cudaSuccess || !can_10) {
                any_non_p2p = true;
                cudaGetLastError();
            }
        }
        if (any_non_p2p) {
            const int pre_f32 = std::min(prefillp::kMaxChunk, 8192);
            const int pre_f16 = pre_f32;
            const int64_t pre_ret = (int64_t) pre_f32 * (int64_t) g.n_used;
            const uint64_t need = (uint64_t) pre_f32 * n * 4ull + (uint64_t) pre_f16 * n * 2ull +
                                  (uint64_t) pre_ret * n * 4ull;
            const uint64_t budget = platform::ram_budget(nullptr, /*pinned=*/true);
            if (budget == 0 || budget >= need + (4ull << 30)) {
                ensure_stq_peer_host(pre_f32, pre_ret, g.n_embd, pre_f16);
            }
        }
    }
    return true;
}

void PromptHost::ensure_stq_peer_host(int f32_tokens, int64_t ret_rows, int n_embd, int f16_tokens) {
    if (n_embd <= 0) return;
    const size_t n = (size_t) n_embd;
    const int want_f16 = f16_tokens < 0 ? f32_tokens : f16_tokens;
    if (f32_tokens > stq_x_f32_cap) {
        const size_t new_f32 = (size_t) f32_tokens * n * sizeof(float);
        void* hx = nullptr;
        if (cudaHostAlloc(&hx, new_f32, cudaHostAllocPortable) == cudaSuccess) {
            const uint64_t old_bytes = (uint64_t) stq_x_f32_cap * n * sizeof(float);
            if (stq_h_x) cudaFreeHost(stq_h_x);
            pinned_ = pinned_ - old_bytes + (uint64_t) new_f32;
            bytes_ = bytes_ - old_bytes + (uint64_t) new_f32;
            stq_h_x = (float*) hx;
            stq_x_f32_cap = f32_tokens;
        } else {
            cudaGetLastError();
        }
    }
    if (want_f16 > stq_x_f16_cap) {
        const size_t new_f16 = (size_t) want_f16 * n * sizeof(uint16_t);
        void* hxf = nullptr;
        if (cudaHostAlloc(&hxf, new_f16, cudaHostAllocPortable) == cudaSuccess) {
            const uint64_t old_bytes = (uint64_t) stq_x_f16_cap * n * sizeof(uint16_t);
            if (stq_h_x_f16) cudaFreeHost(stq_h_x_f16);
            pinned_ = pinned_ - old_bytes + (uint64_t) new_f16;
            bytes_ = bytes_ - old_bytes + (uint64_t) new_f16;
            stq_h_x_f16 = (uint16_t*) hxf;
            stq_x_f16_cap = want_f16;
        } else {
            cudaGetLastError();
        }
    }
    if (ret_rows > stq_ret_rows) {
        const size_t new_bytes = (size_t) ret_rows * n * sizeof(float);
        void* hret = nullptr;
        if (cudaHostAlloc(&hret, new_bytes, cudaHostAllocPortable) == cudaSuccess) {
            const uint64_t old_bytes = (uint64_t) stq_ret_rows * n * sizeof(float);
            if (stq_peer_ret) cudaFreeHost(stq_peer_ret);
            pinned_ = pinned_ - old_bytes + (uint64_t) new_bytes;
            bytes_ = bytes_ - old_bytes + (uint64_t) new_bytes;
            stq_peer_ret = (float*) hret;
            stq_ret_rows = ret_rows;
        } else {
            cudaGetLastError();
        }
    }
}

bool PromptHost::set_ring(int pieces, std::string& err) {
    if (pieces == ring_pieces) return true;
    if (ring) cudaFreeHost(ring);
    pinned_ -= (uint64_t) ring_pieces * slot;
    bytes_ -= (uint64_t) ring_pieces * slot;
    ring = nullptr;
    ring_pieces = 0;
    if (pieces > 0 && cudaHostAlloc((void**) &ring, (size_t) pieces * slot, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        ring = nullptr;
        err = "deepseek41: out of host memory for the prompt path's ring";
        return false;
    }
    ring_pieces = pieces;
    pinned_ += (uint64_t) pieces * slot;
    bytes_ += (uint64_t) pieces * slot;
    return true;
}

PromptHost::Image* PromptHost::take_image() {
    return images_taken_ < (int) images_.size() ? &images_[(size_t) images_taken_++] : nullptr;
}

}  // namespace basalt::models::deepseek41
