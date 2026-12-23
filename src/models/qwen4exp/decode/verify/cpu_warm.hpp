#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <atomic>
#include <vector>

namespace basalt::core {

// The CPU tier's cache warm-up.  After layer l's doorbell the parked pool workers score layer l + 1's router on layer
// l's FFN input (the ring's q8_1 rows; the router in 4-bit with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every token's top k, rank the
// predicted experts only the CPU holds by their summed weight, and read the likeliest one into their caches.  The next
// batch stops the work; the experts are computed as before.
struct CpuWarm {
    static constexpr int kMaxWarm = 4;
    static constexpr float kDutyOn = 0.26f;
    static constexpr float kDutyOff = 0.20f;
    static constexpr float kMinMisses = 0.5f;
    static constexpr float kEmaAlpha = 0.25f;

    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    int n_expert = 0, n_embd = 0, k = 0;
    std::vector<basalt::kernels::cpu::NativeFmt> fmts;   ///< [n_layers] per-layer expert blob layout
    ExpertSource* src = nullptr;
    basalt::kernels::cpu::ExpertPool* pool = nullptr;
    int n_groups = 1;
    std::vector<float> layer_duty;      ///< [n_layers] EWMA of pool / (wait + pool)
    std::vector<float> layer_misses;    ///< [n_layers] EWMA of distinct CPU-only routed experts
    std::vector<uint8_t> layer_warm_on; ///< [n_layers] hysteresis gate for warming this layer
    // the job in flight
    int layer = 0, n_tok = 0, max_warm = kMaxWarm;
    const uint8_t* xq = nullptr;                      ///< the ring's q8_1 rows, tokens back to back
    const int32_t* res0 = nullptr, *res1 = nullptr;   ///< the layer's CUDA0 / peer0 residency (res1 may be null)
    const int32_t* xres[basalt::kernels::kDmMaxX] = {};
    int n_xres = 0;
    std::vector<float> logits;                        ///< [kVerifyDmMaxRows][n_expert]
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    struct Span { const uint8_t* p; uint32_t n; };
    std::vector<Span> spans[basalt::kernels::cpu::ExpertPool::kMaxGroups];
    struct alignas(64) GroupNext { std::atomic<int> i{0}; };
    GroupNext next_span[basalt::kernels::cpu::ExpertPool::kMaxGroups];
    std::atomic<uint64_t> sink{0};
};

namespace verify_detail {
void warm_select(CpuWarm& c);
void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop);
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4);
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs);
}

}  // namespace basalt::core
