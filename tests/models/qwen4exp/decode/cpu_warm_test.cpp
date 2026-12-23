// tests/models/qwen4exp/decode/cpu_warm_test.cpp - unit test for CpuWarm selection, 3+ GPU filtering, mixed formats,
// CCX-aligned span partitioning, and stop interruption.
#include "cpu_warm.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using basalt::core::CpuWarm;
using basalt::core::ExpertSource;
using basalt::core::verify_detail::warm_job;
using basalt::core::verify_detail::warm_select;
namespace cpu = basalt::kernels::cpu;

struct MockSource final : ExpertSource {
    std::map<std::pair<int64_t, int64_t>, std::vector<uint8_t>> blobs;
    const uint8_t* blob(int64_t l, int64_t e) override { return resident_blob(l, e); }
    const uint8_t* resident_blob(int64_t l, int64_t e) const override {
        auto it = blobs.find({l, e});
        return it == blobs.end() ? nullptr : it->second.data();
    }
    int64_t reads() const override { return 0; }
};

bool check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "cpu_warm_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool blob_covered_exactly(const uint8_t* base, const cpu::NativeFmt& f,
                          const CpuWarm& cw, int G) {
    std::vector<uint8_t> cover(f.bytes, 0);
    for (int g = 0; g < G; ++g) {
        for (const auto& sp : cw.spans[g]) {
            if (sp.p < base || sp.p + sp.n > base + f.bytes) continue;
            const size_t off = (size_t) (sp.p - base);
            for (size_t i = 0; i < sp.n; ++i) {
                if (cover[off + i] != 0) return false;
                cover[off + i] = 1;
            }
        }
    }
    // Every byte of gate, up, and down rows must be covered exactly once.
    const size_t gu_end = f.gu_row * (size_t) f.n_ff;
    const size_t up_end = f.up_off + f.up_row * (size_t) f.n_ff;
    const size_t d_end = f.down_off + f.d_row * (size_t) f.n_embd;
    for (size_t i = 0; i < gu_end; ++i) if (!cover[i]) return false;
    for (size_t i = f.up_off; i < up_end; ++i) if (!cover[i]) return false;
    for (size_t i = f.down_off; i < d_end; ++i) if (!cover[i]) return false;
    return true;
}

}  // namespace

int main() {
    cpu::NativeFmt f0, f1;
    std::string err;
    if (!check(cpu::native_fmt(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2560, 640, f0, err), "native_fmt Q6_K/Q8_0")) return 1;
    if (!check(cpu::native_fmt(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2560, 640, f1, err), "native_fmt Q8_0/Q8_0")) return 1;
    if (!check(f0.bytes != f1.bytes && f0.down_off != f1.down_off, "mixed layer blob sizes differ")) return 1;

    constexpr int NE = 32, K = 8, G = 4;
    MockSource src;
    // Experts 0..7 are candidates with descending logits; 0 on res0, 1 on res1, 2 on xres[0], 3 missing in RAM.
    for (int e : {4, 5, 6, 7, 8, 9}) {
        src.blobs[{0, e}].assign(f0.bytes, (uint8_t) (0x10 + e));
        src.blobs[{1, e}].assign(f1.bytes, (uint8_t) (0x20 + e));
    }
    std::vector<int32_t> res0(NE, -1), res1(NE, -1), xres0(NE, -1);
    res0[0] = 0;
    res1[1] = 0;
    xres0[2] = 0;

    CpuWarm cw;
    cw.n_expert = NE;
    cw.n_embd = 2560;
    cw.k = K;
    cw.fmts = {f0, f1};
    cw.src = &src;
    cw.n_groups = G;
    cw.n_tok = 2;
    cw.res0 = res0.data();
    cw.res1 = res1.data();
    cw.xres[0] = xres0.data();
    cw.n_xres = 1;
    cw.logits.assign((size_t) 2 * NE, -10.0f);
    for (int e = 0; e < 10; ++e) {
        cw.logits[(size_t) e] = 20.0f - (float) e;
        cw.logits[(size_t) NE + (size_t) e] = 20.0f - (float) e;
    }

    // Layer 0 (Q6_K/Q8_0): picks must be {4, 5, 6, 7} (skipping res0=0, res1=1, xres0=2, null=3).
    cw.layer = 0;
    warm_select(cw);
    const int expected_l0[4] = {4, 5, 6, 7};
    for (int e : expected_l0) {
        if (e < 4 + CpuWarm::kMaxWarm)
            if (!check(blob_covered_exactly(src.blobs[{0, e}].data(), f0, cw, G), "layer 0 expert covered exactly")) return 1;
    }
    // Excluded experts must not appear in any span.
    for (int g = 0; g < G; ++g) {
        for (const auto& sp : cw.spans[g]) {
            if (!check(sp.n > 0 && sp.n <= (64u << 10), "span chunk bounded by 64 KiB")) return 1;
            bool in_picked = false;
            for (int i = 0; i < CpuWarm::kMaxWarm; ++i) {
                const uint8_t* b = src.blobs[{0, expected_l0[i]}].data();
                if (sp.p >= b && sp.p + sp.n <= b + f0.bytes) in_picked = true;
            }
            if (!check(in_picked, "span belongs only to picked CPU-only resident experts")) return 1;
        }
    }
    // Verify compute order within group 0: first picked expert's gate rows before up rows before down rows.
    {
        const uint8_t* b4 = src.blobs[{0, 4}].data();
        const auto& s0 = cw.spans[0];
        if (!check(s0.size() >= 3 && s0[0].p == b4, "group 0 starts with hottest expert gate rows")) return 1;
        bool saw_up = false, saw_down = false;
        for (const auto& sp : s0) {
            if (sp.p < b4 || sp.p >= b4 + f0.bytes) break;
            const size_t off = (size_t) (sp.p - b4);
            if (off >= f0.down_off) {
                saw_down = true;
            } else if (off >= f0.up_off) {
                if (!check(!saw_down, "up rows come before down rows")) return 1;
                saw_up = true;
            } else {
                if (!check(!saw_up && !saw_down, "gate rows come before up/down rows")) return 1;
            }
        }
        if (!check(saw_up && saw_down, "group 0 spans include up and down rows")) return 1;
    }

    // Layer 1 (different blob size Q8_0/Q8_0): verify mixed-format per-layer selection works cleanly.
    cw.layer = 1;
    warm_select(cw);
    for (int i = 0; i < CpuWarm::kMaxWarm; ++i) {
        const int e = expected_l0[i];
        if (!check(blob_covered_exactly(src.blobs[{1, e}].data(), f1, cw, G), "layer 1 Q8_0 expert covered exactly")) return 1;
    }

    // Exercise warm_job phase 2 streaming and immediate stop handling.
    {
        std::atomic<bool> stop{false};
        cw.ready.store(1, std::memory_order_release);
        warm_job(&cw, 1, 1, stop);
        if (!check(cw.next_span[0].i.load() >= (int) cw.spans[0].size(), "warm_job drains group 0 spans")) return 1;

        cw.next_span[0].i.store(0, std::memory_order_relaxed);
        stop.store(true, std::memory_order_release);
        warm_job(&cw, 1, 1, stop);
    }

    // Verify per-job max_warm capping (0, 1, 2 experts).
    auto count_covered = [&](const CpuWarm& c, const cpu::NativeFmt& f, int lay_idx) {
        int cnt = 0;
        for (int e = 4; e < 10; ++e) {
            auto it = src.blobs.find({lay_idx, e});
            if (it == src.blobs.end()) continue;
            const uint8_t* b = it->second.data();
            bool any = false;
            for (int g = 0; g < G && !any; ++g)
                for (const auto& sp : c.spans[g])
                    if (sp.p >= b && sp.p + sp.n <= b + f.bytes) { any = true; break; }
            if (any) ++cnt;
        }
        return cnt;
    };
    cw.layer = 0;
    cw.max_warm = 0;
    warm_select(cw);
    for (int g = 0; g < G; ++g)
        if (!check(cw.spans[g].empty(), "max_warm=0 emits no spans")) return 1;

    cw.max_warm = 1;
    warm_select(cw);
    if (!check(count_covered(cw, f0, 0) == 1 && blob_covered_exactly(src.blobs[{0, 4}].data(), f0, cw, G),
               "max_warm=1 emits only the top CPU expert")) return 1;

    cw.max_warm = 2;
    warm_select(cw);
    if (!check(count_covered(cw, f0, 0) == 2 &&
               blob_covered_exactly(src.blobs[{0, 4}].data(), f0, cw, G) &&
               blob_covered_exactly(src.blobs[{0, 5}].data(), f0, cw, G),
               "max_warm=2 emits only the top two CPU experts")) return 1;

    cw.max_warm = CpuWarm::kMaxWarm;

    // Check layer with no resident CPU experts clears spans cleanly.
    cw.layer = 0;
    for (int e = 4; e < 10; ++e) res0[(size_t) e] = e;
    warm_select(cw);
    for (int g = 0; g < G; ++g)
        if (!check(cw.spans[g].empty(), "spans cleared when all top experts are on GPUs")) return 1;

    std::printf("cpu_warm_test: all checks passed\n");
    return 0;
}
