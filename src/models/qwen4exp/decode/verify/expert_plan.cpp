#include "common.hpp"
#include "expert_plan.hpp"
#include "table_puts.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// A host-to-device upload in pieces of at most kSmallCopy bytes: a copy that small passes the expert copies queued on
// the card's copy engine (an adaptive round's), a larger one waits behind all of them.
constexpr size_t kSmallCopy = 16384;
static cudaError_t copy_small(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    for (size_t o = 0; o < bytes; o += kSmallCopy) {
        const cudaError_t e = cudaMemcpyAsync((uint8_t*) dst + o, (const uint8_t*) src + o, std::min(kSmallCopy, bytes - o),
                                              cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// The residency tables the window classifies with: host_res and the peer's, as they are now (between windows).
// Each upload is queued on the stream that reads it (CUDA0's window, the peer's): a plain cudaMemcpy from pageable
// memory may return before its DMA lands, and the window's route kernel would then read a table half old, half new
// (an expert with two tiers in one ring).
bool Verifier::dm_sync(std::string& err) {
    DecMoe* d = dm_;
    const size_t LE = d->shadow0.size();
    std::vector<uint32_t>& ch = d->put_i;
    auto diff_indices = [&](const int32_t* now, const std::vector<int32_t>& sh) {
        ch.clear();
        if (std::memcmp(now, sh.data(), LE * 4) == 0) return;
        for (size_t i = 0; i < LE; ++i)
            if (now[i] != sh[i]) ch.push_back((uint32_t) i);
    };
    uint8_t* pin = nullptr;
    if (d->pin != nullptr) {
        pin = d->pin + (size_t) d->pin_i * d->pin_stride;
        d->pin_i = (d->pin_i + 1) % DecMoe::kPinSlots;
    }
    int32_t* const pin_res0 = (int32_t*) pin;
    unsigned long long* const pin_ptab0 = (unsigned long long*) (pin + (pin ? (size_t) LE * 4 : 0));
    int32_t* const pin_res1 = (int32_t*) (pin + (pin ? (size_t) LE * 12 : 0));
    unsigned long long* const pin_ptab1 = (unsigned long long*) (pin + (pin ? (size_t) LE * 16 : 0));
    auto slot_addr0 = [&](int32_t slot) {
        return slot >= 0 ? (unsigned long long) (hits_.cache_base + (hits_.slot_off ? (size_t) hits_.slot_off[slot]
                                                                                    : (size_t) slot * hits_.blob))
                         : 0ull;
    };
    // Main GPU residency (d->res0, hits_.d_res mirror, d->ptab0): sparse kernel-arg launches when small,
    // copy_small span upload for wholesale changes (e.g. first window).
    diff_indices(hits_.h_res, d->shadow0);
    if (!ch.empty()) {
        decode_events().tag(1u << 4);
        int32_t* const d_res_mirror =
            (hits_.d_res != nullptr && hits_.d_res != d->res0) ? const_cast<int32_t*>(hits_.d_res) : nullptr;
        const OnDevice on(device_);
        if (ch.size() <= (size_t) basalt::kernels::kDmResPutMax * 4) {
            basalt::kernels::DmResPut rp;
            rp.res = d->res0;
            rp.res2 = d_res_mirror;
            rp.ptab = d->ptab0;
            for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmResPutMax) {
                rp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmResPutMax);
                for (int j = 0; j < rp.n; ++j) {
                    const uint32_t idx = ch[k + (size_t) j];
                    const int32_t slot = hits_.h_res[idx];
                    rp.idx[j] = idx;
                    rp.slot[j] = slot;
                    if (rp.ptab != nullptr) rp.ptr[j] = slot_addr0(slot);
                }
                if (!basalt::kernels::dec_moe_res_put(rp, cs_)) {
                    mirror_unknown(d->shadow0);
                    err = "verify: device-planned MoE residency update";
                    return false;
                }
            }
            for (const uint32_t idx : ch) d->shadow0[idx] = hits_.h_res[idx];
        } else {
            const size_t a = ch.front(), b = (size_t) ch.back() + 1;
            const int32_t* src = hits_.h_res + a;
            if (pin) { std::memcpy(pin_res0 + a, src, (b - a) * 4); src = pin_res0 + a; }
            if (copy_small(d->res0 + a, src, (b - a) * 4, cs_) != cudaSuccess ||
                (d_res_mirror != nullptr && copy_small(d_res_mirror + a, src, (b - a) * 4, cs_) != cudaSuccess)) {
                mirror_unknown(d->shadow0);
                err = "verify: device-planned MoE residency upload";
                return false;
            }
            if (d->ptab0 != nullptr) {
                std::vector<unsigned long long> pv;
                unsigned long long* p = pin_ptab0 + a;
                if (!pin) { pv.resize(b - a); p = pv.data(); }
                for (size_t i = a; i < b; ++i) p[i - a] = slot_addr0(hits_.h_res[i]);
                if (copy_small(d->ptab0 + a, p, (b - a) * 8, cs_) != cudaSuccess) {
                    mirror_unknown(d->shadow0);
                    err = "verify: glue table upload";
                    return false;
                }
            }
            std::memcpy(d->shadow0.data() + a, hits_.h_res + a, (b - a) * 4);
        }
    }
    ch.clear();
    if (d->pdev >= 0) diff_indices(peer_->residency().data(), d->shadow1);
    if (!ch.empty()) {
        decode_events().tag(1u << 5);
        const int32_t* now = peer_->residency().data();
        const size_t a = ch.front(), b = (size_t) ch.back() + 1;
        {
            const OnDevice on(device_);
            if (ch.size() <= (size_t) basalt::kernels::kDmResPutMax * 4) {
                basalt::kernels::DmResPut rp;
                rp.res = d->res1;
                for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmResPutMax) {
                    rp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmResPutMax);
                    for (int j = 0; j < rp.n; ++j) {
                        const uint32_t idx = ch[k + (size_t) j];
                        rp.idx[j] = idx;
                        rp.slot[j] = now[idx];
                    }
                    if (!basalt::kernels::dec_moe_res_put(rp, cs_)) {
                        mirror_unknown(d->shadow1);
                        err = "verify: device-planned MoE peer residency update";
                        return false;
                    }
                }
            } else {
                const int32_t* src = now + a;
                if (pin) { std::memcpy(pin_res1 + a, src, (b - a) * 4); src = pin_res1 + a; }
                if (copy_small(d->res1 + a, src, (b - a) * 4, cs_) != cudaSuccess) {
                    mirror_unknown(d->shadow1);
                    err = "verify: device-planned MoE peer residency upload";
                    return false;
                }
            }
        }
        auto addr = [&](size_t i) {
            return now[i] >= 0 ? (unsigned long long) peer_->slot_address(now[i]) : 0ull;
        };
        const OnDevice on(d->pdev);
        if (ch.size() > (size_t) basalt::kernels::kDmTablePutMax * 4) {   // a wholesale change (the first window)
            std::vector<unsigned long long> pv;
            unsigned long long* p = pin_ptab1 + a;
            if (!pin) { pv.resize(b - a); p = pv.data(); }
            for (size_t i = a; i < b; ++i) p[i - a] = addr(i);
            if (cudaMemcpyAsync(d->ptab + a, p, (b - a) * 8, cudaMemcpyHostToDevice, d->ps) != cudaSuccess) {
                mirror_unknown(d->shadow1);
                err = "verify: device-planned MoE peer table upload";
                return false;
            }
        } else {
            // the changed entries ride in kernel arguments: the peer window behind them on the stream never waits
            // for the refill copies queued ahead of it on the card's copy engine
            basalt::kernels::DmTablePut tp;
            tp.tab = d->ptab;
            for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmTablePutMax) {
                tp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmTablePutMax);
                for (int j = 0; j < tp.n; ++j) {
                    tp.idx[j] = ch[k + (size_t) j];
                    tp.val[j] = addr(ch[k + (size_t) j]);
                }
                if (!basalt::kernels::dec_moe_table_put(tp, d->ps)) {
                    mirror_unknown(d->shadow1);
                    err = "verify: device-planned MoE peer table update";
                    return false;
                }
            }
        }
        for (const uint32_t idx : ch) d->shadow1[idx] = now[idx];
    }
    // further peers: sparse kernel-arg update when small, pageable copy_small for wholesale changes
    for (DecMoe::XPeer& x : d->xp) {
        const int32_t* now = x.peer->residency().data();
        diff_indices(now, x.shadow);
        if (ch.empty()) continue;
        const size_t a = ch.front(), b = (size_t) ch.back() + 1;
        {
            const OnDevice on(device_);
            if (ch.size() <= (size_t) basalt::kernels::kDmResPutMax * 4) {
                basalt::kernels::DmResPut rp;
                rp.res = x.res;
                for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmResPutMax) {
                    rp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmResPutMax);
                    for (int j = 0; j < rp.n; ++j) {
                        const uint32_t idx = ch[k + (size_t) j];
                        rp.idx[j] = idx;
                        rp.slot[j] = now[idx];
                    }
                    if (!basalt::kernels::dec_moe_res_put(rp, cs_)) {
                        mirror_unknown(x.shadow);
                        err = "verify: device-planned MoE residency update of a further peer";
                        return false;
                    }
                }
            } else {
                if (copy_small(x.res + a, now + a, (b - a) * 4, cs_) != cudaSuccess) {
                    mirror_unknown(x.shadow);
                    err = "verify: device-planned MoE residency upload of a further peer";
                    return false;
                }
            }
        }
        auto addr = [&](size_t i) {
            return now[i] >= 0 ? (unsigned long long) x.peer->slot_address(now[i]) : 0ull;
        };
        const OnDevice on(x.dev);
        if (ch.size() > (size_t) basalt::kernels::kDmTablePutMax * 4) {   // a wholesale change (the first window)
            std::vector<unsigned long long> pv(b - a);
            for (size_t i = a; i < b; ++i) pv[i - a] = addr(i);
            if (cudaMemcpyAsync(x.ptab + a, pv.data(), (b - a) * 8, cudaMemcpyHostToDevice, x.ps) != cudaSuccess) {
                mirror_unknown(x.shadow);
                err = "verify: device-planned MoE table upload of a further peer";
                return false;
            }
        } else {
            basalt::kernels::DmTablePut tp;
            tp.tab = x.ptab;
            for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmTablePutMax) {
                tp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmTablePutMax);
                for (int j = 0; j < tp.n; ++j) {
                    tp.idx[j] = ch[k + (size_t) j];
                    tp.val[j] = addr(ch[k + (size_t) j]);
                }
                if (!basalt::kernels::dec_moe_table_put(tp, x.ps)) {
                    mirror_unknown(x.shadow);
                    err = "verify: device-planned MoE table update of a further peer";
                    return false;
                }
            }
        }
        for (const uint32_t idx : ch) x.shadow[idx] = now[idx];
    }
    return true;
}

unsigned int* Verifier::landed_words() const { return dm_ != nullptr && dm_->landed_pin != nullptr ? dm_->landed : nullptr; }

bool Verifier::landed_ok() const {
    if (landed_words() == nullptr || !landed_glue_ || !tail_on()) return false;
    for (int t = 1; t <= solo_max_t(); ++t)
        if ((ar_off_ ? exec_nr_[t] : exec_[t]) == nullptr || (ar_off_ ? stale_nr_[t] : stale_[t])) return false;
    if (device_ < 0 || device_ >= 64) return false;
    static std::atomic<int> cap[64];
    int ok = cap[device_].load(std::memory_order_acquire);
    if (ok == 0) {
        int engines = 0, concurrent = 0, integrated = 1;
        const bool queried =
            cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_) == cudaSuccess;
        if (!queried) (void) cudaGetLastError();
        ok = (queried && engines > 0 && concurrent != 0 && integrated == 0) ? 1 : 2;
        cap[device_].store(ok, std::memory_order_release);
    }
    return ok == 1;
}

bool Verifier::landed_need(uint32_t round, std::string& err) {
    if (landed_words() == nullptr) return true;
    const OnDevice on_device(device_);
    uint32_t* src = dm_->landed_pin + dm_->landed_i;
    dm_->landed_i = (dm_->landed_i + 1) % DecMoe::kPinSlots;
    *src = round;
    if (cudaMemcpyAsync(dm_->landed + dm_->rings, src, 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = "verify: the landed words' upload";
        return false;
    }
    return true;
}

bool Verifier::dm_fence(cudaStream_t s) {
    if (!tail_on()) return true;
    const OnDevice on_device(device_);
    if (fence_ev_ == nullptr && cudaEventCreateWithFlags(&fence_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        fence_ev_ = nullptr;
        return false;
    }
    return cudaEventRecord(fence_ev_, cs_) == cudaSuccess && cudaStreamWaitEvent(s, fence_ev_, 0) == cudaSuccess;
}

}  // namespace basalt::core
