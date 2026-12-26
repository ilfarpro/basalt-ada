#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::cpu_download() {
    if (cpu_maybe) {
        const size_t want = (size_t) T * N;
        if (m.cpu_x_n < want) {
            // a page-locked buffer of this size under host memory pressure: the watchdog names it here, not the layer
            core::progress_at("reading the prompt (batched): the CPU share's activations, page-locked at layer", l, p0);
            if (m.cpu_s != nullptr) cudaStreamSynchronize(m.cpu_s);
            if (m.cpu_x) cudaFreeHost(m.cpu_x);
            m.cpu_x = nullptr;
            m.cpu_x_n = 0;
            if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' activations";
                return false;
            }
            m.cpu_x_n = want;
        }
        if (m.cpu_s == nullptr) {
            if (cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_in, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[0]) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[1]) != cudaSuccess) {
                err = "prefill: cannot create the CPU experts' stream or events";
                return false;
            }
        }
        m.mixed32(T, m.cs);
        cudaEventRecord(m.cpu_ev_in, m.cs);
        cudaStreamWaitEvent(m.cpu_s, m.cpu_ev_in, 0);
        cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s);
        cudaEventRecord(m.cpu_ev_x, m.cpu_s);
        core::progress_at("reading the prompt (batched): layer", l, p0);
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    // Width-safe by construction: everything the chunk's width moves - this chunk's rows per expert, the stream
    // count, the fewest-rows-first order that used to pick - must not touch the choice, or the same prompt read
    // at another width runs other experts on the CPU, and the CPU rounds an expert differently from the MMQ
    // path.  So the choice is one threshold on a fixed hash of (layer, expert): the pair goes to the CPU at
    // every width, its rows splitting across its chunks however the chunking splits them, and the share is the
    // expected share of the layer's routed experts - hot ones included, which is why a job takes MAXT rows at
    // most and a hot expert runs as several jobs (a token's CPU output is bitwise its own job's, so the split
    // moves no bits).  Residency and blob availability stay in the predicate: the cache's own table, not the
    // residency of this read (the slots a read lends follow its loan), a resident expert costs the GPU nothing
    // to keep, and the CPU needs the host bytes.  The share now means what it says: with it at s, a pair's
    // expert is on the CPU when hash(l, e) <= s * 2^64; at 0 no expert is, which is the width gates' control.
    if (!cpu_maybe || m.cpu_share_now <= 0.0) return;
    // 2^64 rounds up at shares very near 1; a double of exactly 2^64 would be out of uint64's range, so it means all-ones
    const double gd = m.cpu_share_now * 18446744073709551616.0;
    const uint64_t gate = gd >= 18446744073709551616.0 ? ~0ull : (uint64_t) gd;
    for (int32_t e = 0; e < m.g->n_expert; ++e) {
        const int32_t c = m.cnt[(size_t) e];
        if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!owner_peer.empty() && owner_peer[(size_t) e] >= 0) ||
            (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
            continue;
        int fd = -1;
        uint64_t fo = 0;
        if (!(m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo))) continue;
        uint64_t h = (uint64_t) (uint32_t) l << 32 | (uint32_t) e;   // splitmix64's finalizer: a fixed pair, a fixed value
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        h ^= h >> 31;
        if (h > gate) continue;   // at share 1 the gate is ~0, so every pair passes
        if (on_cpu.empty()) on_cpu.assign((size_t) m.g->n_expert, 0);
        on_cpu[(size_t) e] = 1;
        rows_cpu += c;
        ++n_cpu;
    }
    rows_local -= rows_cpu;
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // same as the activations above: the name goes on the page-locked allocation, not on the layer
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cs != nullptr) cudaStreamSynchronize(m.cs);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < (size_t) T * act_stride) m.cpu_nact.resize((size_t) T * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_need.assign((size_t) T, 0);   // the tokens the CPU's experts read
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            const uint8_t* blob = m.src->blob(l, e);
            if (blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            const kc::NativeFmt* efmt = nullptr;
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                efmt = &per_fmts->back();
            }
            // a hot expert's rows run as several jobs: one ExpertJobMulti holds MAXT rows at most
            for (int32_t r0 = 0; r0 < m.cnt[(size_t) e]; r0 += kc::MAXT) {
                kc::ExpertJobMulti j;
                j.blob = blob;
                j.fmt = efmt;
                const int32_t nt = std::min((int32_t) kc::MAXT, m.cnt[(size_t) e] - r0);
                j.nt = nt;
                for (int32_t r = 0; r < nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + r0 + r;
                    const int32_t tk = src_h[(size_t) pr];
                    m.cpu_need[(size_t) tk] = 1;
                    if (q2) j.act[r] = &m.cpu_actq[(size_t) tk];
                    else j.nact[r] = m.cpu_nact.data() + (size_t) tk * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                m.cpu_jobs.push_back(j);
            }
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, &cpu_ms = cpu_ms, q2, T = T, &owner = owner, act_stride, per_fmts]() -> bool {
            const core::OnDevice od(m.device);
            const auto t0 = Clock::now();
            cudaEventSynchronize(m.cpu_ev_x);   // the activations are on the host
            for (int64_t t = 0; t < T; ++t) {
                if (!m.cpu_need[(size_t) t]) continue;
                if (q2) kc::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                else kc::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * act_stride);
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
