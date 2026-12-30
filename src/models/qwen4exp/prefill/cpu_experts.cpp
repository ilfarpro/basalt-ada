#include "experts.hpp"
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
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    // Width-safe by construction: keyed on a fixed hash of (layer, expert), never on chunk row counts.
    if (!cpu_maybe || m.cpu_share_now <= 0.0) return;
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
        uint64_t h = (uint64_t) (uint32_t) l << 32 | (uint32_t) e;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        h ^= h >> 31;
        if (h > gate) continue;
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
        if (!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: cannot create the CPU experts' stream";
            return false;
        }
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // The routing sync has already retired the previous layer's upload.
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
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
        m.cpu_inputs.group((size_t) T, src_h + r0c, (size_t) rows_cpu);
        const size_t inputs = m.cpu_inputs.tokens.size();
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < inputs) m.cpu_actq.resize(inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < inputs * act_stride) m.cpu_nact.resize(inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            const uint8_t* const blob = m.src->blob(l, e);
            if (blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            const kc::NativeFmt* fmt_ptr = nullptr;
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                fmt_ptr = &per_fmts->back();
            }
            for (int32_t r0 = 0; r0 < m.cnt[(size_t) e]; r0 += kc::MAXT) {
                const int32_t nt = std::min<int32_t>(kc::MAXT, m.cnt[(size_t) e] - r0);
                kc::ExpertJobMulti j;
                j.blob = blob;
                j.fmt = fmt_ptr;
                j.nt = nt;
                for (int32_t r = 0; r < nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + r0 + r;
                    const size_t slot = (size_t) m.cpu_inputs.slot[(size_t) src_h[(size_t) pr]];
                    if (q2) j.act[r] = &m.cpu_actq[slot];
                    else j.nact[r] = m.cpu_nact.data() + slot * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                m.cpu_jobs.push_back(j);
            }
        }
        if (copy_cpu_inputs(m.cpu_rows, m.mixed, (size_t) N, m.cpu_inputs.tokens, m.cpu_s) != cudaSuccess) {
            cudaStreamSynchronize(m.cpu_s);
            err = "prefill: cannot submit CPU expert inputs";
            return false;
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, q2, inputs, &owner = owner, act_stride, per_fmts]() -> bool {
            const core::OnDevice od(m.device);
            if (cudaStreamSynchronize(m.cpu_s) != cudaSuccess) return false;
            // Each input may feed several jobs. Finish all quantization before any job writes back to cpu_rows.
            for (size_t i = 0; i < inputs; ++i) {
                const float* x = m.cpu_rows + i * N;
                if (q2) kc::act_quant_any(x, (int) N, m.cpu_actq[i]);
                else kc::native_quant_act(cf, x, m.cpu_nact.data() + i * act_stride);
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
