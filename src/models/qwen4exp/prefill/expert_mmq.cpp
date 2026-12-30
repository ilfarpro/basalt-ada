#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {
// --exp concur9_logit_hash=6: an on-device FNV hash of each first-chunk MMQ group's inputs and outputs, read
// after the group's down product (stream-ordered), 8 bytes each to a pinned table printed at the chunk's end.
struct MqhSink {
    uint64_t* pin = nullptr;                  // the hashes' pinned landing table
    uint64_t* dev = nullptr;                  // the hash kernels' device result word, reused per call
    uint64_t* scratch = nullptr;              // the hash kernels' device parts, per stream: one sink per stream
    std::vector<std::array<int64_t, 4>> lab;  // tag, layer, group row start, expert in group
    size_t n = 0, cap = 0;
    bool bad = false;
};
MqhSink& mqh() { static MqhSink s; return s; }
MqhSink& mqhc() { static MqhSink s; return s; }   // level 10's own sink: the copy stream's hashes, keyed
// (13, layer, expert, slot): a staged slot's bytes as the copy stream has just written them, before any gather
bool dbg6() { return basalt::core::exp_flag("concur9_logit_hash", 0) >= 6; }
int dbg_lvl() { return (int) basalt::core::exp_flag("concur9_logit_hash", 0); }   // 8: skip the staged blob's
// hash (9), 9: also the gathered gate/up bytes' (7) - each extra hash is stream work that can close the very
// timing window a divergent run needs to open, so the levels peel coverage off until the flake returns;
// 10: level 8's coverage plus tag 13, each staged slot's bytes hashed on the copy stream right after its DMA;
// 11: level 10's coverage, tag 9 back on for EVERY use (resident blobs included, hashed on the compute stream
// at the gather) and tag 10's meta carrying the real arena slot of a resident expert instead of -1
// 13: level 12's coverage plus tag 20, every complement expert's bytes as the load left them in the page-locked
// arena (core/expert_source.cpp), hashed once before any prefill.  That 64 GiB scan closes the flake's window too
// (20/20 clean against level 12's 2/10 -- reading the whole arena shifts the run's timing like any other stall),
// so it fires at 13 and at 15+ where costlier probes already closed the window, but not at 14; a flake must first
// survive to be witnessed
// 14: level 12's coverage -- the pre-hash dropped, so the flake's rate is its own -- plus the host sides that cost
// no reading: tag 15 also covers the main ring's source pointer, and tag 22 re-hashes the whole complement after
// the run's last group is done, off the prefill.  A slot whose device hash (13, 9) differs while the run's tag 22
// matches every other run's was copied wrong, not stored wrong; a tag 22 that moved is the arena itself
// 15: level 14 plus tag 16, the staged blobs' host bytes hashed where the DMA is issued -- seconds of reading
// inside the copy loop, which is the serialization that hides the flake
void mqh_init_sink(MqhSink& z) {
    if (z.pin || z.bad) return;
    z.cap = 1u << 20;
    if (basalt::core::host_alloc((void**) &z.pin, z.cap * 8, cudaHostAllocDefault) != cudaSuccess) z.bad = true;
    else if (cudaMalloc((void**) &z.dev, 8) != cudaSuccess) z.bad = true;
}
void mqh_init() {
    mqh_init_sink(mqh());
    if (dbg_lvl() >= 10) mqh_init_sink(mqhc());
}
void mqh_hash(const void* p, size_t bytes, int tag, int64_t l, int64_t j0, int q, cudaStream_t s) {
    MqhSink& z = mqh();
    if (z.bad || z.n >= z.cap) return;
    mmq::debug_hash(p, bytes, z.dev, &z.scratch, s);
    cudaMemcpyAsync(z.pin + z.n, z.dev, 8, cudaMemcpyDeviceToHost, s);
    z.lab.push_back({tag, l, j0, q});
    ++z.n;
}
void mqh_val(uint64_t v, int tag, int64_t l, int64_t j0, int q) {   // a plain value in the table's next slot
    MqhSink& z = mqh();
    if (z.bad || z.n >= z.cap) return;
    z.pin[z.n] = v;
    z.lab.push_back({tag, l, j0, q});
    ++z.n;
}
void mqhc_hash(const void* p, size_t bytes, int64_t l, int64_t e, int64_t sl, cudaStream_t s) {
    MqhSink& z = mqhc();
    if (z.bad || z.n >= z.cap) return;
    mmq::debug_hash(p, bytes, z.dev, &z.scratch, s);
    cudaMemcpyAsync(z.pin + z.n, z.dev, 8, cudaMemcpyDeviceToHost, s);
    z.lab.push_back({13, l, e, sl});
    ++z.n;
}
void mqh_flush_sink(MqhSink& z, cudaStream_t s) {
    if (z.bad || z.n == 0) return;
    cudaStreamSynchronize(s);
    for (size_t i = 0; i < z.n; ++i)
        basalt::log::info("basalt prefill", "MMQH %lld %lld %lld %lld %016llx", (long long) z.lab[i][0],
                          (long long) z.lab[i][1], (long long) z.lab[i][2], (long long) z.lab[i][3],
                          (unsigned long long) z.pin[i]);
    z.n = 0;
    z.lab.clear();
    cudaFreeHost(z.pin);
    cudaFree(z.dev);
    cudaFree(z.scratch);
    z.pin = nullptr, z.dev = nullptr, z.scratch = nullptr, z.cap = 0;   // one table per process
}
void mqh_flush(cudaStream_t s) { mqh_flush_sink(mqh(), s); }
}  // namespace

// level 10: hash a staged slot's bytes on the copy stream, right after the DMA that filled it and after the
// copied event is recorded: what a later gather reads must match what this hash saw, stream order aside
void dbg_slot_copy_hash(const void* p, size_t bytes, int64_t l, int64_t e, int sl, cudaStream_t s) {
    if (!dbg6() || dbg_lvl() < 10 || p == nullptr) return;
    mqhc_hash(p, bytes, l, e, sl, s);
}

// level 12: the ahead copy's host source at the moment its DMA is issued.  15 carries the pointer -- which home
// in the page-locked complement the expert resolved to, where a differing value means the plan, not the bytes,
// differed.  15 hashes the bytes themselves: reading them costs seconds inside the copy loop, which is exactly the
// serialization that hides the flake, so it waits until the cheaper load-time hash (level 13's tag 20) has said
// whether the complement itself is unstable.  Read them with the slot's tag 13: a source that differs across
// runs was unstable under the copy; a source that matches while 13 differs puts the difference in the copy.
void dbg_ahead_src(const void* p, size_t bytes, int64_t l, int32_t e, int sl) {
    if (!dbg6() || dbg_lvl() < 12 || p == nullptr) return;
    mqh_val((uint64_t) (uintptr_t) p, 15, l, e, sl);
    if (dbg_lvl() >= 15) mqh_val(basalt::core::fnv1a64((const uint8_t*) p, bytes), 16, l, e, sl);
}

// level 14: the main ring's host source, the byte of the page-locked complement (or of a stager buffer, or of a
// peer card) whose bytes stage_one handed the DMA.  15 carries the pointer: a differing value means the walk sent
// a different expert through this slot, which tags 9-13 already say it did not.  16 hashes the bytes at the
// moment of the issue -- seconds of reading inside the copy loop, so it sits a level above the pointer.
void dbg_stage_src(const void* p, size_t bytes, int64_t l, int32_t e, int sl) {
    if (!dbg6() || dbg_lvl() < 14 || p == nullptr) return;
    mqh_val((uint64_t) (uintptr_t) p, 15, l, e, sl);
    if (dbg_lvl() >= 15) mqh_val(basalt::core::fnv1a64((const uint8_t*) p, bytes), 16, l, e, sl);
}

bool Prefill::Run::Chunk::Experts::Group::prepare_products() {
    if (use_mmq || mx8_l) {
        // the layer's activations as q8_1 rows in expert order, straight from `mixed`
        if (mx8_l) {   // the activations as MXFP8, once per token: the gate/up product reads a row's token
            const Mx8Ptrs xp = mx8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T);
            mxfp8::quantize_tokens(m.mixed32(T, m.cs), T, N, N, xp.xa, m.cs);
        } else if (!fp4_l) {
            if (rows_local > 0)
                mmq::quantize(m.mixed32(T, m.cs), m.src_dev, m.Xq, mmq_gt, N, N, rows_local, m.cs);
            if (dbg6() && p0 == 0) {   // the layer's whole activation buffer (tag 6: q = -1)
                mqh_init();
                mqh_hash(m.Xq, mmq::q8_bytes(rows_local, N), 6, l, -1, -1, m.cs);
            }
        }
        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
        // reads the group's own quantized H)
        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
        m.bounds_host[n] = (int32_t) rows_local;
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
        if (grp_mapped) {
            int32_t* bh = m.grp_host + 3 * m.grp_tk;
            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
        } else if (cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: cannot submit expert row bounds";
            return false;
        }
        if (fp4_l) {   // the activations as FP4, once per token: the gate/up product reads a row's token
            const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
            if (m.mixed32_ok) fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
            else fp4::quantize_tokens_f16(m.mixed_h, T, N, N, fp.a4x, fp.gsx, m.cs);
        }
    } else {
        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
    }
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::flush() {
    if (mx8_l) return mx8_flush();
    if (fp4_l) return fp4_flush();
    if (gg.n <= gg.first) return true;
    const auto& f = lay.fmt[(size_t) l];
    // Copies land in order, so the last one covers the group.
    if (gg_nslots > 0 && !experts.chunk.wait_copy(gg_slots[gg_nslots - 1])) return false;
    float* sc = f.tail ? grp_scales(m.grp_d) : nullptr;
    if (!mmq::gather_native_group(gg, f.up_off, mmq_gb, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                  m.grp_d, mmq_db, m.cs, sc ? f.bytes - f.tail : 0, sc, mmq_ub)) {
        for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
            const uint8_t* b = gg.blob[i];
            mmq::gather_native(b, b + f.up_off, mmq_gb, b + f.down_off, mmq_db,
                               m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                               sc ? b + f.bytes - f.tail : nullptr, sc ? sc + 4 * i : nullptr, mmq_ub);
        }
    }
    if (gg_nslots > 0) {
        const int rel = gg_slots[gg_nslots - 1];
        if (!experts.chunk.record_used(rel, m.cs)) return false;
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
    }
    gg_nslots = 0;
    gg.first = gg.n;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    const bool dbg = dbg6() && p0 == 0;
    if (dbg) mqh_init();
    const size_t q = j % MMQ_GROUP;
    const auto& f = lay.fmt[(size_t) l];
    const void** ptrs = (const void**) m.grp_gu;   // in place: the group's matrix pointers, where a gathered group's gate/up sit
    if (in_place) {
        gg.blob[q] = blob_dev;
        if (dbg) dbg_blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        mmq::point_group(gg, f.up_off, f.down_off, ptrs, m.cs, f.tail ? f.bytes - f.tail : 0,
                         f.tail ? grp_scales(m.grp_d) : nullptr);
        gg = mmq::GatherGroup{};
    } else if (group_gather) {   // gather the expert into its group slot (GGUF blocks, unchanged or converted)
        gg.blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        if (!flush()) return false;
        gg = mmq::GatherGroup{};
    } else if (lay.native) {
        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gb, blob_dev + f.down_off,
                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                           f.tail ? blob_dev + f.bytes - f.tail : nullptr,
                           grp_scales(m.grp_d) + 4 * q, mmq_ub);
    } else {
        mmq::gather_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
    }
    if (dbg && !in_place && !group_gather) {   // the gather's input as it stands now (a staged slot may be
        if (dbg_lvl() >= 11 || (slot >= 0 && dbg_lvl() <= 7))   // rewritten right after its release below) and
            mqh_hash(blob_dev, (size_t) lay.blob_bytes(l), 9, l, (int64_t) (j - q), (int64_t) q, m.cs);   // the slot's meta
        const int32_t msm = slot >= 0 || dbg_lvl() < 11 || m.host_res == nullptr
                                ? slot : m.host_res[(size_t) l * m.g->n_expert + order[j]];
        mqh_val(((uint64_t) (uint32_t) order[j] << 32) | (uint32_t) (int32_t) msm, 10, l, (int64_t) (j - q),
                (int64_t) q);   // value: expert id << 32 | the staging slot (arena slot at 11, else -1: resident)
    }
    if (dbg && j == 0) {   // the live mode's bits and the kernel's read-past (tag 11, once a layer)
        const uint64_t rp = (uint64_t) mmq::read_past_bytes(mmq_gt, N) + ((uint64_t) mmq::read_past_bytes(mmq_ut, N) << 18)
                          + ((uint64_t) mmq::read_past_bytes(mmq_dt, FF) << 36);
        mqh_val((uint64_t) lay.native | ((uint64_t) group_gather << 1) | ((uint64_t) in_place << 2)
                    | ((uint64_t) fp4_l << 4) | ((uint64_t) (lay.native && f.tail != 0) << 5)
                    | ((uint64_t) use_mmq << 6) | ((uint64_t) stream_all << 7) | (rp << 16),
                11, l, -1, -1);
    }
    if (slot >= 0 && !group_gather && !in_place) {
        if (!experts.chunk.record_used(slot, m.cs)) return false;
        m.used_of[slot] = slot;
    }
    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
    // the group's products: gate/up, swiglu, the group's H to q8_1, down
    const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
    const int ngx = (int) (q + 1);
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    if (!in_place) {   // the zeroed tail after the group's last expert (see MMQ_TAIL)
        cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
    }
    if (dbg && !in_place) {   // the group's weight bytes exactly as the products read them (tag 7 gate/up,
        const size_t gu_bytes = mmq_ut == mmq_gt ? 2 * mmq_gb : mmq_gb + mmq_ub;   // 8 down), the bounds (12)
        for (int i = 0; i < ngx && (dbg_lvl() <= 8 || dbg_lvl() >= 10); ++i)
            mqh_hash(m.grp_gu + (size_t) i * mmq_gub, gu_bytes, 7, l, (int64_t) j0, i, m.cs);
        for (int i = 0; i < ngx; ++i)
            mqh_hash(m.grp_d + (size_t) i * mmq_db, mmq_db, 8, l, (int64_t) j0, i, m.cs);
        mqh_hash(m.bounds_dev, m.bounds_host.size() * 4, 12, l, (int64_t) j0, 0, m.cs);
    }
    mmq::Product gu;
    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
    gu.total_rows = rows_local; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 2 * FF;
    if (in_place) gu.w_ptrs = ptrs;
    // gate rows and up rows of two types (or, in place, not adjacent in the blob): a product each, into the two halves of GU
    if (mmq_ut != mmq_gt || (in_place && f.up_off != mmq_gb)) {
        gu.w_rows = FF;
        m.mmq_ctx->run(gu, m.cs);
        gu.w = m.grp_gu + mmq_gb; gu.type = mmq_ut; gu.dst = m.GU + FF;
        if (in_place) gu.w_ptrs = ptrs + mmq::kGatherGroupMax;
    }
    m.mmq_ctx->run(gu, m.cs);
    const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
    mmq::swiglu(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, !lay.native, m.cs,
                scaled ? grp_scales(m.grp_d) : nullptr,
                m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx, experts.scale_form());
    mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
    mmq::Product dn;
    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
    dn.ld_dst = N;
    if (in_place) dn.w_ptrs = ptrs + 2 * mmq::kGatherGroupMax;
    m.mmq_ctx->run(dn, m.cs);
    if (dbg) {   // the group's weights and products as of the down product's end (tag: 1 weights, 2 GU, 3 Hq, 4 Dm, 5 tails)
        for (int i = 0; i < ngx; ++i)
            if (in_place) mqh_hash(dbg_blob[i], f.bytes, 1, l, (int64_t) j0, i, m.cs);
        mqh_hash(m.GU + r0 * 2 * FF, (size_t) nr * 2 * FF * 4, 2, l, (int64_t) j0, 0, m.cs);
        mqh_hash(m.Hq, mmq::q8_bytes(nr, FF), 3, l, (int64_t) j0, 0, m.cs);
        mqh_hash(m.Dm + r0 * N, (size_t) nr * N * 4, 4, l, (int64_t) j0, 0, m.cs);
        if (scaled) mqh_hash(grp_scales(m.grp_d), 16 * (size_t) ngx, 5, l, (int64_t) j0, 0, m.cs);
    }
    if (experts.chunk.expert_steps) {
        const float* scale[MMQ_GROUP] = {};
        if (scaled && experts.scale_form().scale_down)
            for (int i = 0; i < ngx; ++i) scale[i] = grp_scales(m.grp_d) + 4 * i + 2;   // s_down, which the SwiGLU folded into H
        experts.chunk.adapt_experts(l, order.data() + j0, ngx, nr, dn.bounds, m.H + r0 * FF, basalt::adapter::Num::F32, 0, m.Dm + r0 * N,
                                    basalt::adapter::Num::F32, scale);
    }
    if (in_place && gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel = gg_slots[gg_nslots - 1];
        if (!experts.chunk.record_used(rel, m.cs)) return false;
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
        gg_nslots = 0;
    }
    if (dbg && l == LE - 1 && j + 1 == order.size()) {   // the chunk's last group: print the table
        mqh_flush(m.cs);
        if (dbg_lvl() >= 10) mqh_flush_sink(mqhc(), m.copy);   // the copy stream's table: its copies are all in
        // Level 14: what the page-locked complement still holds once the run is over.  A DRAM cell that flipped
        // while a DMA read it keeps the flipped value, so a slot whose device hash differs while this re-read
        // matches the load's tag 20 was copied wrong, not stored wrong.
        if (dbg_lvl() >= 14) m.src->debug_hash_arena(22);
    }
    return true;

}

}  // namespace basalt::prefill
