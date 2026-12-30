#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(__AVX2__))
#include <immintrin.h>
#endif

namespace basalt::prefill {
using namespace detail;

namespace {

double query_sm_hz(int dev) {
    int sms = 0, khz = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || sms <= 0 || khz <= 0) {
        (void) cudaGetLastError();
        return 0.0;
    }
    return (double) sms * (double) khz * 1000.0;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(__AVX2__))
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void add_range_bf16_avx2(uint16_t* dst, const uint16_t* const* srcs, int n_src, size_t i0, size_t i1) {
    size_t i = i0;
    const __m256i round_bias = _mm256_set1_epi32(0x7FFF);
    const __m256i one = _mm256_set1_epi32(1);
    for (; i + 8 <= i1; i += 8) {
        const __m128i d16 = _mm_loadu_si128((const __m128i*) (dst + i));
        __m256 acc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(d16), 16));
        for (int s = 0; s < n_src; ++s) {
            const __m128i s16 = _mm_loadu_si128((const __m128i*) (srcs[s] + i));
            const __m256 sv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(s16), 16));
            acc = _mm256_add_ps(acc, sv);
        }
        const __m256i u = _mm256_castps_si256(acc);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, round_bias), lsb), 16);
        const __m128i lo = _mm256_castsi256_si128(rounded);
        const __m128i hi = _mm256_extracti128_si256(rounded, 1);
        _mm_storeu_si128((__m128i*) (dst + i), _mm_packus_epi32(lo, hi));
    }
    for (; i < i1; ++i) {
        float acc = basalt::kernels::f32_from_bf16(dst[i]);
        for (int s = 0; s < n_src; ++s) acc += basalt::kernels::f32_from_bf16(srcs[s][i]);
        dst[i] = basalt::kernels::bf16_from_f32(acc);
    }
}
#endif

void add_range_bf16(uint16_t* dst, const uint16_t* const* srcs, int n_src, size_t i0, size_t i1) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        add_range_bf16_avx2(dst, srcs, n_src, i0, i1);
        return;
    }
#elif defined(__AVX2__)
    add_range_bf16_avx2(dst, srcs, n_src, i0, i1);
    return;
#endif
    for (size_t i = i0; i < i1; ++i) {
        float acc = basalt::kernels::f32_from_bf16(dst[i]);
        for (int s = 0; s < n_src; ++s) acc += basalt::kernels::f32_from_bf16(srcs[s][i]);
        dst[i] = basalt::kernels::bf16_from_f32(acc);
    }
}

// The peer card's prompt buffers for chunks of up to `Tp` tokens: safe to call before sync_dims(g) because
// Prefill::peer_memory runs during cache sizing.
PeerShare::Dims share_dims(const core::ModelGeometry& g, int64_t Tp, const MmqPlan& mp) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const int64_t plan_n = g.n_embd;
    const int64_t plan_ff = lay.native && !lay.fmt.empty() ? lay.fmt[0].n_ff : g.n_ff;
    const int64_t k_used = g.n_expert_used > 0 ? g.n_expert_used : 10;
    const int64_t n_exp = g.n_expert > 0 ? g.n_expert : 512;
    PeerShare::Dims d;
    d.n_embd = plan_n;
    d.n_ff = plan_ff;
    d.group_bytes = peer_down_at(mp) + (size_t) kPeerLaunchExperts * mp.d_max + MMQ_TAIL +
                    (size_t) kPeerLaunchExperts * 16;
    d.act_bytes = mmq::q8_bytes(Tp, plan_n);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * k_used;
    d.n_expert = (int) n_exp;
    d.launch_experts = kPeerLaunchExperts;
    d.launch_rows = std::min<int64_t>(Tp, kPeerLaunchRows);
    d.stage_bufs = kPeerStageBufs;
    d.bufs = 2;
    d.shared_input = true;
    return d;
}

// The longest chunk peer card `dev` takes for chunks of up to `chunk` tokens: an NVFP4 pack's share on a card without
// FP4 tensor cores stops at kPeerNoFp4Rows, the main card's FP4 path being the faster past it.
int64_t peer_tokens(int64_t chunk, int dev) {
    int major = 0;
    const bool no_fp4 = fp4_pack() && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major < 10;
    return std::min<int64_t>(chunk, no_fp4 ? kPeerNoFp4Rows : kPeerMaxTokens);
}

}  // namespace

HostReducer::HostReducer(int n_threads) {
    const int nt = std::max(1, n_threads);
    workers.reserve((size_t) nt);
    for (int tid = 0; tid < nt; ++tid) {
        workers.emplace_back([this, tid, nt] {
            uint64_t seen = 0;
            for (;;) {
                uint16_t* d_p = nullptr;
                const uint16_t* const* s_p = nullptr;
                int ns = 0;
                size_t nf = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&] { return quit || gen != seen; });
                    if (quit) return;
                    seen = gen;
                    d_p = dst;
                    s_p = srcs;
                    ns = n_src;
                    nf = n_elems;
                }
                const size_t per = (nf + (size_t) nt - 1) / (size_t) nt;
                const size_t i0 = std::min(nf, (size_t) tid * per);
                const size_t i1 = std::min(nf, i0 + per);
                if (i0 < i1) add_range_bf16(d_p, s_p, ns, i0, i1);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (--pending == 0) cv_done.notify_one();
                }
            }
        });
    }
}

HostReducer::~HostReducer() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv_work.notify_all();
    for (std::thread& t : workers)
        if (t.joinable()) t.join();
}

void HostReducer::reduce_slice_bf16(uint16_t* dst_p, const uint16_t* const* srcs_p, int n_src_p, size_t n_elems_p) {
    if (n_src_p <= 0 || n_elems_p == 0) return;
    if (workers.empty()) {
        add_range_bf16(dst_p, srcs_p, n_src_p, 0, n_elems_p);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        dst = dst_p;
        srcs = srcs_p;
        n_src = n_src_p;
        n_elems = n_elems_p;
        pending = (int) workers.size();
        ++gen;
    }
    cv_work.notify_all();
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return pending == 0; });
}

MultiPeerPrefill::~MultiPeerPrefill() {
    reducer.reset();
    // Destroy shares before freeing caller-owned host_acc/hxq/hw buffers that worker threads may still touch.
    for (PeerCard& c : cards) c.share.reset();
    for (PeerCard& c : cards) {
        if (c.dev >= 0) {
            const core::OnDevice od(c.dev);
            for (cudaEvent_t ev : c.slice_ev)
                if (ev) cudaEventDestroy(ev);
        }
        c.slice_ev.clear();
        c.slice_ev_ptrs.clear();
        if (c.host_acc_bf16) {
            cudaFreeHost(c.host_acc_bf16);
            c.host_acc_bf16 = nullptr;
        }
    }
    {
        const core::OnDevice om(main_dev);
        for (cudaStream_t s : {s_bcast, s_upload})
            if (s) cudaStreamSynchronize(s);
        for (cudaStream_t s : {s_bcast, s_upload})
            if (s) cudaStreamDestroy(s);
        for (cudaEvent_t ev : {ev_x, ev_xq, ev_upload_done})
            if (ev) cudaEventDestroy(ev);
        if (dxq) cudaFree(dxq);
    }
    if (hxq) cudaFreeHost(hxq);
    if (hw) cudaFreeHost(hw);
}

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_routed_rows_max() const { return impl_->mp ? impl_->mp->routed_T_max : 0; }
int64_t Prefill::peer_split_defer_max() const {
    return impl_->mp ? std::min<int64_t>(impl_->mp->routed_T_max, kPeerSplitDeferMax) : 0;
}

void Prefill::release_peer_reduce() {
    if (!impl_->mp) return;
    for (MultiPeerPrefill::PeerCard& c : impl_->mp->cards)
        if (c.share) c.share->release_reduce();
}

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

Prefill::PeerMemory Prefill::peer_memory(const core::ModelGeometry& g, int64_t chunk, int peer_dev) {
    if (!mmq_plan().any || chunk <= 0) return {};
    const int64_t Tp = peer_tokens(chunk, peer_dev);
    if (Tp <= 0) return {};
    const auto dims = share_dims(g, Tp, mmq_plan());
    const uint64_t host = PeerShare::host_bytes(dims) + (uint64_t) Tp * (uint64_t) g.n_embd * 2ull;
    const uint64_t mappings = core::pin_mapping_bytes(host);
    const uint64_t reduce_bytes = (uint64_t) Tp * (uint64_t) g.n_embd * 4ull + (32ull << 20);
    return {PeerShare::main_bytes(dims) + mappings,
            PeerShare::peer_bytes(dims) + reduce_bytes + mappings,
            host};
}

void Prefill::prepare_peer_mmq(int peer_dev) {
    const MmqPlan& mp = mmq_plan();
    if (!mp.any || peer_dev < 0) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const auto& sh = basalt::models::qwen4exp::active_shape();
    const int64_t plan_n = sh.embd;
    const int64_t plan_ff = lay.native && !lay.fmt.empty() ? lay.fmt[0].n_ff : sh.ff;
    std::vector<std::pair<int, int64_t>> tiles;
    auto add = [&](int t, int64_t rows) {
        if (std::find(tiles.begin(), tiles.end(), std::make_pair(t, rows)) == tiles.end()) tiles.emplace_back(t, rows);
    };
    for (size_t l = 0; l < mp.layer.size(); ++l) {
        if (!mp.layer[l]) continue;
        const int gt = lay.native ? lay.fmt[l].gu_type : 42;
        const int ut = lay.native ? lay.fmt[l].up_type : 42;
        const int dt = lay.native ? lay.fmt[l].d_type : 42;
        if (ut >= 0 && ut != gt) {
            add(gt, plan_ff);
            add(ut, plan_ff);
        } else {
            add(gt, 2 * plan_ff);
        }
        add(dt, plan_n);
    }
    const core::OnDevice od(peer_dev);
    for (const auto& [t, rows] : tiles) mmq::load(t, rows);
}

bool Prefill::set_peers(const std::vector<PeerSpec>& peers, double main_link_gbps, std::string& err) {
    Impl& m = *impl_;
    std::vector<PeerSpec> valid;
    for (const PeerSpec& ps : peers)
        if (ps.peer != nullptr && ps.peer->valid()) valid.push_back(ps);
    if (valid.empty()) {
        m.mp.reset();
        return true;
    }
    if (!mmq_plan().any) {
        m.mp.reset();
        if (mmq_plan().mx8_any) return true;   // MXFP8 runs on CUDA0, reading peer/RAM blobs via staging
        err = "prefill peer: needs the MMQ prompt path";
        return false;
    }

    auto mp = std::make_unique<MultiPeerPrefill>();
    cudaGetDevice(&mp->main_dev);
    mp->n_embd = N;
    mp->n_ff = FF;
    mp->k_used = K;
    mp->main_link_gbps = main_link_gbps > 0.0 ? main_link_gbps : 25.0;
    mp->main_sm_hz = query_sm_hz(mp->main_dev);
    int64_t tmax = m.T_max;
    for (const PeerSpec& ps : valid) tmax = std::min(tmax, peer_tokens(m.T_max, ps.peer->device()));
    if (tmax <= 0) {
        err = "prefill peer: empty prompt chunk size";
        return false;
    }
    mp->T_max = tmax;
    mp->routed_T_max = std::min<int64_t>(tmax, stream_all_min() - 1);
    mp->cap_rows = tmax * K;

    const PeerShare::Dims dims = share_dims(*m.g, tmax, mmq_plan());
    for (const PeerSpec& ps : valid) {
        MultiPeerPrefill::PeerCard card;
        card.peer = ps.peer;
        card.dev = ps.peer->device();
        card.link_gbps = ps.link_gbps > 0.0 ? ps.link_gbps : 14.0;
        card.sm_hz = query_sm_hz(card.dev);
        card.share = std::make_unique<PeerShare>();
        std::string e2;
        if (!card.share->open(mp->main_dev, card.dev, dims, e2)) {
            cudaGetLastError();
            basalt::log::warn("basalt prefill", "peer GPU %d skipped for prompt prefill: %s (raise --peer-reserve-mib)",
                              card.dev, e2.empty() ? "buffers do not fit" : e2.c_str());
            continue;
        }
        mp->cards.push_back(std::move(card));
    }
    if (mp->cards.empty()) {
        m.mp.reset();
        err = "prefill peer: the peers' buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }

    bool ok = true;
    {
        const core::OnDevice om(mp->main_dev);
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        ok = cudaStreamCreateWithPriority(&mp->s_bcast, cudaStreamNonBlocking, hi) == cudaSuccess &&
             cudaStreamCreateWithPriority(&mp->s_upload, cudaStreamNonBlocking, hi) == cudaSuccess &&
             cudaEventCreateWithFlags(&mp->ev_x, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&mp->ev_xq, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&mp->ev_upload_done, cudaEventDisableTiming) == cudaSuccess &&
             cudaMalloc(&mp->dxq, mmq::q8_bytes(std::min<int64_t>(tmax, 2048), N)) == cudaSuccess;
    }
    ok = ok &&
         cudaHostAlloc(&mp->hxq, mmq::q8_bytes(tmax, N), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
         cudaHostAlloc((void**) &mp->hw, (size_t) (tmax * K) * sizeof(float),
                       cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess;
    if (ok) {
        const int n_slices = (int) ((tmax + kPeerReduceSlice - 1) / kPeerReduceSlice);
        const size_t acc_bytes = (size_t) tmax * (size_t) N * sizeof(uint16_t);
        for (MultiPeerPrefill::PeerCard& c : mp->cards) {
            if (!ok) break;
            ok = cudaHostAlloc((void**) &c.host_acc_bf16, acc_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess;
            if (!ok) break;
            const core::OnDevice od(c.dev);
            c.slice_ev.assign((size_t) n_slices, nullptr);
            c.slice_ev_ptrs.assign((size_t) n_slices, nullptr);
            for (int s = 0; ok && s < n_slices; ++s) {
                ok = cudaEventCreateWithFlags(&c.slice_ev[(size_t) s], cudaEventDisableTiming) == cudaSuccess;
                c.slice_ev_ptrs[(size_t) s] = c.slice_ev[(size_t) s];
            }
        }
        if (ok && mp->cards.size() >= 2) {
            const int hw = (int) std::thread::hardware_concurrency();
            const int nt = std::min(16, std::max(4, hw / 2));
            mp->reducer = std::make_unique<HostReducer>(nt);
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "prefill peer: failed to allocate shared broadcast/reduction buffers";
        return false;
    }

    for (const MultiPeerPrefill::PeerCard& c : mp->cards) {
        size_t fb = 0, tb = 0;
        const core::OnDevice od(c.dev);
        basalt::core::gpu_mem_info(&fb, &tb);
        basalt::log::info("basalt prefill",
                          "peer GPU %d computes its experts' rows (and RAM share) of each prompt chunk up to %lld tokens, "
                          "link %.1f GB/s; %zu MiB left free on it",
                          c.dev, (long long) mp->T_max, c.link_gbps, fb >> 20);
    }
    m.mp = std::move(mp);
    return true;
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err) {
    if (peer == nullptr || !peer->valid()) {
        impl_->mp.reset();
        return true;
    }
    return set_peers({{peer, 0.0}}, 0.0, err);
}

void PeerStage::must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill peer stage: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool PeerStage::setup(int peer_dev, size_t blob_bytes) {
    if (ok && dev == peer_dev && bytes >= blob_bytes) return true;
    release();
    dev = peer_dev;
    if (cudaGetDevice(&primary_dev) != cudaSuccess) { cudaGetLastError(); release(); return false; }
    bytes = blob_bytes;
    for (int i = 0; i < kBufs; ++i)
        if (cudaHostAlloc((void**) &buf[i], bytes, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); release(); return false; }
    // h2d is recorded on the primary's copy stream, so it belongs to the current (primary) device; the rest to the peer
    for (int i = 0; i < kBufs; ++i)
        if (cudaEventCreateWithFlags(&h2d[i], cudaEventDisableTiming) != cudaSuccess) { release(); return false; }
    const core::OnDevice od(dev);
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { release(); return false; }
    for (int i = 0; i < kBufs; ++i)
        if (cudaEventCreateWithFlags(&d2h[i], cudaEventDisableTiming) != cudaSuccess) { release(); return false; }
    ok = true;
    return true;
}

void PeerStage::copy(void* dst, const void* src, size_t nbytes, cudaStream_t copy_stream) {
    const int b = n++ % kBufs;
    {
        const core::OnDevice od(dev);
        must(cudaStreamWaitEvent(stream, h2d[b], 0), "wait for the buffer's previous host-to-device copy");
        must(cudaMemcpyAsync(buf[b], src, nbytes, cudaMemcpyDeviceToHost, stream), "device-to-host copy");
        must(cudaEventRecord(d2h[b], stream), "record the device-to-host copy");
    }
    must(cudaStreamWaitEvent(copy_stream, d2h[b], 0), "wait for the device-to-host copy");
    must(cudaMemcpyAsync(dst, buf[b], nbytes, cudaMemcpyHostToDevice, copy_stream), "host-to-device copy");
    must(cudaEventRecord(h2d[b], copy_stream), "record the host-to-device copy");
}

void PeerStage::release() {
    ok = false;
    if (dev >= 0) {
        const core::OnDevice od(dev);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < kBufs; ++i)
            if (d2h[i]) { cudaEventDestroy(d2h[i]); d2h[i] = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
    if (primary_dev >= 0) {
        const core::OnDevice op(primary_dev);
        for (int i = 0; i < kBufs; ++i)
            if (h2d[i]) {
                cudaEventSynchronize(h2d[i]);
                cudaEventDestroy(h2d[i]);
                h2d[i] = nullptr;
            }
    }
    for (int i = 0; i < kBufs; ++i) {
        if (buf[i]) { cudaFreeHost(buf[i]); buf[i] = nullptr; }
        d2h[i] = h2d[i] = nullptr;
    }
    stream = nullptr;
    n = 0;
    dev = -1;
    primary_dev = -1;
}

}  // namespace basalt::prefill
