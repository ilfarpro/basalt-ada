// tests/kernels/cpu/pool_native_test.cpp - the pool's multi-token native path against a serial reference.
//
//     build/pool_native_test [--bench]
//
// `run_split_multi_native` cuts a layer's experts into row ranges and hands them to the workers; whatever the
// cut, every output row must be bitwise what one thread computes alone (the gate/up rows, the intermediate's
// quantization, the down rows).  The check runs the formats of the i-quant and NVFP4 packs on random blobs, 1 to 130
// experts (more than the pool's buffers too), 1 to 8 tokens per expert, at several active worker counts, with a
// pause longer than the workers' spin in the middle, and fails on the first differing word or untouched output.
// The trellis packs (EXL3, STQ PAIR1, and layers that mix them) have a check of their own in pool_native_trellis.inc.
// `--bench` prints the time and rate of one layer of 15 experts, and of PAIR1 layers of 1 to 6 experts.
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/clock.hpp"
#include "../../platform/guard_pages.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;
constexpr int kBlobs = 48;   // distinct blobs per format; experts index into them

// NVFP4: rows quantized from random values with a spread of block scales, and the blob's FP32 scale tail.
void fill_nvfp4_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ex(-6.f, 2.f), ts(0.004f, 0.03f);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> row((size_t) std::max(f.n_embd, f.n_ff));
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(p, 2 * FF, (int) f.n_embd, f.gu_row);
    fill(p + f.down_off, H, (int) f.n_ff, f.d_row);
    const float tail[4] = {ts(rng), ts(rng), ts(rng), 0.f};
    std::memcpy(p + f.bytes - cpu::kNvfp4Tail, tail, sizeof tail);
}

// Random bytes with a valid small fp16 scale in each block of the gate/up and down parts.
void fill_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    if (f.gu_type == GGML_TYPE_NVFP4) { fill_nvfp4_blob(p, f, seed); return; }
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto scales = [&](size_t off, size_t len, int type) {
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t d = (uint16_t) (0x2800 + (p[off + b] & 0xff));
            if (type == GGML_TYPE_IQ1_M) {
                uint16_t sc[4];
                std::memcpy(sc, p + off + b + bs - 8, 8);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fffu) | (((d >> (4 * k)) & 0xfu) << 12));
                std::memcpy(p + off + b + bs - 8, sc, 8);
            } else if (type == GGML_TYPE_Q6_K) {
                std::memcpy(p + off + b + bs - sizeof(d), &d, sizeof(d));
            } else if (type == GGML_TYPE_Q5_K) {   // the block starts with d and dmin
                const uint16_t sc[2] = {d, (uint16_t) (0x2800 + (p[off + b + 2] & 0xff))};
                std::memcpy(p + off + b, sc, sizeof(sc));
            } else {
                std::memcpy(p + off + b, &d, 2);
                if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q5_1) {
                    const uint16_t dm = (uint16_t) (0x2800 + (p[off + b + 2] & 0xff));
                    std::memcpy(p + off + b + 2, &dm, 2);
                }
            }
        }
    };
    scales(0, 2 * f.up_off, f.gu_type);
    scales(f.down_off, f.bytes - f.down_off, f.d_type);
}

struct Format {
    int gu, d;
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<uint8_t>> nact;   // one gate/up activation per token slot
    std::vector<cpu::ActQ> actq;              // the same inputs for a Q2_0 gate/up
};

// One expert for `nt` tokens on a single thread: the definition of the right answer.
void serial_expert(const Format& fm, const uint8_t* blob, int nt, float* const* out) {
    const cpu::NativeFmt& f = fm.f;
    alignas(64) float ff[MAXT][FF];
    float* ffp[MAXT];
    const void* act[MAXT];
    for (int t = 0; t < nt; ++t) { ffp[t] = ff[t]; act[t] = fm.nact[(size_t) t].data(); }
    if (cpu::q2_native_kernels(f.gu_type)) {
        alignas(64) float gate[MAXT][FF], up[MAXT][FF];
        float *gp[MAXT], *upp[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { gp[t] = gate[t]; upp[t] = up[t]; ap[t] = &fm.actq[(size_t) t]; }
        const int nbk = (int) (f.n_embd / 64);
        cpu::q2_rows_any(blob, f.gu_row, nbk, ap, nt, gp, 0, FF);
        cpu::q2_rows_any(blob + f.up_off, f.gu_row, nbk, ap, nt, upp, 0, FF);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < FF; ++r) ff[t][r] = (gate[t][r] / (1.f + std::exp(-gate[t][r]))) * up[t][r];
    } else {
        cpu::native_gu_rows(f, blob, act, nt, ffp, 0, (int) f.n_ff);
    }
    if (cpu::q2_native_kernels(f.d_type)) {
        cpu::ActQ a2[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::act_quant_any(ff[t], FF, a2[t]); ap[t] = &a2[t]; }
        cpu::q2_rows_any(blob + f.down_off, f.d_row, (int) (f.n_ff / 64), ap, nt, out, 0, H);
    } else {
        alignas(64) uint8_t hq[MAXT][cpu::kNativeHBytes];
        const void* hp[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::native_quant_h(f, ff[t], hq[t]); hp[t] = hq[t]; }
        cpu::native_down_rows(f, blob, hp, nt, out, 0, H);
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#include "pool_native_trellis.inc"

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!cpu::cpu_kernels_ok()) {
        std::printf("pool_native_test SKIPPED: neither AVX2 nor NEON is available\n");
        return 77;
    }
    std::vector<Format> formats;
    for (auto g : {std::pair<int, int>{22, 20}, {18, 20}, {21, 20}, {23, 20}, {22, 42}, {21, 42}, {42, 20}, {42, 42}, {40, 40},
                   {GGML_TYPE_Q5_K, GGML_TYPE_Q5_K}, {GGML_TYPE_Q6_K, GGML_TYPE_Q6_K}}) {
        Format fm;
        fm.gu = g.first;
        fm.d = g.second;
        std::string err;
        // Q5_K and Q6_K need a multiple of 256 for the down projection's input width.
        const int width = fm.d == GGML_TYPE_Q5_K || fm.d == GGML_TYPE_Q6_K ? 512 : FF;
        if (!cpu::native_fmt(fm.gu, fm.d, H, width, fm.f, err)) {
            std::printf("native_fmt(%d, %d): %s\n", fm.gu, fm.d, err.c_str());
            return 1;
        }
        fm.blobs.resize(kBlobs);
        for (int b = 0; b < kBlobs; ++b) {
            fm.blobs[(size_t) b].resize(fm.f.bytes);
            fill_blob(fm.blobs[(size_t) b].data(), fm.f, (uint64_t) fm.gu * 1000 + (uint64_t) fm.d * 100 + (uint64_t) b);
        }
        std::mt19937 rng((uint32_t) (fm.gu * 31 + fm.d));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(H);
        fm.nact.assign(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
        fm.actq.resize(MAXT);
        for (int t = 0; t < MAXT; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(fm.f, x.data(), fm.nact[(size_t) t].data());
            cpu::act_quant_any(x.data(), H, fm.actq[(size_t) t]);
        }
        formats.push_back(std::move(fm));
    }

    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(3, std::min(15, hw - 1));
    cpu::ExpertPool pool(W);
    const float kSentinel = -1.2345e30f;
    const int ns[] = {1, 2, 3, 7, 15, 16, 33, 64, 96, 97, 130};
    int checked = 0, bad = 0;
    std::mt19937 rng(5);
    for (const Format& fm : formats) {
        for (int n : ns) {
            std::vector<int> nts((size_t) n), idx((size_t) n);
            for (int e = 0; e < n; ++e) { nts[(size_t) e] = 1 + (int) (rng() % MAXT); idx[(size_t) e] = (int) (rng() % kBlobs); }
            std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
            for (int e = 0; e < n; ++e) {
                float* o[MAXT];
                for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                serial_expert(fm, fm.blobs[(size_t) idx[(size_t) e]].data(), nts[(size_t) e], o);
            }
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            for (int e = 0; e < n; ++e) {
                cpu::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = fm.blobs[(size_t) idx[(size_t) e]].data();
                j.nt = nts[(size_t) e];
                for (int t = 0; t < j.nt; ++t) {
                    j.nact[t] = fm.nact[(size_t) t].data();
                    j.act[t] = &fm.actq[(size_t) t];
                    j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                }
            }
            for (int k : {W, 1, 2, std::max(1, W / 2), W, W}) {
                pool.set_active_workers(k);
                for (auto& v : got) std::fill(v.begin(), v.end(), kSentinel);
                pool.run_split_multi_native(fm.f, jobs.data(), n);
                ++checked;
                bool ok = true;
                for (int e = 0; e < n && ok; ++e)
                    for (int t = 0; t < nts[(size_t) e]; ++t)
                        if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                            std::printf("MISMATCH gu %d down %d: %d experts, active workers %d, expert %d token %d\n", fm.gu, fm.d, n, k, e, t);
                            ok = false;
                            break;
                        }
                if (!ok) ++bad;
            }
            pool.set_active_workers(W);
        }
        // workers that went to sleep between batches wake into the next one
        {
            std::this_thread::sleep_for(cpu::ExpertPool::kSpinBeforeSleep + std::chrono::milliseconds(15));
            const int n = 3;
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
            for (int e = 0; e < n; ++e) {
                cpu::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = fm.blobs[(size_t) e].data();
                j.nt = 2;
                float* o[MAXT];
                for (int t = 0; t < 2; ++t) {
                    j.nact[t] = fm.nact[(size_t) t].data();
                    j.act[t] = &fm.actq[(size_t) t];
                    j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                    o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                }
                serial_expert(fm, j.blob, 2, o);
            }
            // and `after` sees each job's rows once, with the input its down product read
            int seen = 0, same = 0;
            const bool keeps = !cpu::exl3_supported(fm.f.gu_type) && !cpu::stq_pair_supported(fm.f.gu_type);
            const cpu::ExpertPool::AfterDown after = [&](const cpu::ExpertJobMulti& j, int t, const float* h) {
                ++seen;
                if (!keeps || fm.f.sparse_down || cpu::q2_native_kernels(fm.f.d_type)) { ++same; return; }
                std::vector<uint8_t> hq((size_t) cpu::kNativeActBytes);
                std::vector<float> y(H);
                cpu::native_quant_h(fm.f, h, hq.data());
                const void* hp = hq.data();
                float* yp = y.data();
                cpu::native_down_rows(fm.f, j.blob, &hp, 1, &yp, 0, (int) H);
                same += std::memcmp(y.data(), j.out[t], H * sizeof(float)) == 0;
            };
            pool.run_split_multi_native(fm.f, jobs.data(), n, false, &after);
            ++checked;
            if (seen != 2 * n || same != seen) {
                std::printf("MISMATCH gu %d down %d: `after` saw %d rows, %d with their input\n", fm.gu, fm.d, seen, same);
                ++bad;
            }
            for (int e = 0; e < n; ++e)
                for (int t = 0; t < 2; ++t)
                    if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                        std::printf("MISMATCH after sleep, gu %d down %d expert %d token %d\n", fm.gu, fm.d, e, t);
                        ++bad;
                        e = n;
                        break;
                    }
        }
    }
    std::printf("pool_native_test: %d runs over %zu formats, %d mismatches\n", checked, formats.size(), bad);
    bad += trellis_pool_check(W);

    // Bounds checks in native_fmt and expert_layout_load_text, Q2_0 null-act fallback, and Q2_0 swiglu_limit parity.
    {
        cpu::NativeFmt bad_f;
        std::string ferr;
        if (cpu::native_fmt(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, H, cpu::kNativeMaxFF + 256, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted n_ff > kNativeMaxFF\n");
            ++bad;
        }
        if (cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, cpu::kActMaxWidth + 256, FF, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted Q2_0 n_embd > kActMaxWidth\n");
            ++bad;
        }
        if (cpu::native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 0, FF, bad_f, ferr) ||
            cpu::native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, H, 0, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted zero geometry\n");
            ++bad;
        }
        if (cpu::expert_layout_load_text("# experts v6 (n_expert 0)\n0 20 20 0 100\n", 1, 4, ferr, H, FF) ||
            cpu::expert_layout_load_text("# experts v6\n0 20 20 0 100\n0 20 20 0 100\n", 1, 4, ferr, H, FF) ||
            cpu::expert_layout_load_text("# experts v6\n", 0, 4, ferr, H, FF)) {
            std::printf("FAIL: expert_layout_load_text accepted invalid layout\n");
            ++bad;
        }

        // Q2_0 job with j.act == nullptr must fall back to j.nact cleanly without dereferencing null.
        for (const Format& fm : formats) {
            if (fm.gu != GGML_TYPE_Q2_0 || fm.d != GGML_TYPE_Q2_0) continue;
            cpu::ExpertJobMulti j;
            j.blob = fm.blobs[0].data();
            j.nt = 2;
            std::vector<float> got0(H, kSentinel), got1(H, kSentinel);
            j.nact[0] = fm.nact[0].data();
            j.nact[1] = fm.nact[1].data();
            j.out[0] = got0.data();
            j.out[1] = got1.data();
            pool.run_split_multi_native(fm.f, &j, 1);
            if (got0[0] == kSentinel || got1[0] == kSentinel || !std::isfinite(got0[0]) || !std::isfinite(got1[0])) {
                std::printf("FAIL: Q2_0 null-act fallback produced invalid output\n");
                ++bad;
            }
            // Q2_0 with swiglu_limit > 0 must clamp gate/up via SwiGlu, matching the scalar swiglu() reference.
            cpu::NativeFmt lim_f = fm.f;
            lim_f.swiglu_limit = 0.05f;
            cpu::ExpertJobMulti lj;
            lj.blob = fm.blobs[0].data();
            lj.nt = 2;
            std::vector<float> lout0(H), lout1(H), ref0(H), ref1(H);
            lj.act[0] = &fm.actq[0];
            lj.act[1] = &fm.actq[1];
            lj.nact[0] = fm.nact[0].data();
            lj.nact[1] = fm.nact[1].data();
            lj.out[0] = lout0.data();
            lj.out[1] = lout1.data();
            pool.run_split_multi_native(lim_f, &lj, 1);
            // Serial reference with swiglu_limit
            alignas(64) float g[MAXT][FF], u[MAXT][FF], ff[MAXT][FF];
            float *gp[2] = {g[0], g[1]}, *up[2] = {u[0], u[1]};
            const cpu::ActQ* ap[2] = {&fm.actq[0], &fm.actq[1]};
            cpu::q2_rows_any(lj.blob, lim_f.gu_row, (int) (lim_f.n_embd / 64), ap, 2, gp, 0, FF);
            cpu::q2_rows_any(lj.blob + lim_f.up_off, lim_f.gu_row, (int) (lim_f.n_embd / 64), ap, 2, up, 0, FF);
            const cpu::SwiGlu glu{lim_f.swiglu_limit, 0.f, 0.f};
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < FF; ++r) ff[t][r] = cpu::swiglu(glu, g[t][r], u[t][r]);
            cpu::ActQ a2[2];
            const cpu::ActQ* a2p[2] = {&a2[0], &a2[1]};
            for (int t = 0; t < 2; ++t) cpu::act_quant_any(ff[t], FF, a2[t]);
            float* rp[2] = {ref0.data(), ref1.data()};
            cpu::q2_rows_any(lj.blob + lim_f.down_off, lim_f.d_row, (int) (lim_f.n_ff / 64), a2p, 2, rp, 0, H);
            if (std::memcmp(lout0.data(), ref0.data(), H * sizeof(float)) != 0 ||
                std::memcmp(lout1.data(), ref1.data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: Q2_0 pool did not apply swiglu_limit\n");
                ++bad;
            }
            // Q2_0 with gelu = true must apply the GELU gate via SwiGlu, matching the scalar swiglu() reference.
            cpu::NativeFmt gelu_f = fm.f;
            gelu_f.gelu = true;
            cpu::ExpertJobMulti gj;
            gj.blob = fm.blobs[0].data();
            gj.nt = 2;
            std::vector<float> gout0(H), gout1(H), gref0(H), gref1(H), sref0(H), sref1(H);
            gj.act[0] = &fm.actq[0];
            gj.act[1] = &fm.actq[1];
            gj.nact[0] = fm.nact[0].data();
            gj.nact[1] = fm.nact[1].data();
            gj.out[0] = gout0.data();
            gj.out[1] = gout1.data();
            pool.run_split_multi_native(gelu_f, &gj, 1);
            const cpu::SwiGlu gglu{0.f, 0.f, 0.f, true};
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < FF; ++r) ff[t][r] = cpu::swiglu(gglu, g[t][r], u[t][r]);
            for (int t = 0; t < 2; ++t) cpu::act_quant_any(ff[t], FF, a2[t]);
            float* grp[2] = {gref0.data(), gref1.data()};
            cpu::q2_rows_any(gj.blob + gelu_f.down_off, gelu_f.d_row, (int) (gelu_f.n_ff / 64), a2p, 2, grp, 0, H);
            float* srp[2] = {sref0.data(), sref1.data()};
            serial_expert(fm, gj.blob, 2, srp);
            if (std::memcmp(gref0.data(), sref0.data(), H * sizeof(float)) == 0) {
                std::printf("FAIL: Q2_0 GELU reference did not differ from SiLU\n");
                ++bad;
            }
            if (std::memcmp(gout0.data(), gref0.data(), H * sizeof(float)) != 0 ||
                std::memcmp(gout1.data(), gref1.data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: Q2_0 pool did not apply GELU gate\n");
                ++bad;
            }
            break;
        }
        // EXL3 and STQ_PAIR1 through native_gu_rows and ExpertPool with swiglu_limit, softcap, and gelu.
        {
            constexpr int kExH = 256, kExFF = 256;
            std::mt19937 exrng(0x51a7u);
            std::normal_distribution<float> exnd(0.f, 1.f);
            std::uniform_real_distribution<float> vecd(0.5f, 1.5f);
            std::vector<float> ex0(kExH), ex1(kExH);
            for (int i = 0; i < kExH; ++i) { ex0[(size_t) i] = exnd(exrng); ex1[(size_t) i] = exnd(exrng); }
            for (int etype : {cpu::kExl3TypeBase + 6, cpu::kStqPairTypeBase + 4}) {
                const bool is_stq = cpu::stq_pair_supported(etype);
                cpu::NativeFmt base_f;
                if (!cpu::native_fmt(etype, etype, kExH, kExFF, base_f, ferr)) {
                    std::printf("FAIL: native_fmt(%d, %d): %s\n", etype, etype, ferr.c_str());
                    ++bad;
                    continue;
                }
                std::vector<uint8_t> eblob(base_f.bytes);
                for (size_t i = 0; i < base_f.bytes - base_f.tail; ++i) eblob[i] = (uint8_t) (exrng() & 0xffu);
                const size_t n_vec = base_f.tail / 2;
                uint8_t* tail = eblob.data() + base_f.bytes - base_f.tail;
                for (size_t i = 0; i < n_vec; ++i) {
                    const uint16_t h16 = basalt::kernels::f16_from_f32(vecd(exrng));
                    std::memcpy(tail + 2 * i, &h16, 2);
                }
                std::vector<uint8_t> aq0(base_f.act_bytes), aq1(base_f.act_bytes);
                cpu::native_quant_act(base_f, ex0.data(), aq0.data());
                cpu::native_quant_act(base_f, ex1.data(), aq1.data());
                const void* actp[2] = {aq0.data(), aq1.data()};
                const float* xp[2] = {ex0.data(), ex1.data()};
                std::vector<float> plain0(kExFF), plain1(kExFF);
                float* plainp[2] = {plain0.data(), plain1.data()};
                cpu::native_gu_rows(base_f, eblob.data(), actp, 2, plainp, 0, kExFF);

                struct Mode { float limit; float gcap; float ucap; bool gelu; const char* name; };
                const Mode modes[] = {
                    {0.25f, 0.f, 0.f, false, "swiglu_limit"},
                    {0.f, 1.5f, 2.0f, false, "softcap"},
                    {0.f, 0.f, 0.f, true, "gelu"},
                };
                for (const Mode& m : modes) {
                    cpu::NativeFmt mf = base_f;
                    mf.swiglu_limit = m.limit;
                    mf.gate_softcap = m.gcap;
                    mf.up_softcap = m.ucap;
                    mf.gelu = m.gelu;
                    std::vector<float> got_ff0(kExFF), got_ff1(kExFF), ref_ff0(kExFF), ref_ff1(kExFF);
                    float* gfp[2] = {got_ff0.data(), got_ff1.data()};
                    float* rfp[2] = {ref_ff0.data(), ref_ff1.data()};
                    cpu::native_gu_rows(mf, eblob.data(), actp, 2, gfp, 0, kExFF);
                    if (is_stq) cpu::stq_gu_rows(cpu::exl3_isa(), mf, eblob.data(), xp, 2, rfp, 0, kExFF);
                    else cpu::exl3_gu_rows(cpu::exl3_isa(), mf, eblob.data(), xp, 2, rfp, 0, kExFF);
                    if (std::memcmp(got_ff0.data(), plain0.data(), kExFF * sizeof(float)) == 0) {
                        std::printf("FAIL: type %d %s did not differ from plain SiLU\n", etype, m.name);
                        ++bad;
                    }
                    if (std::memcmp(got_ff0.data(), ref_ff0.data(), kExFF * sizeof(float)) != 0 ||
                        std::memcmp(got_ff1.data(), ref_ff1.data(), kExFF * sizeof(float)) != 0) {
                        std::printf("FAIL: type %d native_gu_rows %s mismatch vs direct kernel\n", etype, m.name);
                        ++bad;
                    }
                    std::vector<uint8_t> hq0(mf.h_bytes), hq1(mf.h_bytes);
                    cpu::native_quant_h(mf, ref_ff0.data(), hq0.data());
                    cpu::native_quant_h(mf, ref_ff1.data(), hq1.data());
                    const void* hqp[2] = {hq0.data(), hq1.data()};
                    std::vector<float> dref0(kExH), dref1(kExH), pout0(kExH, kSentinel), pout1(kExH, kSentinel);
                    float* drp[2] = {dref0.data(), dref1.data()};
                    cpu::native_down_rows(mf, eblob.data(), hqp, 2, drp, 0, kExH);
                    cpu::ExpertJobMulti ej;
                    ej.blob = eblob.data();
                    ej.nt = 2;
                    ej.nact[0] = aq0.data();
                    ej.nact[1] = aq1.data();
                    ej.out[0] = pout0.data();
                    ej.out[1] = pout1.data();
                    pool.run_split_multi_native(mf, &ej, 1);
                    if (std::memcmp(pout0.data(), dref0.data(), kExH * sizeof(float)) != 0 ||
                        std::memcmp(pout1.data(), dref1.data(), kExH * sizeof(float)) != 0) {
                        std::printf("FAIL: type %d pool %s mismatch vs native_gu_rows/native_down_rows\n", etype, m.name);
                        ++bad;
                    }
                }
            }
        }
        // STQ_PAIR1 batches through start/finish as the expert tier issues them: experts of mixed rates, one to three
        // tokens each, against native_gu_rows / native_down_rows one expert at a time.
        {
            constexpr int kSH = 1280, kSF = 768, kSE = 13;
            std::mt19937 srng(0x5791u);
            std::normal_distribution<float> snd(0.f, 1.f);
            std::uniform_real_distribution<float> svd(0.5f, 1.5f);
            const int rates[3][2] = {{3, 4}, {4, 5}, {7, 8}};
            cpu::NativeFmt sf[3];
            bool fmt_ok = true;
            for (int k = 0; k < 3; ++k)
                if (!cpu::native_fmt(cpu::kStqPairTypeBase + rates[k][0], cpu::kStqPairTypeBase + rates[k][1], kSH, kSF,
                                     sf[k], ferr)) {
                    std::printf("FAIL: native_fmt(STQ %d, %d): %s\n", rates[k][0], rates[k][1], ferr.c_str());
                    ++bad;
                    fmt_ok = false;
                }
            std::vector<std::vector<uint8_t>> sblob(kSE);
            for (int e = 0; fmt_ok && e < kSE; ++e) {
                const cpu::NativeFmt& f = sf[e % 3];
                sblob[(size_t) e].resize(f.bytes);
                uint8_t* p = sblob[(size_t) e].data();
                for (size_t i = 0; i < f.bytes - f.tail; ++i) p[i] = (uint8_t) (srng() & 0xffu);
                for (size_t i = 0; i < f.tail / 2; ++i) {
                    const uint16_t h16 = basalt::kernels::f16_from_f32(svd(srng));
                    std::memcpy(p + f.bytes - f.tail + 2 * i, &h16, 2);
                }
            }
            std::vector<std::vector<float>> sx(3, std::vector<float>(kSH));
            std::vector<std::vector<uint8_t>> sact(3, std::vector<uint8_t>(fmt_ok ? sf[0].act_bytes : 0));
            for (int t = 0; fmt_ok && t < 3; ++t) {
                for (int i = 0; i < kSH; ++i) sx[(size_t) t][(size_t) i] = snd(srng);
                cpu::native_quant_act(sf[0], sx[(size_t) t].data(), sact[(size_t) t].data());
            }
            for (int nb : {1, 2, 3, 7, 13}) {
                if (!fmt_ok) break;
                cpu::ExpertJobMulti jobs[kSE];
                std::vector<std::vector<float>> got((size_t) 3 * nb, std::vector<float>(kSH, kSentinel));
                std::vector<std::vector<float>> want((size_t) 3 * nb, std::vector<float>(kSH));
                for (int e = 0; e < nb; ++e) {
                    const cpu::NativeFmt& f = sf[e % 3];
                    const int nt = 1 + (e + nb) % 3;
                    const void* ap[3];
                    float* wp[3];
                    std::vector<std::vector<float>> ff(3, std::vector<float>(kSF));
                    std::vector<std::vector<uint8_t>> hq(3, std::vector<uint8_t>(f.h_bytes));
                    float* fp[3];
                    const void* hp[3];
                    jobs[e] = cpu::ExpertJobMulti{};
                    jobs[e].blob = sblob[(size_t) e].data();
                    jobs[e].fmt = &f;
                    jobs[e].nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        ap[t] = jobs[e].nact[t] = sact[(size_t) ((e + t) % 3)].data();
                        jobs[e].out[t] = got[(size_t) (3 * e + t)].data();
                        wp[t] = want[(size_t) (3 * e + t)].data();
                        fp[t] = ff[(size_t) t].data();
                        hp[t] = hq[(size_t) t].data();
                    }
                    cpu::native_gu_rows(f, jobs[e].blob, ap, nt, fp, 0, kSF);
                    for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, fp[t], hq[(size_t) t].data());
                    cpu::native_down_rows(f, jobs[e].blob, hp, nt, wp, 0, kSH);
                }
                if (pool.start_split_multi_native(sf[0], jobs, nb)) pool.finish_split_multi_native();
                for (int e = 0; e < nb; ++e)
                    for (int t = 0; t < jobs[e].nt; ++t)
                        if (std::memcmp(got[(size_t) (3 * e + t)].data(), want[(size_t) (3 * e + t)].data(),
                                        kSH * sizeof(float)) != 0) {
                            std::printf("FAIL: STQ batch of %d experts: expert %d token %d differs from the reference\n",
                                        nb, e, t);
                            ++bad;
                        }
            }
        }
        // Non-64B-aligned byte slices in warm_work and prefetch_until_ready (Q2_0 tails with bytes % 64 in 1..7).
        {
            cpu::ExpertPool tail_pool(std::max(3, std::min(7, W)));
            std::mt19937 trng(0x7a11u);
            std::normal_distribution<float> tnd(0.f, 1.f);
            auto check_tail_shape = [&](int te_h, int te_ff, int nb, bool grouped) {
                cpu::NativeFmt tf;
                if (!cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, te_h, te_ff, tf, ferr)) {
                    std::printf("FAIL: native_fmt(Q2_0, %d, %d): %s\n", te_h, te_ff, ferr.c_str());
                    ++bad;
                    return;
                }
                std::vector<uint8_t> tblob(tf.bytes);
                fill_blob(tblob.data(), tf, (uint64_t) te_h * 97 + (uint64_t) te_ff);
                std::vector<float> tx0((size_t) te_h), tx1((size_t) te_h);
                for (int i = 0; i < te_h; ++i) { tx0[(size_t) i] = tnd(trng); tx1[(size_t) i] = tnd(trng); }
                cpu::ActQ taq[2];
                cpu::act_quant_any(tx0.data(), te_h, taq[0]);
                cpu::act_quant_any(tx1.data(), te_h, taq[1]);
                std::vector<uint8_t> tnact0(tf.act_bytes), tnact1(tf.act_bytes);
                cpu::native_quant_act(tf, tx0.data(), tnact0.data());
                cpu::native_quant_act(tf, tx1.data(), tnact1.data());

                std::vector<float> tg0((size_t) te_ff), tg1((size_t) te_ff), tu0((size_t) te_ff), tu1((size_t) te_ff);
                std::vector<float> tff0((size_t) te_ff), tff1((size_t) te_ff);
                float* tgp[2] = {tg0.data(), tg1.data()};
                float* tup[2] = {tu0.data(), tu1.data()};
                const cpu::ActQ* tap[2] = {&taq[0], &taq[1]};
                cpu::q2_rows_any(tblob.data(), tf.gu_row, te_h / 64, tap, 2, tgp, 0, te_ff);
                cpu::q2_rows_any(tblob.data() + tf.up_off, tf.gu_row, te_h / 64, tap, 2, tup, 0, te_ff);
                const cpu::SwiGlu tglu{};
                for (int r = 0; r < te_ff; ++r) {
                    tff0[(size_t) r] = cpu::swiglu(tglu, tg0[(size_t) r], tu0[(size_t) r]);
                    tff1[(size_t) r] = cpu::swiglu(tglu, tg1[(size_t) r], tu1[(size_t) r]);
                }
                cpu::ActQ ta2[2];
                cpu::act_quant_any(tff0.data(), te_ff, ta2[0]);
                cpu::act_quant_any(tff1.data(), te_ff, ta2[1]);
                const cpu::ActQ* ta2p[2] = {&ta2[0], &ta2[1]};
                std::vector<float> tref0((size_t) te_h), tref1((size_t) te_h);
                float* trp[2] = {tref0.data(), tref1.data()};
                cpu::q2_rows_any(tblob.data() + tf.down_off, tf.d_row, te_ff / 64, ta2p, 2, trp, 0, te_h);

                std::vector<std::vector<float>> tout((size_t) nb * 2, std::vector<float>((size_t) te_h, kSentinel));
                std::vector<cpu::ExpertJobMulti> tjobs((size_t) nb);
                for (int e = 0; e < nb; ++e) {
                    cpu::ExpertJobMulti& tj = tjobs[(size_t) e];
                    tj.blob = tblob.data();
                    tj.nt = 2;
                    tj.act[0] = &taq[0];
                    tj.act[1] = &taq[1];
                    tj.nact[0] = tnact0.data();
                    tj.nact[1] = tnact1.data();
                    tj.out[0] = tout[(size_t) e * 2].data();
                    tj.out[1] = tout[(size_t) e * 2 + 1].data();
                }

                if (grouped) {
                    tail_pool.warm_clear();
                    for (int rep = 0; rep < 64; ++rep) tail_pool.warm_expert(tf, tblob.data());
                    tail_pool.warm_start();
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    tail_pool.warm_stop();
                    if (tail_pool.start_split_multi_native(tf, tjobs.data(), nb)) tail_pool.finish_split_multi_native();
                    for (int e = 0; e < nb; ++e)
                        if (std::memcmp(tout[(size_t) e * 2].data(), tref0.data(), (size_t) te_h * sizeof(float)) != 0 ||
                            std::memcmp(tout[(size_t) e * 2 + 1].data(), tref1.data(), (size_t) te_h * sizeof(float)) != 0) {
                            std::printf("FAIL: Q2_0 grouped tail (%d, %d) mismatch\n", te_h, te_ff);
                            ++bad;
                            break;
                        }
                    return;
                }
                for (int wk : {1, tail_pool.workers()}) {
                    tail_pool.set_active_workers(wk);
                    for (int rep = 0; rep < 8; ++rep) {
                        for (auto& v : tout) std::fill(v.begin(), v.end(), kSentinel);
                        tail_pool.run_split_multi_native(tf, tjobs.data(), nb);
                        bool ok = true;
                        for (int e = 0; e < nb && ok; ++e)
                            if (std::memcmp(tout[(size_t) e * 2].data(), tref0.data(), (size_t) te_h * sizeof(float)) != 0 ||
                                std::memcmp(tout[(size_t) e * 2 + 1].data(), tref1.data(), (size_t) te_h * sizeof(float)) != 0) {
                                std::printf("FAIL: Q2_0 tail (%d, %d) workers=%d mismatch\n", te_h, te_ff, wk);
                                ++bad;
                                ok = false;
                            }
                        if (!ok) break;
                    }
                }
            };
            // Final down slice ends on a non-64-byte boundary (bytes % 64 in {2, 4, 6}).
            check_tail_shape(64, 1920, 6, false);
            check_tail_shape(64, 640, 6, false);
            check_tail_shape(128, 640, 1, false);
            const std::vector<int> cores = cpu::detect_cpu_topology(false).worker_cores;
            if (cores.size() >= 3 && tail_pool.split_by_groups({{cores[0]}, {cores[1]}, {cores[2]}})) {
                tail_pool.set_active_workers(tail_pool.workers());
                // Final group down span ends on a non-64-byte boundary at blob + tf.bytes.
                check_tail_shape(128, 64, 1, true);
                check_tail_shape(64, 640, 2, true);
            }
        }
        // IQ1_M gate/up and IQ2_XXS/IQ2_XS/IQ1_M down with swiglu_limit == 0 must match ggml single-token bitwise.
        constexpr int kFFK = 512;   // QK_K-aligned (256) intermediate width for IQ2/IQ1 down projections
        std::mt19937 krng(0x2026u);
        std::normal_distribution<float> knd(0.f, 1.f);
        std::vector<float> kx0(H), kx1(H);
        for (int i = 0; i < H; ++i) { kx0[(size_t) i] = knd(krng); kx1[(size_t) i] = knd(krng); }
        for (auto pair : {std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS},
                          std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS},
                          std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_M}}) {
            cpu::NativeFmt ef;
            if (!cpu::native_fmt(pair.first, pair.second, H, kFFK, ef, ferr, 0.f)) {
                std::printf("FAIL: native_fmt(%d, %d): %s\n", pair.first, pair.second, ferr.c_str());
                ++bad;
                continue;
            }
            std::vector<uint8_t> blob(ef.bytes);
            fill_blob(blob.data(), ef, (uint64_t) pair.first * 100 + (uint64_t) pair.second);
            std::vector<uint8_t> xq0(ef.act_bytes), xq1(ef.act_bytes);
            cpu::native_quant_act(ef, kx0.data(), xq0.data());
            cpu::native_quant_act(ef, kx1.data(), xq1.data());
            std::vector<float> ff_got[2] = {std::vector<float>(kFFK), std::vector<float>(kFFK)};
            std::vector<float> ff_ref[2] = {std::vector<float>(kFFK), std::vector<float>(kFFK)};
            float* fp[2] = {ff_got[0].data(), ff_got[1].data()};
            const void* act[2] = {xq0.data(), xq1.data()};
            cpu::native_gu_rows(ef, blob.data(), act, 2, fp, 0, kFFK);
            const auto* tg = ggml_get_type_traits_cpu((ggml_type) pair.first);
            for (int r = 0; r < kFFK; ++r)
                for (int t = 0; t < 2; ++t) {
                    float g = 0.f, u = 0.f;
                    tg->vec_dot(H, &g, 0, blob.data() + (size_t) r * ef.gu_row, 0, act[t], 0, 1);
                    tg->vec_dot(H, &u, 0, blob.data() + ef.up_off + (size_t) r * ef.up_row, 0, act[t], 0, 1);
                    ff_ref[t][(size_t) r] = (g / (1.f + std::exp(-g))) * u;
                }
            if (std::memcmp(ff_got[0].data(), ff_ref[0].data(), kFFK * sizeof(float)) != 0 ||
                std::memcmp(ff_got[1].data(), ff_ref[1].data(), kFFK * sizeof(float)) != 0) {
                std::printf("FAIL: IQ1_M native_gu_rows mismatch vs ggml\n");
                ++bad;
            }
            std::vector<uint8_t> hq0(ef.h_bytes), hq1(ef.h_bytes);
            cpu::native_quant_h(ef, ff_ref[0].data(), hq0.data());
            cpu::native_quant_h(ef, ff_ref[1].data(), hq1.data());
            const void* hqp[2] = {hq0.data(), hq1.data()};
            std::vector<float> d_got[2] = {std::vector<float>(H), std::vector<float>(H)};
            std::vector<float> d_ref[2] = {std::vector<float>(H), std::vector<float>(H)};
            float* dp[2] = {d_got[0].data(), d_got[1].data()};
            cpu::native_down_rows(ef, blob.data(), hqp, 2, dp, 0, H);
            const auto* td = ggml_get_type_traits_cpu((ggml_type) pair.second);
            for (int r = 0; r < H; ++r)
                for (int t = 0; t < 2; ++t) {
                    float s = 0.f;
                    td->vec_dot(kFFK, &s, 0, blob.data() + ef.down_off + (size_t) r * ef.d_row, 0, hqp[t], 0, 1);
                    d_ref[t][(size_t) r] = s;
                }
            if (std::memcmp(d_got[0].data(), d_ref[0].data(), H * sizeof(float)) != 0 ||
                std::memcmp(d_got[1].data(), d_ref[1].data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: type %d native_down_rows mismatch vs ggml\n", pair.second);
                ++bad;
            }
        }
    }

    // STQ PAIR1 grouped (mode 9) vs ungrouped (mode 8): bit-exact parity across granularity-aligned CCX slices.
    {
        constexpr int kSH = 512, kSF = 256, kSN = 4, kST = 2;
        const int stq_type = cpu::kStqPairTypeBase + 2;   // n = 28
        cpu::NativeFmt sf;
        std::string serr;
        if (!cpu::native_fmt(stq_type, stq_type, kSH, kSF, sf, serr, 0.f)) {
            std::printf("FAIL: stq native_fmt: %s\n", serr.c_str());
            ++bad;
        } else {
            std::mt19937 srng(0x57a1u);
            std::uniform_real_distribution<float> sud(-1.f, 1.f);
            std::vector<std::vector<uint8_t>> sblobs(kSN, std::vector<uint8_t>(sf.bytes));
            const int dims[6] = {kSH, kSF, kSH, kSF, kSF, kSH};
            for (int e = 0; e < kSN; ++e) {
                uint8_t* b = sblobs[(size_t) e].data();
                for (size_t i = 0; i < sf.bytes - sf.tail; ++i) b[i] = (uint8_t) (srng() & 0xffu);
                uint8_t* v = b + sf.bytes - sf.tail;
                for (int m = 0; m < 6; ++m)
                    for (int i = 0; i < dims[m]; ++i, v += 2) {
                        const uint16_t h16 = basalt::kernels::f16_from_f32(((srng() & 1) ? -1.f : 1.f) * (m % 2 ? 1.0f : 0.01f));
                        std::memcpy(v, &h16, 2);
                    }
            }
            std::vector<std::vector<float>> sx(kST, std::vector<float>(kSH));
            for (int t = 0; t < kST; ++t)
                for (int i = 0; i < kSH; ++i) sx[(size_t) t][(size_t) i] = sud(srng);
            std::vector<std::vector<float>> out_ref(kSN * kST, std::vector<float>(kSH, 0.f));
            std::vector<std::vector<float>> out_grp(kSN * kST, std::vector<float>(kSH, 0.f));
            std::vector<cpu::ExpertJobMulti> sjobs(kSN);
            auto fill_jobs = [&](std::vector<std::vector<float>>& outs) {
                for (int e = 0; e < kSN; ++e) {
                    cpu::ExpertJobMulti& j = sjobs[(size_t) e];
                    j.blob = sblobs[(size_t) e].data();
                    j.fmt = &sf;
                    j.nt = kST;
                    for (int t = 0; t < kST; ++t) {
                        j.nact[t] = sx[(size_t) t].data();
                        j.out[t] = outs[(size_t) e * kST + (size_t) t].data();
                    }
                }
            };
            const std::vector<int> cores = cpu::detect_cpu_topology(false).worker_cores;
            if (cores.size() >= 4) {
                cpu::ExpertPool upool(4);
                fill_jobs(out_ref);
                upool.run_split_multi_native(sf, sjobs.data(), kSN);
                cpu::ExpertPool gpool(4);
                if (gpool.split_by_groups({{cores[0]}, {cores[1]}, {cores[2]}, {cores[3]}})) {
                    for (int rep = 0; rep < 4; ++rep) {
                        for (auto& v : out_grp) std::fill(v.begin(), v.end(), 0.f);
                        fill_jobs(out_grp);
                        gpool.run_split_multi_native(sf, sjobs.data(), kSN);
                        for (int e = 0; e < kSN; ++e)
                            for (int t = 0; t < kST; ++t)
                                if (std::memcmp(out_grp[(size_t) e * kST + (size_t) t].data(),
                                                out_ref[(size_t) e * kST + (size_t) t].data(), kSH * sizeof(float)) != 0) {
                                    std::printf("FAIL: STQ PAIR1 grouped mode 9 mismatch e=%d t=%d rep=%d\n", e, t, rep);
                                    ++bad;
                                }
                    }
                }
            }
        }
    }

    // Grouped mode 9 via run_split_multi_native on Q6_K/Q8_0 and Q4_K/Q5_1 at real model dimensions (including > kMaxSplitMulti).
    {
        const std::vector<std::vector<int>> l3 = basalt::platform::cpu_l3_groups();
        if (l3.size() >= 2 && l3.size() <= (size_t) cpu::ExpertPool::kMaxGroups && W >= (int) l3.size()) {
            cpu::ExpertPool gpool(W);
            if (gpool.split_by_groups(l3)) {
                std::mt19937 grng(0x6c00u);
                for (auto pair : {std::pair<int, int>{GGML_TYPE_Q6_K, GGML_TYPE_Q8_0},
                                  std::pair<int, int>{GGML_TYPE_Q4_K, GGML_TYPE_Q5_1}}) {
                    Format fm;
                    fm.gu = pair.first;
                    fm.d = pair.second;
                    std::string gerr;
                    if (!cpu::native_fmt(fm.gu, fm.d, H, FF, fm.f, gerr)) {
                        std::printf("FAIL: grouped native_fmt(%d, %d): %s\n", fm.gu, fm.d, gerr.c_str());
                        ++bad;
                        continue;
                    }
                    fm.blobs.resize(16);
                    for (int b = 0; b < 16; ++b) {
                        fm.blobs[(size_t) b].resize(fm.f.bytes);
                        fill_blob(fm.blobs[(size_t) b].data(), fm.f, (uint64_t) fm.gu * 500 + (uint64_t) fm.d * 30 + (uint64_t) b);
                    }
                    std::normal_distribution<float> gnd(0.f, 1.f);
                    std::vector<float> gx(H);
                    fm.nact.assign(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
                    fm.actq.resize(MAXT);
                    for (int t = 0; t < MAXT; ++t) {
                        for (auto& v : gx) v = gnd(grng);
                        cpu::native_quant_act(fm.f, gx.data(), fm.nact[(size_t) t].data());
                        cpu::act_quant_any(gx.data(), H, fm.actq[(size_t) t]);
                    }
                    for (int n : {1, 3, 15, 97}) {
                        std::vector<int> nts((size_t) n), bidx((size_t) n);
                        for (int e = 0; e < n; ++e) {
                            nts[(size_t) e] = 1 + (int) (grng() % MAXT);
                            bidx[(size_t) e] = (int) (grng() % fm.blobs.size());
                        }
                        std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H));
                        std::vector<std::vector<float>> got((size_t) n * MAXT, std::vector<float>(H, kSentinel));
                        std::vector<cpu::ExpertJobMulti> gjobs((size_t) n);
                        for (int e = 0; e < n; ++e) {
                            float* o[MAXT];
                            for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                            serial_expert(fm, fm.blobs[(size_t) bidx[(size_t) e]].data(), nts[(size_t) e], o);
                            cpu::ExpertJobMulti& j = gjobs[(size_t) e];
                            j.blob = fm.blobs[(size_t) bidx[(size_t) e]].data();
                            j.nt = nts[(size_t) e];
                            for (int t = 0; t < j.nt; ++t) {
                                j.nact[t] = fm.nact[(size_t) t].data();
                                j.act[t] = &fm.actq[(size_t) t];
                                j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                            }
                        }
                        gpool.run_split_multi_native(fm.f, gjobs.data(), n);
                        ++checked;
                        for (int e = 0; e < n; ++e)
                            for (int t = 0; t < nts[(size_t) e]; ++t)
                                if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(),
                                                got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                                    std::printf("FAIL: grouped mode 9 gu %d down %d n=%d e=%d t=%d\n",
                                                fm.gu, fm.d, n, e, t);
                                    ++bad;
                                    e = n;
                                    break;
                                }
                    }
                }
            }
        }
    }

    // ExpertPool::copy_bytes (mode 11): sizes across threshold, misaligned src/dst, guard bytes, dst==src,
    // after idle_start, active-worker sweeps, and L3-grouped pool.
    {
        auto check_copy_bytes = [&](cpu::ExpertPool& p, const char* tag) {
            constexpr size_t kGuard = 128;
            constexpr uint8_t kGuardByte = 0xa5;
            constexpr size_t kMaxSz = (10u << 20) + 13u;
            std::vector<uint8_t> src_buf(kMaxSz + 128);
            std::vector<uint8_t> dst_buf(kMaxSz + 128 + 2 * kGuard);
            std::mt19937_64 crng(0xc09700u);
            for (size_t i = 0; i + 8 <= src_buf.size(); i += 8) {
                const uint64_t v = crng();
                std::memcpy(src_buf.data() + i, &v, 8);
            }
            const size_t sizes[] = {
                0, 1, 7, 15, 16, 63, 64, 65, 255, 256, 4095, 65535,
                cpu::ExpertPool::kCopyMinBytes - 1,
                cpu::ExpertPool::kCopyMinBytes,
                cpu::ExpertPool::kCopyMinBytes + 1,
                512u << 10, (1u << 20) + 37u, kMaxSz,
            };
            const size_t dst_offs[] = {0, 1, 7, 16, 31, 33, 63};
            const size_t src_offs[] = {0, 3, 17, 63};
            for (size_t sz : sizes) {
                for (size_t doff : dst_offs) {
                    const size_t soff = src_offs[(sz + doff) % (sizeof(src_offs) / sizeof(src_offs[0]))];
                    std::memset(dst_buf.data() + kGuard - 64, kGuardByte, 64);
                    uint8_t* dst = dst_buf.data() + kGuard + doff;
                    std::memset(dst - 16, kGuardByte, 16);
                    std::memset(dst, 0x5a, sz);
                    std::memset(dst + sz, kGuardByte, 64);
                    p.copy_bytes(dst, src_buf.data() + soff, sz);
                    ++checked;
                    if (sz > 0 && std::memcmp(dst, src_buf.data() + soff, sz) != 0) {
                        std::printf("FAIL: copy_bytes(%s) data mismatch sz=%zu doff=%zu soff=%zu\n", tag, sz, doff, soff);
                        ++bad;
                        return;
                    }
                    for (size_t g = 0; g < 16; ++g)
                        if (dst[-(ptrdiff_t) g - 1] != kGuardByte) {
                            std::printf("FAIL: copy_bytes(%s) pre-guard clobbered sz=%zu doff=%zu g=%zu\n", tag, sz, doff, g);
                            ++bad;
                            return;
                        }
                    for (size_t g = 0; g < 64; ++g)
                        if (dst[sz + g] != kGuardByte) {
                            std::printf("FAIL: copy_bytes(%s) post-guard clobbered sz=%zu doff=%zu g=%zu\n", tag, sz, doff, g);
                            ++bad;
                            return;
                        }
                }
            }
            // dst == src no-op safety
            std::vector<uint8_t> same_ref(src_buf.begin(), src_buf.begin() + (int) (cpu::ExpertPool::kCopyMinBytes + 17));
            p.copy_bytes(src_buf.data(), src_buf.data(), same_ref.size());
            if (std::memcmp(src_buf.data(), same_ref.data(), same_ref.size()) != 0) {
                std::printf("FAIL: copy_bytes(%s) dst==src mutated buffer\n", tag);
                ++bad;
            }
            // Transition directly out of idle_start()
            auto idle_spin = [](void*, int, int, const std::atomic<bool>& stop) {
                while (!stop.load(std::memory_order_acquire)) std::this_thread::yield();
            };
            p.idle_start(idle_spin, nullptr);
            uint8_t* dst = dst_buf.data() + kGuard;
            const size_t sz = 2u << 20;
            std::memset(dst, 0x33, sz);
            p.copy_bytes(dst, src_buf.data(), sz);
            p.idle_stop();
            if (std::memcmp(dst, src_buf.data(), sz) != 0) {
                std::printf("FAIL: copy_bytes(%s) after idle_start mismatch\n", tag);
                ++bad;
            }
        };
        const int saved_active = pool.active_workers();
        for (int aw : {1, std::max(1, W / 2), W}) {
            pool.set_active_workers(aw);
            char tag[32];
            std::snprintf(tag, sizeof(tag), "active=%d", aw);
            check_copy_bytes(pool, tag);
        }
        pool.set_active_workers(saved_active);
        const std::vector<std::vector<int>> l3 = basalt::platform::cpu_l3_groups();
        if (l3.size() >= 2 && l3.size() <= (size_t) cpu::ExpertPool::kMaxGroups && W >= (int) l3.size()) {
            cpu::ExpertPool gpool(W);
            if (gpool.split_by_groups(l3)) check_copy_bytes(gpool, "grouped");
        }
    }

    // Exercise both sides of the 16-bit batch limit and a partial third batch.
    {
        for (int n_tasks : {0, 1, 2, 17, 1000, 65534, 65535, 65536, 70000, 131071}) {
            std::vector<int> hits((size_t) n_tasks, 0);
            pool.parallel_for(
                n_tasks,
                [](void* p, int i) {
                    auto* h = (int*) p;
                    h[i] += 1;
                },
                hits.data());
            for (int i = 0; i < n_tasks; ++i) {
                if (hits[(size_t) i] != 1) {
                    std::printf("FAIL: parallel_for(n=%d) idx=%d count=%d\n", n_tasks, i, hits[(size_t) i]);
                    ++bad;
                    break;
                }
            }
        }
        const int prev_active = pool.active_workers();
        pool.set_active_workers(1);
        std::vector<int> one_hits(64, 0);
        pool.parallel_for(
            64,
            [](void* p, int i) {
                auto* h = (int*) p;
                h[i] = i + 1;
            },
            one_hits.data());
        pool.set_active_workers(prev_active);
        for (int i = 0; i < 64; ++i) {
            if (one_hits[(size_t) i] != i + 1) {
                std::printf("FAIL: parallel_for(active=1) idx=%d got=%d\n", i, one_hits[(size_t) i]);
                ++bad;
                break;
            }
        }
        // Parallel native_quant_act matches serial native_quant_act bit-for-bit across non-zero tokens.
        for (const Format& fm : formats) {
            constexpr int kToks = 161;
            static constexpr int kChunk = 16;
            const cpu::NativeFmt& qf = fm.f;
            std::vector<float> qx((size_t) kToks * (size_t) H);
            for (size_t i = 0; i < qx.size(); ++i) qx[i] = (float) ((int) (i % 257) - 128) * 0.01f + 0.005f;
            std::vector<uint8_t> ref_act((size_t) kToks * cpu::kNativeActBytes, 0);
            std::vector<uint8_t> par_act((size_t) kToks * cpu::kNativeActBytes, 0);
            for (int i = 0; i < kToks; ++i) {
                cpu::native_quant_act(qf, qx.data() + (size_t) i * (size_t) H,
                                      ref_act.data() + (size_t) i * cpu::kNativeActBytes);
            }
            struct QParCtx {
                const cpu::NativeFmt* f;
                const float* x;
                uint8_t* dst;
                int h;
                int n;
            } qctx{&qf, qx.data(), par_act.data(), H, kToks};
            pool.parallel_for(
                (kToks + kChunk - 1) / kChunk,
                [](void* p, int c) {
                    const auto* q = (const QParCtx*) p;
                    const int i0 = c * kChunk;
                    const int i1 = std::min(q->n, i0 + kChunk);
                    for (int i = i0; i < i1; ++i) {
                        cpu::native_quant_act(*q->f, q->x + (size_t) i * (size_t) q->h,
                                              q->dst + (size_t) i * cpu::kNativeActBytes);
                    }
                },
                &qctx);
            if (std::memcmp(ref_act.data(), par_act.data(), ref_act.size()) != 0) {
                std::printf("FAIL: parallel_for native_quant_act mismatch vs serial (%d/%d)\n", fm.gu, fm.d);
                ++bad;
            }
        }
    }

    if (bench) {   // a decode layer (15 experts x 2 tokens) and a prompt-sized one (96 x 8), experts far apart in memory
        for (const Format& fm : formats) {
            for (auto shape : {std::pair<int, int>{15, 2}, {96, 8}}) {
                const int n = shape.first, nt = shape.second, reps = n > 32 ? 40 : 200;
                std::vector<std::vector<float>> got((size_t) n * (size_t) nt, std::vector<float>(H));
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                std::vector<double> us;
                for (int r = 0; r < reps; ++r) {
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = fm.blobs[(size_t) ((r * n + e) % kBlobs)].data();
                        j.nt = nt;
                        for (int t = 0; t < nt; ++t) {
                            j.nact[t] = fm.nact[(size_t) t].data();
                            j.act[t] = &fm.actq[(size_t) t];
                            j.out[t] = got[(size_t) e * (size_t) nt + (size_t) t].data();
                        }
                    }
                    const double t0 = now_ms();
                    pool.run_split_multi_native(fm.f, jobs.data(), n);
                    us.push_back((now_ms() - t0) * 1e3);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2];
                std::printf("  gu %2d down %2d: %2d experts x %d tokens, %d workers + host: median %.1f us (%.1f GB/s)\n", fm.gu, fm.d, n, nt,
                            pool.workers(), med, (double) n * (double) fm.f.bytes / (med * 1e3));
            }
        }
        // Ungrouped vs L3-grouped comparison for Q6_K/Q8_0.
        const std::vector<std::vector<int>> l3 = basalt::platform::cpu_l3_groups();
        if (l3.size() >= 2 && l3.size() <= (size_t) cpu::ExpertPool::kMaxGroups && W >= (int) l3.size()) {
            Format q6;
            q6.gu = GGML_TYPE_Q6_K;
            q6.d = GGML_TYPE_Q8_0;
            std::string qerr;
            if (cpu::native_fmt(q6.gu, q6.d, H, FF, q6.f, qerr)) {
                q6.blobs.resize(kBlobs);
                for (int b = 0; b < kBlobs; ++b) {
                    q6.blobs[(size_t) b].resize(q6.f.bytes);
                    fill_blob(q6.blobs[(size_t) b].data(), q6.f, 0x9600u + (uint64_t) b);
                }
                std::mt19937 qrng(42);
                std::normal_distribution<float> qnd(0.f, 1.f);
                std::vector<float> qx(H);
                q6.nact.assign(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
                for (int t = 0; t < MAXT; ++t) {
                    for (auto& v : qx) v = qnd(qrng);
                    cpu::native_quant_act(q6.f, qx.data(), q6.nact[(size_t) t].data());
                }
                cpu::ExpertPool gpool(W);
                if (gpool.split_by_groups(l3)) {
                    for (auto shape : {std::pair<int, int>{15, 2}, {15, 8}}) {
                        const int n = shape.first, nt = shape.second, reps = 200;
                        std::vector<std::vector<float>> got((size_t) n * (size_t) nt, std::vector<float>(H));
                        std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                        auto run_one = [&](cpu::ExpertPool& p) -> double {
                            std::vector<double> us;
                            for (int r = 0; r < reps; ++r) {
                                for (int e = 0; e < n; ++e) {
                                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                                    j.blob = q6.blobs[(size_t) ((r * n + e) % kBlobs)].data();
                                    j.nt = nt;
                                    for (int t = 0; t < nt; ++t) {
                                        j.nact[t] = q6.nact[(size_t) t].data();
                                        j.out[t] = got[(size_t) e * (size_t) nt + (size_t) t].data();
                                    }
                                }
                                const double t0 = now_ms();
                                p.run_split_multi_native(q6.f, jobs.data(), n);
                                us.push_back((now_ms() - t0) * 1e3);
                            }
                            std::sort(us.begin(), us.end());
                            return us[us.size() / 2];
                        };
                        const double u_med = run_one(pool);
                        const double g_med = run_one(gpool);
                        std::printf("  Q6_K/Q8_0 %2dx%d ungrouped %.1f us (%.1f GB/s) vs grouped(%zu L3) %.1f us (%.1f GB/s)\n",
                                    n, nt, u_med, (double) n * (double) q6.f.bytes / (u_med * 1e3),
                                    l3.size(), g_med, (double) n * (double) q6.f.bytes / (g_med * 1e3));
                    }
                }
            }
        }
        // Cold-DRAM 10 MiB copy microbench: 1t std::memcpy vs ExpertPool::copy_bytes (16 distinct pairs > L3).
        {
            constexpr size_t kCopySz = 10u << 20;
            constexpr int kPairs = 16;
            constexpr int kReps = 64;
            std::vector<uint8_t> src_ring((size_t) kPairs * kCopySz);
            std::vector<uint8_t> dst_ring((size_t) kPairs * kCopySz);
            for (size_t i = 0; i < src_ring.size(); i += 4096) src_ring[i] = (uint8_t) (i >> 12);
            std::memset(dst_ring.data(), 0, dst_ring.size());
            auto bench_copy = [&](bool parallel) -> double {
                // Warm once outside timed loop
                for (int r = 0; r < kPairs; ++r) {
                    uint8_t* d = dst_ring.data() + (size_t) r * kCopySz;
                    const uint8_t* s = src_ring.data() + (size_t) r * kCopySz;
                    if (parallel) pool.copy_bytes(d, s, kCopySz);
                    else std::memcpy(d, s, kCopySz);
                }
                std::vector<double> us;
                us.reserve(kReps);
                for (int r = 0; r < kReps; ++r) {
                    const size_t idx = (size_t) (r % kPairs);
                    uint8_t* d = dst_ring.data() + idx * kCopySz;
                    const uint8_t* s = src_ring.data() + idx * kCopySz;
                    const double t0 = now_ms();
                    if (parallel) pool.copy_bytes(d, s, kCopySz);
                    else std::memcpy(d, s, kCopySz);
                    us.push_back((now_ms() - t0) * 1e3);
                }
                std::sort(us.begin(), us.end());
                return us[us.size() / 2];
            };
            const double m_us = bench_copy(false);
            const double p_us = bench_copy(true);
            const double m_gbs = (double) kCopySz / (m_us * 1e3);
            const double p_gbs = (double) kCopySz / (p_us * 1e3);
            std::printf("  copy_bytes 10 MiB cold: 1t memcpy %.1f us (%.1f GB/s copy, %.1f GB/s DRAM 3x) | "
                        "%d+1t stream_nt %.1f us (%.1f GB/s copy, %.1f GB/s DRAM 2x)\n",
                        m_us, m_gbs, 3.0 * m_gbs, pool.workers(), p_us, p_gbs, 2.0 * p_gbs);
        }

        trellis_pool_bench(pool);
    }
    return bad == 0 ? 0 : 1;
}
