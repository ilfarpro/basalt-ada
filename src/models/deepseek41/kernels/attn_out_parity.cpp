// Grouped output parity: attn_out's wo_a stage as one launch against one native single-column MMVQ launch per
// (token, group) (bitwise, with an output hash) and against a double-precision CPU reference on dequantised weights.
// Also the token's independence of the call's width. Prints a microbench line.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>
#include <random>

using namespace basalt::models::deepseek41;
using dstest::Dev;
namespace K = basalt::kernels;

namespace {

constexpr int kRows = kAttnGroups * kAttnOutRank;

const char* type_name(int type) {
    return type == 14 ? "q6_k" : type == 13 ? "q5_k" : type == 8 ? "q8_0" : type == 46 ? "mxfp8" : "bf16";
}

double e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

double ue8m0_val(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}

void put_bf16(uint8_t* p, float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint16_t b = (uint16_t) (u >> 16);
    std::memcpy(p, &b, 2);
}

uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

cudaStream_t g_stream;

int run(int type, int T, bool bench, dstest::Verdict& v) {
    const size_t bsz = type == 14 ? 210 : type == 13 ? 176 : type == 8 ? 34 : type == 46 ? 132 : 64;
    const int elems = type == 46 ? 128 : (type == 8 || type == 30) ? 32 : 256;
    const int kBlocks = kAttnGroupIn / elems;
    std::vector<uint8_t> w((size_t) kRows * kBlocks * bsz);
    std::mt19937 g(1234 + type);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kRows * kBlocks; ++i) {
        uint8_t* b = &w[i * bsz];
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (116 + g() % 8);
            for (int k = 0; k < 128; ++k)
                if ((b[4 + k] & 0x7F) == 0x7F) b[4 + k] = 0x38;
        } else if (type == 14) put_half(b + 208, 0.003f + 0.001f * (float) (g() % 7));
        else if (type == 13) { put_half(b, 0.004f); put_half(b + 2, 0.002f); }
        else if (type == 8) put_half(b, 0.0002f + 0.0001f * (float) (g() % 7));
        else {
            for (int j = 0; j < 32; ++j) put_bf16(b + 2 * j, (float) ((int) (g() % 2001) - 1000) * 1e-4f);
        }
    }
    const std::vector<float> attn = dstest::randn((size_t) T * kAttnHeads * kAttnHeadDim, 77 + T);
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    Dev<float> da(attn);
    const size_t xq_bytes = attn_out_scratch_bytes(T);
    Dev<uint8_t> xq(xq_bytes);
    Dev<float> oa_new((size_t) T * kAttnGroups * kAttnOutRank), oa_ref((size_t) T * kAttnGroups * kAttnOutRank);
    K::native_quantize_q8_1(da.p, xq.p, kAttnHeads * kAttnHeadDim, T, g_stream);
    if (!wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, g_stream)) { std::printf("FAIL: type unsupported\n"); return 1; }
    const size_t col_q8 = K::native_q8_1_bytes(kAttnGroupIn, 1);
    const size_t group_w = K::native_mmvq_weight_bytes(type, kAttnGroupIn, kAttnOutRank);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) (t * kAttnGroups + gi) * col_q8,
                           oa_ref.p + (size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = oa_new.down(), ref = oa_ref.down();
    const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
    std::printf("type %d (%s) T=%d: bitwise vs native mmvq %s, hash %016llx\n", type, type_name(type), T,
                same ? "yes" : "NO", (unsigned long long) fnv(got));
    v.expect(same, "grouped wo_a equals native mmvq bitwise");
    // Width-invariance: compare token 0 of T > 1 against a dedicated T=1 call sharing token 0's activations.
    if (T > 1) {
        std::vector<float> attn0(attn.begin(), attn.begin() + (ptrdiff_t) (kAttnHeads * kAttnHeadDim));
        Dev<float> da0(attn0);
        Dev<uint8_t> xq0(attn_out_scratch_bytes(1));
        Dev<float> oa0(kAttnGroups * kAttnOutRank);
        K::native_quantize_q8_1(da0.p, xq0.p, kAttnHeads * kAttnHeadDim, 1, g_stream);
        if (!wo_a_grouped(type, dw.p, xq0.p, oa0.p, 1, g_stream)) { std::printf("FAIL: type unsupported\n"); return 1; }
        dstest::check(cudaStreamSynchronize(g_stream), "sync0");
        const auto got0 = oa0.down();
        const bool winv = std::memcmp(got.data(), got0.data(), got0.size() * 4) == 0;
        std::printf("  width-invariance tok0 vs T=1: %s\n", winv ? "bitwise" : "DIFFER");
        v.expect(winv, "grouped wo_a token 0 is width-invariant");
    }
    if (type == 46 && (T == 1 || T == 6)) {
        // attn_out_q8 with aliased xq_scratch must match attn_out bitwise
        Dev<float> ob_out1((size_t) T * kAttnEmbd), ob_out2((size_t) T * kAttnEmbd);
        const size_t ob_blocks = (kAttnGroups * kAttnOutRank) / 128;
        std::vector<uint8_t> wb((size_t) kAttnEmbd * ob_blocks * 132, 0x38);
        for (size_t i = 0; i < (size_t) kAttnEmbd * ob_blocks; ++i)
            for (int s = 0; s < 4; ++s) wb[i * 132 + s] = 120;
        Dev<uint8_t> dwb(wb.size());
        dwb.up(wb);
        AttnOutWeights ow{dw.p, 46, dwb.p, 46};
        attn_out(da.p, ow, T, xq.p, oa_ref.p, ob_out1.p, g_stream);
        K::native_quantize_q8_1(da.p, xq.p, kAttnHeads * kAttnHeadDim, T, g_stream);
        attn_out_q8(xq.p, ow, T, xq.p, oa_new.p, ob_out2.p, g_stream);
        dstest::check(cudaStreamSynchronize(g_stream), "attn_out_q8");
        v.expect(ob_out1.down() == ob_out2.down(), "attn_out_q8 equals attn_out bitwise");
    }
    // CPU reference on a row subset, unquantised activations
    double se = 0, sr = 0, max_abs = 0, max_rel = 0;
    std::vector<float> wrow(256);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < kAttnGroups; ++gi)
            for (int r = 0; r < kAttnOutRank; r += 61) {
                double acc = 0;
                for (int kb = 0; kb < kBlocks; ++kb) {
                    const uint8_t* b = &w[((size_t) (gi * kAttnOutRank + r) * kBlocks + kb) * bsz];
                    if (type == 46) {
                        for (int e = 0; e < 128; ++e) wrow[e] = (float) (e4m3_val(b[4 + e]) * ue8m0_val(b[e / 32]));
                    } else if (type == 14) basalt::dequantize_q6_K(b, wrow.data());
                    else if (type == 13) basalt::dequantize_q5_K(b, wrow.data());
                    else if (type == 8) basalt::dequantize_q8_0(b, wrow.data());
                    else basalt::dequantize_bf16(b, wrow.data(), elems);
                    for (int e = 0; e < elems; ++e) acc += (double) wrow[e] * attn[(size_t) (t * kAttnGroups + gi) * kAttnGroupIn + kb * elems + e];
                }
                const double o = got[(size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank + r];
                const double diff = std::fabs(o - acc);
                if (diff > max_abs) max_abs = diff;
                const double denom = std::fabs(acc) > 1e-6 ? std::fabs(acc) : 1.0;
                if (diff / denom > max_rel) max_rel = diff / denom;
                se += diff * diff;
                sr += acc * acc;
            }
    const double rel = std::sqrt(se / sr);
    std::printf("  CPU reference rel RMS %.4f, max_abs %.3e, max_rel %.3e (q8_1 activation)\n", rel, max_abs, max_rel);
    v.expect(rel < 0.03, "CPU reference");
    if (bench) {
        const double bytes = (double) w.size();
        const double us_new = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s); });
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=%d", type_name(type), T);
        dstest::bench_line(name, us_new, bytes);
        if (T == 1 || T == 3 || T == 8) {
            const double us_old = dstest::bench_stream_us([&](void* s) {
                for (int t = 0; t < T; ++t)
                    for (int gi = 0; gi < kAttnGroups; ++gi)
                        K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w,
                                       (const char*) xq.p + (size_t) (t * kAttnGroups + gi) * col_q8,
                                       oa_ref.p + (size_t) t * kAttnGroups * kAttnOutRank + (size_t) gi * kAttnOutRank,
                                       kAttnGroupIn, kAttnOutRank, 1, s);
            });
            std::snprintf(name, sizeof name, "wo_a %dx native %s T=%d", 8 * T, type_name(type), T);
            dstest::bench_line(name, us_old, bytes);
        }
    }
    return 0;
}

}  // namespace

int main() {
    dstest::check(cudaStreamCreate(&g_stream), "stream");
    dstest::Verdict v;
    for (int type : {14, 13, 8, 46, 30})
        for (int T : {1, 2, 3, 4, 6, 8}) run(type, T, true, v);
    run(46, 16, true, v);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
