// prefill_width_test - a token's dense prompt product must not depend on how many rows share the launch (#132).
//
// The prompt path's non-MMQ dense products go through Gemm::f16 / Gemm::bf16, whose cuBLAS call takes the chunk's row
// count T as part of the problem shape.  CONTRIBUTING ("What every change must include", item 1) says a token's output
// must not depend on the batch or window width, so this test runs a chunk at the width the prompt path uses for a full
// window (512 rows), then runs the same token rows again in narrower batches (37, 64, 300, 511 rows, row r placed at
// (r + 7) % w as in the issue's measurement), and compares every FP32 value bit for bit.  It also runs the rows inside a
// wider batch (700 rows, rows 0..511 unchanged) because a prompt chunk can be wider than one window.
//
// Geometries are the model's dense prompt products (gemm.hpp's callers): ssm_out / attn_output 2560 x 6144,
// attn_k / attn_v 512 x 2560, attn_gate 6144 x 2560, the shared expert's gate/up 640 x 2560 and the HC down projection
// 320 x 10240 - the shape cuBLAS pins no algorithm for, which the thin kernel takes with a split of K fixed by the
// weight shape - on random FP16 and BF16 weights and activations.  Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t WIDE = 512;    // the width the prompt path reads a full window with
constexpr int64_t NARROW[] = {37, 64, 300, 511};
constexpr int64_t WIDER = 700;   // a chunk wider than the window

// Deterministic values in [-1, 1), so every run of the test compares the same problem.
uint32_t rng = 12345u;
float next_value() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

uint16_t to_f16(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
}

uint16_t to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    return (uint16_t) (bits >> 16);   // truncation: any BF16 value is a valid input, exact rounding is not the point
}

struct Geometry {
    int64_t N, K;
    const char* name;
};

int failures = 0;

// Runs `batch_rows` rows placed as the callers of the product would, and compares the rows that also ran at WIDE.
// `w` is the DEVICE weights, as every caller hands the product device pointers; the host vector here used to be passed
// instead, which this box served through pageable memory access (and so gave the same numbers) while a box without that
// attribute would have read host memory from the kernel.
void check_width(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g, int64_t batch_rows,
                 const uint16_t* w, const std::vector<uint16_t>& wide_x,
                 const std::vector<float>& wide_y, uint16_t* x, float* y) {
    const int64_t N = g.N, K = g.K, ldy = N;
    // Narrow: row r of the wide problem sits at (r + 7) % batch_rows.  Wider: the first WIDE rows stay in place.
    std::vector<uint16_t> host_x((size_t) K * batch_rows);
    for (int64_t r = 0; r < batch_rows; r++) {
        const int64_t src = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        if (src >= WIDE) continue;
        std::memcpy(host_x.data() + (size_t) src * K, wide_x.data() + (size_t) r * K, (size_t) K * sizeof(uint16_t));
    }
    cudaMemcpy(x, host_x.data(), host_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, (size_t) ldy * batch_rows * sizeof(float));
    if (bf16) gemm.bf16(x, w, y, batch_rows, N, K, ldy, 0.0f);   // the weights on the device (a host pointer reads only under HMM)
    else gemm.f16(x, w, y, batch_rows, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();

    std::vector<float> got((size_t) ldy * batch_rows);
    cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    const int64_t rows = batch_rows <= WIDE ? batch_rows : WIDE;
    int64_t differing_rows = 0, differing_values = 0;
    double worst = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t dst = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        int64_t row_diff = 0;
        for (int64_t c = 0; c < N; c++) {
            const float a = wide_y[(size_t) r * ldy + (size_t) c];
            const float b = got[(size_t) dst * ldy + (size_t) c];
            if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                differing_values++;
                row_diff++;
                const double d = a > b ? (double) a - b : (double) b - a;
                if (d > worst) worst = d;
            }
        }
        if (row_diff) differing_rows++;
    }
    std::printf("  %-10s N=%lld K=%lld T=%lld vs %lld: differing rows %lld/%lld, values %lld/%lld, worst |diff| %.3g\n",
                g.name, (long long) N, (long long) K, (long long) WIDE, (long long) batch_rows,
                (long long) differing_rows, (long long) rows, (long long) differing_values,
                (long long) rows * N, worst);
    if (differing_values) failures++;
}

// One BF16 value per operand row: a row of the activations carries its token's pattern, a row of the weights its
// column's, so every output (t, n) has an expected value of its own, K * a_t * b_n.  The eight patterns are the BF16
// 0x3838 .. 0x3f3f, one narrow band: no overflow and no denormals, and no operand equal all over - which would both
// make every output the same number (so a launch could skip tiles unnoticed) and give the card the cheapest possible
// toggling to clock itself up on.
unsigned char row_pattern(int64_t i) { return (unsigned char) (0x38 + (i & 7)); }

double bf16_of_pattern(unsigned char p) {
    const uint32_t bits = (uint32_t) p * 0x101u << 16;   // both bytes alike: the BF16 as the high word of a float
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// The price of the route a shape takes: one launch in microseconds, the bytes it moves and the MMA it does.  Weights,
// activations and output are device buffers here, as in every caller.  BF16 because that is what the prompt path's
// non-MMQ products are; the bitwise gate above covers FP16 too.  Each row also says whether the launch really did the
// whole product, because a µs figure divided into 2*N*K*T only means something if the launch did the 2*N*K*T: the
// output starts as NaNs and every (t, n) wants its own number, so a launch that skipped a tile leaves NaNs where it
// did not compute and one that shortened the reduction lands on another value, whatever route ran - a split of K with
// its partial sums included.  A row that says MISMATCH did less than the time is charged for.
//
// The launch is timed three ways because one figure divided into 2*N*K*T is only a rate if the time is the work's.  A
// GeForce of this class reaches somewhere near 100 TFLOP/s of BF16 with FP32 accumulate at best, and a row that claims
// more has measured something other than the product: `batched` is the event pair around the rep loop, `host` is the
// wall clock around the same loop (an event pair that missed the work would sit far below it), `solo` is the median of
// the same launches fenced one by one (back-to-back launches can let a call return before its work lands).  Three
// agreeing figures are a rate; a batched figure the other two deny is an artifact and gets reported as one.
void time_geometry(basalt::prefill::Gemm& gemm, const Geometry& g, int64_t T) {
    const int64_t N = g.N, K = g.K, ldy = N;
    uint16_t* w = nullptr;
    uint16_t* x = nullptr;
    float* y = nullptr;
    cudaMalloc(&w, (size_t) K * N * sizeof(uint16_t));
    cudaMalloc(&x, (size_t) K * T * sizeof(uint16_t));
    cudaMalloc(&y, (size_t) ldy * T * sizeof(float));
    for (int64_t n = 0; n < N; n++) cudaMemset((char*) w + (size_t) n * K * 2, row_pattern(n), (size_t) K * 2);
    for (int64_t t = 0; t < T; t++) cudaMemset((char*) x + (size_t) t * K * 2, row_pattern(t), (size_t) K * 2);
    cudaMemset(y, 0xff, (size_t) ldy * T * sizeof(float));   // NaN, so an unwritten row shows up as one
    gemm.bf16(x, w, y, T, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();

    const int reps = T <= 512 ? 50 : 10;
    for (int i = 0; i < 3; i++) gemm.bf16(x, w, y, T, N, K, ldy, 0.0f);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("  %-10s N=%lld K=%lld T=%lld: the launch failed\n", g.name, (long long) N, (long long) K,
                    (long long) T);
        cudaGetLastError();
        cudaFree(w); cudaFree(x); cudaFree(y);
        return;
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const auto host0 = std::chrono::steady_clock::now();
    cudaEventRecord(a, (cudaStream_t) 0);
    for (int i = 0; i < reps; i++) gemm.bf16(x, w, y, T, N, K, ldy, 0.0f);
    cudaEventRecord(b, (cudaStream_t) 0);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    const double us = ms * 1000.0 / reps;
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - host0).count() / reps;

    std::vector<float> solo(reps);
    for (int i = 0; i < reps; i++) {
        cudaEventRecord(a, (cudaStream_t) 0);
        gemm.bf16(x, w, y, T, N, K, ldy, 0.0f);
        cudaEventRecord(b, (cudaStream_t) 0);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        solo[i] = ms * 1000.0;
    }
    std::sort(solo.begin(), solo.end());
    const double solo_us = solo[reps / 2];
    const double slowest = std::max(us, std::max(host_us, solo_us));
    const double bytes = (double) K * N * 2 + (double) K * T * 2 + (double) N * T * 4;

    const int64_t probe_t[3] = {0, T / 2, T - 1}, probe_n[3] = {0, N / 2, N - 1};
    bool whole = true;
    float got = 0.0f;
    double want = 0.0;
    int64_t bad_t = 0, bad_n = 0;
    for (int i = 0; i < 3 && whole; i++)
        for (int j = 0; j < 3 && whole; j++) {
            const int64_t t = probe_t[i], n = probe_n[j];
            cudaMemcpy(&got, y + (size_t) t * ldy + n, sizeof got, cudaMemcpyDeviceToHost);
            want = (double) K * bf16_of_pattern(row_pattern(t)) * bf16_of_pattern(row_pattern(n));
            const double rel = std::fabs((double) got - want) / std::fabs(want);
            if (!(rel <= 1e-4)) { whole = false; bad_t = t; bad_n = n; }
        }
    char work[120];
    if (whole) std::snprintf(work, sizeof work, "whole product");
    else std::snprintf(work, sizeof work, "WORK MISMATCH at t=%lld n=%lld: got %.6g, want %.6g", (long long) bad_t,
                       (long long) bad_n, got, want);

    char skew[64] = "";
    if (slowest > us * 1.25)  // the batched loop measured less than the same launches do alone or from the host
        std::snprintf(skew, sizeof skew, "  TIMINGS DISAGREE %.1fx, rate is over the slowest", slowest / us);
    std::printf("  %-10s N=%lld K=%-5lld T=%-5lld batched %8.1f us  host %8.1f  solo %8.1f  %6.0f GB/s  %6.1f TFLOP/s  %s%s\n",
                g.name, (long long) N, (long long) K, (long long) T, us, host_us, solo_us, bytes / slowest / 1000.0,
                2.0 * N * K * T / slowest / 1e6, work, skew);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(w);
    cudaFree(x);
    cudaFree(y);
}

void run_geometry(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g) {
    const int64_t N = g.N, K = g.K, ldy = N;
    std::vector<uint16_t> weights((size_t) K * N), wide_x((size_t) K * WIDE);
    for (auto& v : weights) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());
    for (auto& v : wide_x) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());

    uint16_t* w = nullptr;
    uint16_t* x = nullptr;
    float* y = nullptr;
    cudaMalloc(&w, weights.size() * sizeof(uint16_t));
    cudaMalloc(&x, (size_t) K * WIDER * sizeof(uint16_t));
    cudaMalloc(&y, (size_t) ldy * WIDER * sizeof(float));
    cudaMemcpy(w, weights.data(), weights.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(x, wide_x.data(), wide_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cudaMemset(y, 0, (size_t) ldy * WIDE * sizeof(float));
    if (bf16) gemm.bf16(x, w, y, WIDE, N, K, ldy, 0.0f);
    else gemm.f16(x, w, y, WIDE, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();
    std::vector<float> wide_y((size_t) ldy * WIDE);
    cudaMemcpy(wide_y.data(), y, wide_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    uint64_t hash = 1469598103934665603ull;   // the wide product's bits, to compare two builds of a kernel
    for (float v : wide_y) { uint32_t u; std::memcpy(&u, &v, sizeof u); hash = (hash ^ u) * 1099511628211ull; }
    std::printf("  %-10s T=%lld product hash %016llx\n", g.name, (long long) WIDE, (unsigned long long) hash);
    for (int64_t rows : NARROW) check_width(gemm, bf16, g, rows, w, wide_x, wide_y, x, y);
    check_width(gemm, bf16, g, WIDER, w, wide_x, wide_y, x, y);

    cudaFree(w);
    cudaFree(x);
    cudaFree(y);
}

}  // namespace

int main(int argc, char** argv) {
    const bool timed = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }

    // hc_down joins the width list because cuBLAS holds no one algorithm for it at every width: it runs our thin kernel
    // with a fixed split of K, and this is the gate that says the split holds (measured breach before the split: values
    // differing at T=300 and T=700 only, ~98 % of them, worst 4e-4).
    const Geometry geometries[] = {
        {2560, 6144, "ssm_out"}, {2560, 2560, "attn_kv"}, {6144, 2560, "attn_gate"}, {640, 2560, "shared_ff"},
        {320, 10240, "hc_down_320"}, {256, 8192, "hc_down"}, {32, 2048, "gdn_gate"},   // the thin kernel's (N <= 256 / 320)
    };
    // The timing runs the model's shapes plus the HC down that has no pinned algorithm (320 x 10240) and a 256-row
    // shape at the same K, which the thin kernel takes in every build: the pair says where the thin threshold sits.
    const Geometry timed_geometries[] = {
        {2560, 6144, "ssm_out"}, {6144, 2560, "attn_gate"}, {640, 2560, "shared_ff"},
        {256, 10240, "thin_ref"}, {320, 10240, "hc_down"},
    };
    const int64_t widths[] = {1, 96, 300, 512, 2048, 4096};
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) {
        std::fprintf(stderr, "prefill width: %s\n", err.c_str());
        return 1;
    }
    if (timed) {
        cudaDeviceProp p{};
        int pageable = 0, clk = 0;
        if (cudaGetDeviceProperties(&p, 0) == cudaSuccess)
            cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0);
        cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);   // kHz, the clock the peak figures are quoted at
        std::printf("BF16 products on %s (%d SMs, L2 %.0f MiB, max SM clock %.2f GHz, pageable memory access %d)\n",
                    p.name, p.multiProcessorCount, p.l2CacheSize / 1048576.0, clk / 1e6, pageable);
        std::printf("%-32s %20s %13s %12s %9s %12s\n", "shape", "batched", "host", "solo", "GB/s", "TFLOP/s");
        for (const Geometry& g : timed_geometries)
            for (int64_t T : widths) time_geometry(gemm, g, T);
        return 0;
    }
    for (bool bf16 : {false, true}) {
        std::printf("%s products\n", bf16 ? "BF16" : "FP16");
        for (const Geometry& g : geometries) run_geometry(gemm, bf16, g);
    }
    if (failures) {
        std::printf("prefill width: %d batch(es) differ from the %lld-row run\n", failures, (long long) WIDE);
        return 1;
    }
    std::printf("prefill width: every row matches the %lld-row run bit for bit\n", (long long) WIDE);
    return 0;
}
