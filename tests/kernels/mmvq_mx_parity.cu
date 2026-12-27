// tests/kernels/mmvq_mx_parity.cu - the tensor-core products of MXFP8 (type 46) and BF16 (type 30) matrices, against
// exact references on the host (synthetic, at DeepSeek-V4.1's projection and head shapes; GPU, no model):
//
//   native_mmvq 46 / 30   every output against the double-precision sum of the exact weight values times the exact Q8_1
//                         values the GPU quantized (tolerance: fp32 accumulation, 2^-20 of the sum of magnitudes); every
//                         column of a T-column call bitwise equal to its single-column call, T from 1 to 40
//   prefill::mmq 46       MMQ's MXFP8 product (prefill/moe_mxfp8.hpp's GEMM) against the double-precision sum over the
//                         activation planes the GPU wrote, decoded (bound: one fp32 rounding per 128-value K step); quantize's row map; the clamped SwiGLU's planes
//                         against the SwiGLU of the rows, within E4M3's rounding
//
//     build/mmvq_mx_parity [--bench]    --bench: decode GB/s (one and eight columns) and prompt TFLOPS at the model's shapes
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace mmq = basalt::prefill::mmq;
using basalt::kernels::native_mmvq;
using basalt::kernels::native_quantize_q8_1;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_mx_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double bf16(uint16_t u) {
    const uint32_t b = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
double half_lo(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// A matrix of `rows` x `cols` in type 46 (block_mxfp8 rows) or 30 (BF16 rows), and its exact values.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    std::vector<double> v;   // [rows][cols]
};
Matrix make_matrix(int type, int rows, int cols, uint32_t seed) {
    Matrix m{type, rows, cols, {}, {}};
    std::mt19937 rng(seed);
    m.v.resize((size_t) rows * cols);
    if (type == 46) {
        const size_t rb = (size_t) cols / 128 * 132;
        m.bytes.resize(rb * rows);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* blk = m.bytes.data() + r * rb + (size_t) b * 132;
                for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 8);
                for (int k = 0; k < 128; ++k) {
                    uint8_t c = (uint8_t) rng();
                    if ((c & 0x7F) == 0x7F) c = 0x38;
                    blk[4 + k] = c;
                    m.v[(size_t) r * cols + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
                }
            }
    } else {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        m.bytes.resize((size_t) rows * cols * 2);
        for (size_t i = 0; i < (size_t) rows * cols; ++i) {
            float f = nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(m.bytes.data() + 2 * i, &b, 2);
            m.v[i] = bf16(b);
        }
    }
    return m;
}

// --------------------------------------------------------------------------- native_mmvq
__global__ void sweep_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint4 a{};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) *sink = 1;
}

// The time of one call with L2 cold (a 256 MiB buffer read before it: clean lines, none of the call's), the median of
// `reps`.
template <class F>
double cold_us(F&& call, cudaStream_t s, int reps = 15) {
    static void* flush = nullptr;
    const size_t fb = (size_t) 256 << 20;
    if (!flush) {
        ck(cudaMalloc(&flush, fb + 16), "malloc flush");
        ck(cudaMemset(flush, 1, fb + 16), "flush fill");
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps + 2; ++i) {
        sweep_kernel<<<1024, 256, 0, s>>>((const uint4*) flush, fb / 16, (unsigned*) ((char*) flush + fb));
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void native_case(const Matrix& m, int max_cols, bool bench) {
    const int n_in = m.cols, n_out = m.rows;
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(7 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qrow * max_cols);
    // the activations' exact values
    std::vector<double> xv((size_t) max_cols * n_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    const char* tn = m.type == 46 ? "MXFP8" : "BF16";
    // single columns: the references
    std::vector<std::vector<float>> single(max_cols);
    double worst = 0.0;
    for (int c = 0; c < max_cols; ++c) {
        native_mmvq(m.type, d_w, (const uint8_t*) d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        single[c] = host(d_y1, n_out);
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const double err = std::fabs((double) single[c][r] - sum) / std::max(mag, 1e-30);
            worst = std::max(worst, std::isfinite(single[c][r]) ? err : 1e9);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "%s [%d x %d] vs exact sums, %d columns (worst %.2e of |sum|)", tn, n_out, n_in,
                  max_cols, worst);
    check(worst < std::ldexp(1.0, -20), what);
    bool same = true;
    for (int T : {2, 3, 8, 9, 16, 17, 31, 33, 40}) {
        if (T > max_cols) continue;
        native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s);
        const std::vector<float> y = host(d_y, (size_t) n_out * T);
        for (int c = 0; c < T && same; ++c) same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
    }
    std::snprintf(what, sizeof what, "%s [%d x %d]: T-column calls bitwise equal to single-column calls", tn, n_out, n_in);
    check(same, what);
    if (bench) {
        const bool is_head = m.type == 30 && n_out == 129280 && n_in == 5120;
        const std::vector<int> widths = is_head ? std::vector<int>{1, 5, 8} : std::vector<int>{1, 8};
        for (int T : widths) {
            const double us = cold_us([&] { native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s); }, s);
            std::printf("  bench %-5s [%6d x %5d] T=%d  %8.1f us  %7.1f GB/s of weights (L2 cold)\n", tn, n_out, n_in, T,
                        us, (double) m.bytes.size() / (us * 1e3));
        }
    }
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- prefill::mmq 46
size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * cols + 15) & ~(size_t) 15; }

[[maybe_unused]] void mmq_case(int rows, int cols, int T, bool bench) {
    const Matrix m = make_matrix(46, rows, cols, 11 + rows);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * cols);
    for (float& f : x) f = nd(rng);
    std::vector<int32_t> ident(T), rev(T), bounds{0, T};
    for (int i = 0; i < T; ++i) ident[i] = i, rev[i] = T - 1 - i;
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    int32_t *d_ident = dev(ident), *d_rev = dev(rev), *d_bounds = dev(bounds);
    const size_t qb = mmq::q8_bytes(T, cols);
    void *d_q = nullptr, *d_q2 = nullptr;
    ck(cudaMalloc(&d_q, qb), "malloc q");
    ck(cudaMalloc(&d_q2, qb), "malloc q2");
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) T * rows), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    char what[160];
    check(mmq::supported(46) && mmq::fits(46, rows) && qb >= basalt::prefill::mxfp8::act_bytes(T, cols),
          "mmq: MXFP8 supported, fits, q8 buffers hold its planes");
    mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
    mmq::quantize(d_x, d_rev, d_q2, 46, cols, cols, T, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> act = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    const std::vector<uint8_t> act2 = host((const uint8_t*) d_q2, basalt::prefill::mxfp8::act_bytes(T, cols));
    const uint8_t* sc = act.data() + scale_off(T, cols);
    const uint8_t* sc2 = act2.data() + scale_off(T, cols);
    bool mapped = true;
    for (int r = 0; r < T && mapped; ++r)
        mapped = std::memcmp(act2.data() + (size_t) r * cols, act.data() + (size_t) rev[r] * cols, cols) == 0 &&
                 std::memcmp(sc2 + (size_t) r * (cols / 32), sc + (size_t) rev[r] * (cols / 32), cols / 32) == 0;
    check(mapped, "mmq quantize: row r of the planes is row ids[r] of x");
    mmq::Context ctx;
    mmq::Product p;
    p.w = d_w;
    p.type = 46;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = m.bytes.size();
    p.n = 1;
    p.xq = d_q;
    p.bounds = d_bounds;
    p.ids = d_ident;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = d_y;
    p.ld_dst = rows;
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "run");
    const std::vector<float> y = host(d_y, (size_t) T * rows);
    double worst = 0.0;
    for (int t = 0; t < T; t += std::max(1, T / 37))
        for (int r = 0; r < rows; r += 7) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double a = e4m3(act[(size_t) t * cols + k]) * ue8m0(sc[(size_t) t * (cols / 32) + k / 32]);
                const double pr = m.v[(size_t) r * cols + k] * a;
                sum += pr;
                mag += std::fabs(pr);
            }
            const double v = y[(size_t) t * rows + r];
            worst = std::max(worst, std::isfinite(v) ? std::fabs(v - sum) / std::max(mag, 1e-30) : 1e9);
        }
    // fp32 accumulation once per 128-value K step of the GEMM: cols / 128 roundings of at most 2^-24 of the running sum
    const double tol = (cols / 128 + 1) * std::ldexp(1.0, -23);
    std::snprintf(what, sizeof what, "mmq MXFP8 [%d x %d] x %d rows vs exact sums over its planes (worst %.2e, bound %.1e)",
                  rows, cols, T, worst, tol);
    check(worst < tol, what);
    // the clamped SwiGLU's planes: gate/up [T][2 cols] -> h [T][cols]
    std::vector<float> gu((size_t) T * 2 * cols);
    for (float& f : gu) f = 4.0f * nd(rng);
    float* d_gu = dev(gu);
    const float limit = 10.0f;
    mmq::swiglu_clamped_quantize(d_gu, nullptr, d_q, 46, T, cols, limit, s);
    ck(cudaStreamSynchronize(s), "swiglu");
    const std::vector<uint8_t> hs = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    double hw = 0.0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < cols; ++k) {
            const double g = std::min<double>(gu[(size_t) t * 2 * cols + k], limit);
            const double u = std::clamp<double>(gu[(size_t) t * 2 * cols + cols + k], -limit, limit);
            const double h = g / (1.0 + std::exp(-g)) * u;
            const double sb = ue8m0(hs[scale_off(T, cols) + (size_t) t * (cols / 32) + k / 32]);
            const double got = e4m3(hs[(size_t) t * cols + k]) * sb;
            hw = std::max(hw, std::fabs(got - h) / (std::fabs(h) * 0.0625 + sb * std::ldexp(1.0, -9) + 1e-30));
        }
    std::snprintf(what, sizeof what, "mmq MXFP8 clamped SwiGLU planes within E4M3 rounding of h (worst %.2f of it)", hw);
    check(hw <= 1.0001, what);
    if (bench) {
        mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
        const double sec = 1e-6 * cold_us([&] { ctx.run(p, s); }, s, 9);
        std::printf("  bench mmq MXFP8 [%6d x %5d] x %5d rows  %8.1f us  %6.1f TFLOPS\n", rows, cols, T, sec * 1e6,
                    2.0 * T * rows * cols / sec / 1e12);
    }
    cudaFree(d_gu);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_ident);
    cudaFree(d_rev);
    cudaFree(d_bounds);
    cudaFree(d_q);
    cudaFree(d_q2);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mmvq_mx_parity: no GPU\n");
        return 77;
    }
    std::printf("native_mmvq MXFP8 / BF16 (tensor cores, Q8_1 activations)\n");
    // DeepSeek-V4.1's projections: q_a [1280 x 5120], kv [512 x 5120], q_b [32768 x 1280], o_b [5120 x 8192]
    native_case(make_matrix(46, 1280, 5120, 1), 40, bench);
    native_case(make_matrix(46, 512, 5120, 2), 9, bench);
    native_case(make_matrix(46, 4096, 1280, 3), 17, bench);
    native_case(make_matrix(30, 1024, 5120, 4), 33, bench);
    // Non-256-multiple n_in (nb % 8 != 0) exercises the cp.async.cg tail guard; +8B offset tests the fallback path.
    native_case(make_matrix(30, 64, 160, 8), 16, false);
    native_case(make_matrix(30, 64, 320, 9), 16, false);
    {
        const Matrix m = make_matrix(30, 64, 320, 10);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int T = 8;
        std::vector<float> x((size_t) T * m.cols);
        for (float& f : x) f = nd(rng);
        uint8_t* d_w16 = dev(m.bytes);
        uint8_t* d_w8 = nullptr;
        ck(cudaMalloc(&d_w8, m.bytes.size() + 8), "malloc aligned fallback");
        ck(cudaMemcpy(d_w8 + 8, m.bytes.data(), m.bytes.size(), cudaMemcpyHostToDevice), "upload 8B");
        float* d_x = dev(x);
        void* d_q = nullptr;
        ck(cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(m.cols, T)), "malloc q fallback");
        float *d_y16 = nullptr, *d_y8 = nullptr;
        ck(cudaMalloc(&d_y16, sizeof(float) * (size_t) m.rows * T), "malloc y16");
        ck(cudaMalloc(&d_y8, sizeof(float) * (size_t) m.rows * T), "malloc y8");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream fallback");
        native_quantize_q8_1(d_x, d_q, m.cols, T, s);
        native_mmvq(30, d_w16, d_q, d_y16, m.cols, m.rows, T, s);
        native_mmvq(30, d_w8 + 8, d_q, d_y8, m.cols, m.rows, T, s);
        const std::vector<float> y16 = host(d_y16, (size_t) m.rows * T);
        const std::vector<float> y8 = host(d_y8, (size_t) m.rows * T);
        check(std::memcmp(y16.data(), y8.data(), y16.size() * 4) == 0,
              "BF16 [64 x 320]: 16B cp.async path bitwise equal to 8B fallback");
        cudaFree(d_w16);
        cudaFree(d_w8);
        cudaFree(d_x);
        cudaFree(d_q);
        cudaFree(d_y16);
        cudaFree(d_y8);
        cudaStreamDestroy(s);
    }
    {
        const Matrix m = make_matrix(30, 64, 5120, 11);
        std::mt19937 rng(43);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int T = 8;
        std::vector<float> x((size_t) T * m.cols);
        for (float& f : x) f = nd(rng);
        uint8_t* d_w16 = dev(m.bytes);
        uint8_t* d_w8 = nullptr;
        ck(cudaMalloc(&d_w8, m.bytes.size() + 8), "malloc aligned fallback 5120");
        ck(cudaMemcpy(d_w8 + 8, m.bytes.data(), m.bytes.size(), cudaMemcpyHostToDevice), "upload 8B 5120");
        float* d_x = dev(x);
        void* d_q = nullptr;
        ck(cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(m.cols, T)), "malloc q fallback 5120");
        float *d_y16 = nullptr, *d_y8 = nullptr;
        ck(cudaMalloc(&d_y16, sizeof(float) * (size_t) m.rows * T), "malloc y16 5120");
        ck(cudaMalloc(&d_y8, sizeof(float) * (size_t) m.rows * T), "malloc y8 5120");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream fallback 5120");
        native_quantize_q8_1(d_x, d_q, m.cols, T, s);
        bool same = true;
        for (int nc : {1, 5, 8}) {
            native_mmvq(30, d_w16, d_q, d_y16, m.cols, m.rows, nc, s);
            native_mmvq(30, d_w8 + 8, d_q, d_y8, m.cols, m.rows, nc, s);
            const std::vector<float> y16 = host(d_y16, (size_t) m.rows * nc);
            const std::vector<float> y8 = host(d_y8, (size_t) m.rows * nc);
            same = same && std::memcmp(y16.data(), y8.data(), y16.size() * 4) == 0;
        }
        check(same, "BF16 [64 x 5120]: 16B cp.async path bitwise equal to 8B fallback (T=1,5,8)");
        cudaFree(d_w16);
        cudaFree(d_w8);
        cudaFree(d_x);
        cudaFree(d_q);
        cudaFree(d_y16);
        cudaFree(d_y8);
        cudaStreamDestroy(s);
    }
    if (bench) {
        native_case(make_matrix(46, 32768, 1280, 5), 1, true);
        native_case(make_matrix(46, 5120, 8192, 6), 1, true);
        native_case(make_matrix(46, 2304, 5120, 12), 1, true);   // shared expert gate/up
        native_case(make_matrix(46, 5120, 2304, 13), 1, true);   // shared expert down
        native_case(make_matrix(46, 25600, 2048, 14), 1, true);  // engram_kv
        native_case(make_matrix(30, 129280, 5120, 7), 1, true);  // the output head
    }
    // Odd-128 / 256 / 512 MXFP8 alignment & path tests (4blk cp.async.cg vs 2blk cp.async.ca vs fallback)
    native_case(make_matrix(46, 64, 128, 15), 16, false);
    native_case(make_matrix(46, 64, 256, 16), 16, false);
    native_case(make_matrix(46, 64, 384, 17), 16, false);
    native_case(make_matrix(46, 64, 512, 18), 16, false);
    for (int cols_test : {512, 5120}) {
        const Matrix m = make_matrix(46, 64, cols_test, 20 + cols_test);
        std::mt19937 rng(60 + cols_test);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int T = 8;
        std::vector<float> x((size_t) T * m.cols);
        for (float& f : x) f = nd(rng);
        uint8_t* d_w16 = dev(m.bytes);
        uint8_t* d_w8 = nullptr;
        ck(cudaMalloc(&d_w8, m.bytes.size() + 8), "malloc mx 8B");
        ck(cudaMemcpy(d_w8 + 8, m.bytes.data(), m.bytes.size(), cudaMemcpyHostToDevice), "upload mx 8B");
        float* d_x = dev(x);
        void* d_q = nullptr;
        ck(cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(m.cols, T)), "malloc q mx");
        float *d_y16 = nullptr, *d_y8 = nullptr;
        ck(cudaMalloc(&d_y16, sizeof(float) * (size_t) m.rows * T), "malloc y16 mx");
        ck(cudaMalloc(&d_y8, sizeof(float) * (size_t) m.rows * T), "malloc y8 mx");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream mx");
        native_quantize_q8_1(d_x, d_q, m.cols, T, s);
        bool same = true;
        for (int nc : {1, 3, 8}) {
            native_mmvq(46, d_w16, d_q, d_y16, m.cols, m.rows, nc, s);
            native_mmvq(46, d_w8 + 8, d_q, d_y8, m.cols, m.rows, nc, s);
            const std::vector<float> y16 = host(d_y16, (size_t) m.rows * nc);
            const std::vector<float> y8 = host(d_y8, (size_t) m.rows * nc);
            same = same && std::memcmp(y16.data(), y8.data(), y16.size() * 4) == 0;
        }
        char label[128];
        std::snprintf(label, sizeof label, "MXFP8 [64 x %d]: 4blk cp.async.cg == 2blk cp.async.ca (T=1,3,8)", cols_test);
        check(same, label);
        cudaFree(d_w16);
        cudaFree(d_w8);
        cudaFree(d_x);
        cudaFree(d_q);
        cudaFree(d_y16);
        cudaFree(d_y8);
        cudaStreamDestroy(s);
    }
    // Paired MXFP8 (shared expert gate + up) bitwise equality + bench
    {
        const Matrix m0 = make_matrix(46, 2304, 5120, 31);
        const Matrix m1 = make_matrix(46, 2304, 5120, 32);
        std::mt19937 rng(71);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int Tmax = 9;
        std::vector<float> x((size_t) Tmax * m0.cols);
        for (float& f : x) f = nd(rng);
        uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
        float* d_x = dev(x);
        void* d_q = nullptr;
        ck(cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(m0.cols, Tmax)), "malloc q pair");
        float *d_y0a = nullptr, *d_y1a = nullptr, *d_y0b = nullptr, *d_y1b = nullptr;
        const size_t yb = sizeof(float) * (size_t) m0.rows * Tmax;
        ck(cudaMalloc(&d_y0a, yb), "y0a"); ck(cudaMalloc(&d_y1a, yb), "y1a");
        ck(cudaMalloc(&d_y0b, yb), "y0b"); ck(cudaMalloc(&d_y1b, yb), "y1b");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream pair");
        native_quantize_q8_1(d_x, d_q, m0.cols, Tmax, s);
        bool same = true;
        for (int nc : {1, 3, 8, 9}) {
            native_mmvq(46, d_w0, d_q, d_y0a, m0.cols, m0.rows, nc, s);
            native_mmvq(46, d_w1, d_q, d_y1a, m1.cols, m1.rows, nc, s);
            basalt::kernels::native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0b, d_y1b, m0.cols, m0.rows, nc, s);
            const size_t n = (size_t) m0.rows * nc;
            const auto y0a = host(d_y0a, n), y1a = host(d_y1a, n), y0b = host(d_y0b, n), y1b = host(d_y1b, n);
            same = same && std::memcmp(y0a.data(), y0b.data(), n * 4) == 0 &&
                   std::memcmp(y1a.data(), y1b.data(), n * 4) == 0;
        }
        check(same, "MXFP8 pair [2304 x 5120] x2 bitwise equal to two native_mmvq (T=1,3,8,9)");
        if (bench) {
            const double bytes2 = (double) (m0.bytes.size() + m1.bytes.size());
            for (int nc : {1, 3, 8}) {
                const double us_sep = cold_us([&] {
                    native_mmvq(46, d_w0, d_q, d_y0a, m0.cols, m0.rows, nc, s);
                    native_mmvq(46, d_w1, d_q, d_y1a, m1.cols, m1.rows, nc, s);
                }, s);
                const double us_pair = cold_us([&] {
                    basalt::kernels::native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0b, d_y1b, m0.cols, m0.rows, nc, s);
                }, s);
                std::printf("  bench MXFP8 pair [2304 x 5120] x2 T=%d  sep %6.1f us (%5.1f GB/s)  pair %6.1f us (%5.1f GB/s)\n",
                            nc, us_sep, bytes2 / (us_sep * 1e3), us_pair, bytes2 / (us_pair * 1e3));
            }
        }
        cudaFree(d_w0); cudaFree(d_w1); cudaFree(d_x); cudaFree(d_q);
        cudaFree(d_y0a); cudaFree(d_y1a); cudaFree(d_y0b); cudaFree(d_y1b);
        cudaStreamDestroy(s);
    }
    // Fused swiglu_clamped_quantize_q8_1 bitwise check (incl. beyond +-limit, large finite, zero block)
    {
        const int64_t n = 2304 * 8;
        std::mt19937 rng(88);
        std::normal_distribution<float> nd(0.0f, 8.0f);
        std::vector<float> hg((size_t) n), hu((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            hg[(size_t) i] = nd(rng);
            hu[(size_t) i] = nd(rng);
        }
        // Block 0: all zeros; Block 1: values exceeding +-limit; Block 2: large finite forcing scale clamp.
        std::fill(hg.begin(), hg.begin() + 32, 0.0f);
        std::fill(hu.begin(), hu.begin() + 32, 0.0f);
        for (int i = 32; i < 64; ++i) { hg[i] = (i & 1) ? 25.0f : -25.0f; hu[i] = (i & 2) ? 30.0f : -30.0f; }
        for (int i = 64; i < 96; ++i) { hg[i] = 1e6f; hu[i] = 1e6f; }
        float *dg = dev(hg), *du = dev(hu), *dh = nullptr;
        ck(cudaMalloc(&dh, (size_t) n * sizeof(float)), "malloc dh");
        const size_t qb = basalt::kernels::native_q8_1_bytes((int) n, 1);
        void *dq_ref = nullptr, *dq_fused = nullptr;
        ck(cudaMalloc(&dq_ref, qb), "malloc dq_ref");
        ck(cudaMalloc(&dq_fused, qb), "malloc dq_fused");
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream swiglu");
        const float limit = 10.0f;
        basalt::kernels::swiglu_clamped(dg, du, limit, dh, 1, n, n, s);
        native_quantize_q8_1(dh, dq_ref, (int) n, 1, s);
        basalt::kernels::swiglu_clamped_quantize_q8_1(dg, du, limit, dq_fused, n, s);
        const auto h_ref = host((const uint8_t*) dq_ref, qb);
        const auto h_fused = host((const uint8_t*) dq_fused, qb);
        check(std::memcmp(h_ref.data(), h_fused.data(), qb) == 0,
              "swiglu_clamped_quantize_q8_1 bitwise equal to swiglu_clamped + quantize_q8_1");
        cudaFree(dg); cudaFree(du); cudaFree(dh); cudaFree(dq_ref); cudaFree(dq_fused);
        cudaStreamDestroy(s);
    }
#if BASALT_CUDA_CC >= 120
    std::printf("prefill::mmq MXFP8 (FP8 block-scaled tensor cores, MXFP8 activations)\n");
    mmq_case(1280, 5120, 300, false);
    mmq_case(512, 2304, 77, false);
    if (bench) {
        mmq_case(1280, 5120, 4096, true);
        mmq_case(5120, 8192, 4096, true);
        mmq_case(32768, 1280, 4096, true);
    }
#endif
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
