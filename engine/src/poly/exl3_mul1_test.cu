// src/poly/exl3_mul1_test.cu - EXL3 mul1: the CPU scalar definition, the AVX2 kernel and the CUDA kernels against
// each other and against exl3_mul1_ref.py (numpy, transcribed from exllamav3), on Qwen4-35B-A3B expert shapes.
//
//   exl3_mul1_test                         self-contained: random tensors, fp64 reference from the scalar definition
//   exl3_mul1_test --golden F [...]        + golden files from `exl3_mul1_ref.py golden` / `... real`
//   exl3_mul1_test --model ST --key K --model-golden F   + a linear read through the safetensors loader (real quant)
//   exl3_mul1_test --bench [--threads N]   + throughput: CPU AVX2 and GPU GEMV in GB/s of trellis, GPU GEMM in TFLOP/s,
//                                          and the engine's whole CPU layer (exl3::cpu_experts) at 1, 2 and 4 tokens
//
// Dequantized weights must agree bit for bit (CPU scalar, AVX2, GPU, Python); the AVX2 product must equal the scalar
// product bit for bit (same summation order); products against the fp64 reference to 2e-5 of the largest output (fp32
// sums), and the tensor-core GEMM to 4e-3 (fp16 activations).  Exit 0 pass, 1 fail, 77 = no card (CPU checks passed).
#include "exl3_mul1.hpp"
#include "cpu_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace strata::poly;
using namespace strata::poly::exl3;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                     \
            std::printf("\n");                            \
            ++g_fail;                                     \
        }                                                 \
    } while (0)

#define CU(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (cudaError_t) (x);                                                \
        if (e_ != cudaSuccess) {                                                           \
            std::printf("  CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct Case {
    std::string name;
    int k = 0, n = 0, k2 = 0, m = 0;
    std::vector<uint16_t> trellis, suh, svh;
    std::vector<float> x;
    std::vector<uint16_t> w_ref;   // fp16 bits [k, n]; empty = derive from the scalar definition
    std::vector<double> y_ref;     // [m, n]
    Mul1Matrix mat() const { return {trellis.data(), suh.data(), svh.data(), k, n, k2}; }
};

void had128_d(double* v, int len) {
    for (int b = 0; b < len; b += 128) {
        double* p = v + b;
        for (int width = 1; width < 128; width *= 2)
            for (int base = 0; base < 128; base += 2 * width)
                for (int i = 0; i < width; ++i) {
                    const double a = p[base + i], c = p[base + width + i];
                    p[base + i] = a + c;
                    p[base + width + i] = a - c;
                }
        for (int i = 0; i < 128; ++i) p[i] *= 1.0 / std::sqrt(128.0);
    }
}

/// fp64 forward from fp16 weights: the reference for random cases.
std::vector<double> forward_d(const Case& c, const std::vector<float>& w) {
    std::vector<double> y((size_t) c.m * c.n, 0.0), xh((size_t) c.k), yi((size_t) c.n);
    for (int t = 0; t < c.m; ++t) {
        for (int i = 0; i < c.k; ++i) xh[(size_t) i] = (double) c.x[(size_t) t * c.k + i] * half_to_float(c.suh[(size_t) i]);
        had128_d(xh.data(), c.k);
        std::fill(yi.begin(), yi.end(), 0.0);
        for (int i = 0; i < c.k; ++i) {
            const double xv = xh[(size_t) i];
            const float* row = &w[(size_t) i * c.n];
            for (int j = 0; j < c.n; ++j) yi[(size_t) j] += xv * row[j];
        }
        had128_d(yi.data(), c.n);
        for (int j = 0; j < c.n; ++j) y[(size_t) t * c.n + j] = yi[(size_t) j] * half_to_float(c.svh[(size_t) j]);
    }
    return y;
}

Case random_case(const char* name, int k, int n, int k2, int m, uint32_t seed) {
    Case c;
    c.name = name;
    c.k = k, c.n = n, c.k2 = k2, c.m = m;
    std::mt19937 rng(seed);
    c.trellis.resize(trellis_u16(k, n, k2));
    for (auto& v : c.trellis) v = (uint16_t) rng();
    std::uniform_real_distribution<float> mag(0.01f, 0.05f), mag2(0.5f, 2.f);
    std::normal_distribution<float> nd;
    c.suh.resize((size_t) k);
    c.svh.resize((size_t) n);
    for (auto& v : c.suh) v = float_to_half((rng() & 1 ? -1.f : 1.f) * mag(rng));
    for (auto& v : c.svh) v = float_to_half((rng() & 1 ? -1.f : 1.f) * mag2(rng));
    c.x.resize((size_t) m * k);
    for (auto& v : c.x) v = nd(rng);
    return c;
}

bool read_golden(const std::string& path, Case& c) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    int32_t h[5];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "EXL3GOLD", 8) == 0 && std::fread(h, 4, 5, f) == 5;
    if (ok) {
        c.name = path;
        c.k = h[0], c.n = h[1], c.k2 = h[2], c.m = h[3];
        c.trellis.resize(trellis_u16(c.k, c.n, c.k2));
        c.suh.resize((size_t) c.k);
        c.svh.resize((size_t) c.n);
        c.x.resize((size_t) c.m * c.k);
        c.w_ref.resize((size_t) c.k * c.n);
        c.y_ref.resize((size_t) c.m * c.n);
        auto rd = [&](void* p, size_t sz, size_t cnt) { return std::fread(p, sz, cnt, f) == cnt; };
        ok = rd(c.trellis.data(), 2, c.trellis.size()) && rd(c.suh.data(), 2, c.suh.size()) &&
             rd(c.svh.data(), 2, c.svh.size()) && rd(c.x.data(), 4, c.x.size()) &&
             rd(c.w_ref.data(), 2, c.w_ref.size()) && rd(c.y_ref.data(), 8, c.y_ref.size());
    }
    std::fclose(f);
    return ok;
}

/// Largest |a - ref| over the largest |ref|.
double err_rel_max(const float* a, const double* ref, size_t len) {
    double d = 0, mx = 0;
    for (size_t i = 0; i < len; ++i) {
        d = std::max(d, std::fabs((double) a[i] - ref[i]));
        mx = std::max(mx, std::fabs(ref[i]));
    }
    return mx > 0 ? d / mx : d;
}

double cosine(const float* a, const double* ref, size_t len) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < len; ++i) {
        ab += a[i] * ref[i];
        aa += (double) a[i] * a[i];
        bb += ref[i] * ref[i];
    }
    return ab / std::sqrt(aa * bb);
}

/// Device copies of one case's tensors and a one-entry batch.
struct DevCase {
    uint16_t *tr = nullptr, *suh = nullptr, *svh = nullptr;
    Mul1Matrix mat;   // device pointers
    float *x = nullptr, *y = nullptr;
    void* scratch = nullptr;
    explicit DevCase(const Case& c) {
        CU(cudaMalloc(&tr, c.trellis.size() * 2));
        CU(cudaMalloc(&suh, c.suh.size() * 2));
        CU(cudaMalloc(&svh, c.svh.size() * 2));
        CU(cudaMemcpy(tr, c.trellis.data(), c.trellis.size() * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(suh, c.suh.data(), c.suh.size() * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(svh, c.svh.data(), c.svh.size() * 2, cudaMemcpyHostToDevice));
        mat = {tr, suh, svh, c.k, c.n, c.k2};
        CU(cudaMalloc(&x, c.x.size() * 4));
        CU(cudaMemcpy(x, c.x.data(), c.x.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&y, (size_t) c.m * c.n * 4));
        CU(cudaMalloc(&scratch, gpu_scratch_bytes(c.k, c.n, std::max(c.m, 9), 1) + gpu_scratch_bytes(c.k, c.n, 8, 1)));
    }
    ~DevCase() {
        for (void* p : {(void*) tr, (void*) suh, (void*) svh, (void*) x, (void*) y, scratch})
            cudaFree(p);
    }
    std::vector<float> run(const Case& c, int m, int force) {
        const float* xs[1] = {x};
        float* ys[1] = {y};
        CU(gpu_gemm(&mat, xs, ys, 1, c.k, c.n, c.k2, m, scratch, nullptr, force));
        CU(cudaDeviceSynchronize());
        std::vector<float> out((size_t) m * c.n);
        CU(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
        return out;
    }
};

void check_case(Case& c, bool gpu, Workers* workers) {
    std::printf("%s: k=%d n=%d bits=%.1f m=%d\n", c.name.c_str(), c.k, c.n, c.k2 / 2.0, c.m);
    const size_t kn = (size_t) c.k * c.n;
    std::vector<float> w(kn);
    dequant_inner(c.mat(), w.data());
    if (!c.w_ref.empty()) {
        size_t bad = 0;
        for (size_t i = 0; i < kn; ++i) bad += float_to_half(w[i]) != c.w_ref[i];
        CHECK(bad == 0, "CPU dequant vs Python: %zu of %zu weights differ", bad, kn);
        if (!bad) std::printf("  dequant CPU == Python: %zu weights bit-exact\n", kn);
    }
    if (c.y_ref.empty()) c.y_ref = forward_d(c, w);

    std::vector<float> ys((size_t) c.m * c.n), ya((size_t) c.m * c.n);
    gemm_cpu(c.mat(), c.x.data(), ys.data(), c.m, workers, CpuKernel::Scalar);
    const double es = err_rel_max(ys.data(), c.y_ref.data(), ys.size());
    CHECK(es < 2e-5, "CPU scalar product err %.3g", es);
    if (cpu_has_avx2()) {
        gemm_cpu(c.mat(), c.x.data(), ya.data(), c.m, workers, CpuKernel::Exact);
        CHECK(std::memcmp(ya.data(), ys.data(), ya.size() * 4) == 0, "AVX2 product differs from scalar");
        std::vector<float> y1((size_t) c.n);
        gemm_cpu(c.mat(), c.x.data(), y1.data(), 1, workers, CpuKernel::Exact);
        CHECK(std::memcmp(y1.data(), ya.data(), y1.size() * 4) == 0, "AVX2 1-token product differs from its row in the batch");
        std::printf("  CPU: scalar err %.2e, AVX2 == scalar bit-exact (m=1 and m=%d)\n", es, c.m);
        // Int16: int16 activations per 128-block and the affine codebook; its m=1 kernel against its batch one
        std::vector<float> yi((size_t) c.m * c.n), yi1((size_t) c.n);
        gemm_cpu(c.mat(), c.x.data(), yi.data(), c.m, workers, CpuKernel::Int16);
        gemm_cpu(c.mat(), c.x.data(), yi1.data(), 1, workers, CpuKernel::Int16);
        const double ei = err_rel_max(yi.data(), c.y_ref.data(), yi.size()), ci = cosine(yi.data(), c.y_ref.data(), yi.size());
        const double ei1 = err_rel_max(yi1.data(), c.y_ref.data(), yi1.size());
        CHECK(ei < 2e-3 && ci > 0.99999, "CPU Int16 err %.3g cos %.8f", ei, ci);
        CHECK(ei1 < 2e-3, "CPU Int16 m=1 err %.3g", ei1);
        std::printf("  CPU Int16: max err %.2e of max |y|, cos %.8f (m=%d); m=1 kernel err %.2e\n", ei, ci, c.m, ei1);
    }
    if (!gpu) return;

    DevCase d(c);
    std::vector<uint16_t> wg(kn);
    uint16_t* dw = nullptr;
    CU(cudaMalloc(&dw, kn * 2));
    CU(gpu_dequant_inner(d.tr, c.k, c.n, c.k2, dw, nullptr));
    CU(cudaMemcpy(wg.data(), dw, kn * 2, cudaMemcpyDeviceToHost));
    cudaFree(dw);
    size_t bad = 0;
    for (size_t i = 0; i < kn; ++i) bad += wg[i] != float_to_half(w[i]);
    CHECK(bad == 0, "GPU dequant vs CPU: %zu of %zu weights differ", bad, kn);

    const std::vector<float> g1 = d.run(c, 1, 1);
    const double e1 = err_rel_max(g1.data(), c.y_ref.data(), g1.size());
    CHECK(e1 < 2e-5, "GPU GEMV m=1 err %.3g", e1);
    double em = 0;
    if (c.m <= 8) {
        const std::vector<float> gm = d.run(c, c.m, 1), gm2 = d.run(c, c.m, 1);
        em = err_rel_max(gm.data(), c.y_ref.data(), gm.size());
        CHECK(em < 2e-5, "GPU GEMV m=%d err %.3g", c.m, em);
        CHECK(std::memcmp(gm.data(), gm2.data(), gm.size() * 4) == 0, "GPU GEMV not deterministic");
    }
    const std::vector<float> gg = d.run(c, c.m, 2);
    const double eg = err_rel_max(gg.data(), c.y_ref.data(), gg.size());
    CHECK(eg < 4e-3, "GPU GEMM m=%d err %.3g", c.m, eg);
    std::printf("  GPU: dequant == CPU (%zu bad), GEMV m=1 err %.2e, m=%d err %.2e, GEMM err %.2e\n", bad, e1, c.m, em, eg);
}

/// Every state the GPU decodes as the CPU does: 4M random states of an 8-bit tensor cover all 65536.
void check_codebook(bool gpu) {
    Case c = random_case("codebook", 2048, 2048, 16, 1, 7);
    std::vector<float> w((size_t) c.k * c.n);
    dequant_inner(c.mat(), w.data());
    std::vector<char> seen(65536, 0);
    for (int kt = 0; kt < c.k / 16; ++kt)
        for (int nt = 0; nt < c.n / 16; ++nt)
            for (int t = 0; t < 256; ++t)
                seen[tile_state(c.trellis.data() + ((size_t) kt * (c.n / 16) + nt) * tile_u16(16), 16, t)] = 1;
    int cover = 0;
    for (char s : seen) cover += s;
    // Spot values against exllamav3's constants: state 0 -> bytesum 0 -> fma(1024, 0x1eee, 0xc931)
    CHECK(decode_half(0) == float_to_half(std::fma(1024.f, half_to_float(0x1eee), half_to_float(0xc931))), "state 0");
    std::printf("codebook: %d of 65536 states exercised\n", cover);
    if (!gpu) return;
    DevCase d(c);
    uint16_t* dw = nullptr;
    const size_t kn = (size_t) c.k * c.n;
    CU(cudaMalloc(&dw, kn * 2));
    CU(gpu_dequant_inner(d.tr, c.k, c.n, 16, dw, nullptr));
    std::vector<uint16_t> wg(kn);
    CU(cudaMemcpy(wg.data(), dw, kn * 2, cudaMemcpyDeviceToHost));
    cudaFree(dw);
    size_t bad = 0;
    for (size_t i = 0; i < kn; ++i) bad += wg[i] != float_to_half(w[i]);
    CHECK(bad == 0, "codebook GPU vs CPU: %zu differ", bad);
    std::printf("  GPU decode == CPU decode on all %zu weights\n", kn);
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bench(bool gpu, int threads) {
    // Qwen4-35B-A3B: experts 2048 -> 512 (gate, up) and 512 -> 2048 (down), 8 a token
    for (int k2 : {8, 12}) {
        const int E = 96;   // distinct experts cycled: 96 x 3 matrices past the 64 MB L3 at 4 bits
        std::vector<Case> gu, dn;
        for (int e = 0; e < E; ++e) {
            gu.push_back(random_case("gu", 2048, 512, k2, 1, 1000 + e));
            gu.push_back(random_case("gu", 2048, 512, k2, 1, 5000 + e));
            dn.push_back(random_case("dn", 512, 2048, k2, 1, 9000 + e));
        }
        const double mat_bytes = (double) trellis_u16(2048, 512, k2) * 2;
        std::vector<float> xin(2048), hin(512);
        std::mt19937 rng(5);
        std::normal_distribution<float> nd;
        for (auto& v : xin) v = nd(rng);
        for (auto& v : hin) v = nd(rng);
        std::vector<std::vector<float>> out(16, std::vector<float>(2048));
        for (int th : {threads, 1})
        for (CpuKernel kern : {CpuKernel::Exact, CpuKernel::Int16}) {
        Workers workers(th);
        int reps = 0;
        double t0 = now_s(), t1 = t0;
        while (t1 - t0 < 2.0) {
            const int base = (reps * 8) % E;
            Mul1Matrix gm[16], dm[8];
            const float* gx[16];
            const float* dx[8];
            float* gy[16];
            float* dy[8];
            for (int j = 0; j < 8; ++j) {
                const int e = (base + j) % E;
                gm[2 * j] = gu[(size_t) 2 * e].mat();
                gm[2 * j + 1] = gu[(size_t) 2 * e + 1].mat();
                dm[j] = dn[(size_t) e].mat();
                gx[2 * j] = gx[2 * j + 1] = xin.data();
                gy[2 * j] = out[(size_t) 2 * j].data();
                gy[2 * j + 1] = out[(size_t) 2 * j + 1].data();
                dx[j] = hin.data();
                dy[j] = out[(size_t) j].data();
            }
            gemm_cpu_batch(gm, gx, gy, 16, 1, &workers, kern);
            gemm_cpu_batch(dm, dx, dy, 8, 1, &workers, kern);
            ++reps;
            t1 = now_s();
        }
        const double per = (t1 - t0) / reps;
        std::printf("bench CPU AVX2 %s %.0f-bit, %d threads: one token's 8 experts (24 matrices, %.1f MB) in %.1f us = "
                    "%.1f GB/s\n", kern == CpuKernel::Int16 ? "Int16" : "Exact", k2 / 2.0, workers.threads(),
                    24 * mat_bytes / 1e6, per * 1e6, 24 * mat_bytes / per / 1e9);
        }

        if (!gpu) continue;
        // GPU: all 288 matrices resident, a token's 8 gate+up as one batch and its 8 downs as another
        std::vector<DevCase*> dg, dd;
        for (auto& c : gu) dg.push_back(new DevCase(c));
        for (auto& c : dn) dd.push_back(new DevCase(c));
        const int sets = E / 8;
        std::vector<Mul1Matrix> hm(24 * (size_t) sets);
        std::vector<float*> hp(48 * (size_t) sets);
        float *dx, *dy;
        const int MM = 512;
        CU(cudaMalloc(&dx, sizeof(float) * MM * 2048 * 16));
        CU(cudaMalloc(&dy, sizeof(float) * MM * 2048 * 16));
        CU(cudaMemset(dx, 0, sizeof(float) * MM * 2048 * 16));
        for (int s = 0; s < sets; ++s)
            for (int j = 0; j < 8; ++j) {
                const int e = s * 8 + j;
                for (int h = 0; h < 2; ++h) {
                    const Case& c = gu[(size_t) 2 * e + h];
                    DevCase* d = dg[(size_t) 2 * e + h];
                    hm[(size_t) s * 24 + 2 * j + h] = {d->tr, d->suh, d->svh, c.k, c.n, c.k2};
                    hp[(size_t) s * 48 + 2 * j + h] = dx + (size_t) (2 * j + h) * MM * 2048;
                    hp[(size_t) s * 48 + 24 + 2 * j + h] = dy + (size_t) (2 * j + h) * MM * 2048;
                }
                DevCase* d = dd[(size_t) e];
                hm[(size_t) s * 24 + 16 + j] = {d->tr, d->suh, d->svh, 512, 2048, k2};
                hp[(size_t) s * 48 + 16 + j] = dx + (size_t) j * MM * 2048;
                hp[(size_t) s * 48 + 24 + 16 + j] = dy + (size_t) j * MM * 2048;
            }
        void* scratch;
        const size_t sb = std::max(gpu_scratch_bytes(2048, 512, MM, 16), gpu_scratch_bytes(512, 2048, MM, 8)) +
                          std::max(gpu_scratch_bytes(2048, 512, 8, 16), gpu_scratch_bytes(512, 2048, 8, 8));
        CU(cudaMalloc(&scratch, sb));
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        // The card idles through the CPU bench and its clocks come up over a few hundred ms: m=1, timed first, read
        // 2-3x slow without this
        for (const auto t0 = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500);) {
            for (int s = 0; s < sets; ++s) {
                CU(gpu_gemm(hm.data() + (size_t) s * 24, hp.data() + (size_t) s * 48, hp.data() + (size_t) s * 48 + 24,
                            16, 2048, 512, k2, 1, scratch, nullptr));
                CU(gpu_gemm(hm.data() + (size_t) s * 24 + 16, hp.data() + (size_t) s * 48 + 16,
                            hp.data() + (size_t) s * 48 + 40, 8, 512, 2048, k2, 1, scratch, nullptr));
            }
            CU(cudaDeviceSynchronize());
        }
        for (int m : {1, 2, 4, 8, MM}) {
            auto step = [&](int s) {
                const Mul1Matrix* mm = hm.data() + (size_t) s * 24;
                float* const* pp = hp.data() + (size_t) s * 48;
                CU(gpu_gemm(mm, pp, pp + 24, 16, 2048, 512, k2, m, scratch, nullptr));
                CU(gpu_gemm(mm + 16, pp + 16, pp + 40, 8, 512, 2048, k2, m, scratch, nullptr));
            };
            for (int s = 0; s < sets; ++s) step(s);
            const int iters = m == MM ? 4 * sets : 64 * sets;
            cudaEventRecord(a);
            for (int i = 0; i < iters; ++i) step(i % sets);
            cudaEventRecord(b);
            CU(cudaEventSynchronize(b));
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            const double per_s = ms / 1e3 / iters;
            if (m == MM)
                std::printf("bench GPU GEMM %.0f-bit m=%d: 8 experts x 3 in %.1f us = %.1f TFLOP/s\n", k2 / 2.0, m,
                            per_s * 1e6, 2.0 * m * 2048 * 512 * 24 / per_s / 1e12);
            else
                std::printf("bench GPU GEMV %.0f-bit m=%d: 8 experts x 3 in %.1f us = %.1f GB/s\n", k2 / 2.0, m,
                            per_s * 1e6, 24 * mat_bytes / per_s / 1e9);
        }
        cudaFree(scratch);
        cudaFree(dx);
        cudaFree(dy);
        for (auto* p : dg) delete p;
        for (auto* p : dd) delete p;
    }
}

}  // namespace

/// The engine's call for RAM-resident routed experts (cpu_experts() with EXL3 types) on a worker pool: experts as
/// blobs, tokens that share an expert and tokens that do not, against an fp64 forward of each use.
void check_cpu_experts(Workers& workers) {
    const int embd = 256, ff = 128, n_exp = 3, rows = 3;
    const int kg = 8, ku = 7, kd = 12;   // a bit rate for each matrix, as a model may mix them
    std::printf("cpu_experts: %d experts, %d tokens, gate %.1f / up %.1f / down %.1f bits\n", n_exp, rows, kg / 2.0,
                ku / 2.0, kd / 2.0);
    std::vector<Case> gate, up, down;
    std::vector<std::vector<uint8_t>> gb, ub, db;
    const auto blob_of = [](const Case& c) {
        std::vector<uint8_t> b(blob_bytes(c.k, c.n, c.k2));
        uint8_t* p = b.data();
        std::memcpy(p, c.trellis.data(), c.trellis.size() * 2), p += c.trellis.size() * 2;
        std::memcpy(p, c.suh.data(), c.suh.size() * 2), p += c.suh.size() * 2;
        std::memcpy(p, c.svh.data(), c.svh.size() * 2);
        return b;
    };
    for (int e = 0; e < n_exp; ++e) {
        gate.push_back(random_case("g", embd, ff, kg, 1, 100 + e));
        up.push_back(random_case("u", embd, ff, ku, 1, 200 + e));
        down.push_back(random_case("d", ff, embd, kd, 1, 300 + e));
        gb.push_back(blob_of(gate.back())), ub.push_back(blob_of(up.back())), db.push_back(blob_of(down.back()));
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) rows * embd);
    for (auto& v : x) v = nd(rng);
    // token 0: experts 2 and 0; token 1: 0 and 1; token 2: 2 alone
    const struct { int row, e; float w; } uses[] = {{0, 2, 0.7f}, {0, 0, 0.3f}, {1, 0, 0.6f}, {1, 1, 0.4f}, {2, 2, 1.f}};
    const int n_use = (int) (sizeof(uses) / sizeof(uses[0]));
    const float limit = 7.f;
    std::vector<CpuExpert> ex;
    std::vector<double> want((size_t) rows * embd, 0.0);
    for (const auto& u : uses) {
        CpuExpert c{gb[(size_t) u.e].data(), ub[(size_t) u.e].data(), db[(size_t) u.e].data(), u.w, u.row};
        ex.push_back(c);
        const auto fwd = [&](Case cs, const float* in) {
            cs.m = 1;
            cs.x.assign(in, in + cs.k);
            std::vector<float> w((size_t) cs.k * cs.n);
            dequant_inner(cs.mat(), w.data());
            return forward_d(cs, w);
        };
        const std::vector<double> g = fwd(gate[(size_t) u.e], &x[(size_t) u.row * embd]);
        const std::vector<double> v = fwd(up[(size_t) u.e], &x[(size_t) u.row * embd]);
        std::vector<float> h((size_t) ff);
        for (int i = 0; i < ff; ++i) {
            const double gi = std::min(g[(size_t) i], (double) limit), ui = std::clamp(v[(size_t) i], -(double) limit, (double) limit);
            h[(size_t) i] = (float) (gi / (1.0 + std::exp(-gi)) * ui);
        }
        const std::vector<double> d = fwd(down[(size_t) u.e], h.data());
        for (int i = 0; i < embd; ++i) want[(size_t) u.row * embd + i] += u.w * d[(size_t) i];
    }
    // engine_cpu_kernel(): Int16, or Exact with STRATA_EXL3_CPU=exact
    {
        std::vector<float> out((size_t) rows * embd, -1.f);
        // the engine's entry: strata::poly::cpu_experts() hands EXL3 types to exl3::cpu_experts()
        exl3::cpu_experts(workers, ex.data(), n_use, rows, type_of(kg), type_of(ku), type_of(kd), embd, ff, x.data(),
                          limit, false, out.data(), nullptr, nullptr, nullptr, 0.f, 0.f);
        std::vector<float> out2((size_t) rows * embd, -1.f);
        strata::poly::cpu_experts(workers, ex.data(), n_use, rows, (int) type_of(kg), (int) type_of(ku),
                                  (int) type_of(kd), embd, ff, x.data(), limit, false, out2.data());
        double err = 0, top = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            err = std::max(err, std::fabs(out[i] - want[i]));
            top = std::max(top, std::fabs(want[i]));
        }
        const bool exact_kernel = engine_cpu_kernel() == CpuKernel::Exact;
        CHECK(out == out2, "cpu_experts() and exl3::cpu_experts() differ");
        CHECK(err <= (exact_kernel ? 1e-5 : 2e-3) * top, "cpu_experts %s: err %.2e of max |y| %.3g",
              exact_kernel ? "Exact" : "Int16", err / top, top);
        std::printf("  %s kernel: max err %.2e of max |y| (cos %.8f)\n", exact_kernel ? "Exact" : "Int16", err / top,
                    cosine(out.data(), want.data(), out.size()));
    }
}

/// The Int16 products are cut into tasks by how many tokens share them (split k-blocks for a few, whole columns for
/// many): a token's outputs must be the same bits either way.
void check_int16_cuts(Workers& workers) {
    if (!cpu_has_avx2()) return;
    for (int k2 : {8, 10}) {
        for (auto [k, n] : {std::pair{2048, 512}, std::pair{512, 2048}}) {
            Case c = random_case("cuts", k, n, k2, 9, 40 + k2);
            std::vector<float> all((size_t) 9 * n), one((size_t) n), three((size_t) 3 * n);
            gemm_cpu(c.mat(), c.x.data(), all.data(), 9, &workers, CpuKernel::Int16);
            size_t bad = 0;
            for (int t = 0; t < 9; ++t) {
                gemm_cpu(c.mat(), c.x.data() + (size_t) t * k, one.data(), 1, &workers, CpuKernel::Int16);
                bad += std::memcmp(one.data(), all.data() + (size_t) t * n, (size_t) n * 4) != 0;
            }
            gemm_cpu(c.mat(), c.x.data(), three.data(), 3, &workers, CpuKernel::Int16);
            bad += std::memcmp(three.data(), all.data(), three.size() * 4) != 0;
            CHECK(bad == 0, "Int16 %.1f-bit %dx%d: %zu tokens' products differ between task cuts", k2 / 2.0, k, n, bad);
            if (!bad) std::printf("Int16 %.1f-bit %dx%d: 1, 3 and 9 tokens at once give each token the same bits\n", k2 / 2.0, k, n);
        }
    }
}

/// The engine's call for one layer of RAM-resident experts (exl3::cpu_experts) on Qwen4-35B-A3B's shapes: `rows`
/// tokens of 8 experts each, from 96 experts cycled (past L3), with the engine's default thread count on this PC.
void bench_cpu_layer(int threads) {
    const int E = 96, embd = 2048, ff = 512;
    for (int k2 : {8, 10}) {
        std::vector<std::vector<uint8_t>> g, u, d;
        auto blob = [&](int k, int n, uint32_t seed) {
            Case c = random_case("b", k, n, k2, 1, seed);
            std::vector<uint8_t> b(blob_bytes(k, n, k2));
            uint8_t* p = b.data();
            std::memcpy(p, c.trellis.data(), c.trellis.size() * 2), p += c.trellis.size() * 2;
            std::memcpy(p, c.suh.data(), c.suh.size() * 2), p += c.suh.size() * 2;
            std::memcpy(p, c.svh.data(), c.svh.size() * 2);
            return b;
        };
        for (int e = 0; e < E; ++e) g.push_back(blob(embd, ff, 100 + e)), u.push_back(blob(embd, ff, 300 + e)), d.push_back(blob(ff, embd, 500 + e));
        Workers workers(threads);
        for (int rows : {1, 2, 4}) {
            std::vector<float> x((size_t) rows * embd, 0.5f), out((size_t) rows * embd);
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float) i * 0.37f);
            int calls = 0;
            const double t0 = now_s();
            for (; now_s() - t0 < 1.5; ++calls) {
                std::vector<CpuExpert> ex;
                for (int r = 0; r < rows; ++r)
                    for (int j = 0; j < 8; ++j) {
                        const int e = (calls * 8 + j + r * 37) % E;
                        ex.push_back(CpuExpert{g[(size_t) e].data(), u[(size_t) e].data(), d[(size_t) e].data(), 0.125f, r});
                    }
                exl3::cpu_experts(workers, ex.data(), (int) ex.size(), rows, type_of(k2), type_of(k2), type_of(k2), embd, ff,
                                  x.data(), 7.f, false, out.data(), nullptr, nullptr, nullptr, 0.f, 0.f);
            }
            const double per = (now_s() - t0) / calls, mb = 24.0 * rows * trellis_u16(embd, ff, k2) * 2 / 1e6;
            std::printf("bench CPU layer %.0f-bit, %d threads, %d token(s) x 8 experts (%.1f MB): %.1f us = %.1f GB/s\n",
                        k2 / 2.0, workers.threads(), rows, mb, per * 1e6, mb / per / 1e3);
        }
    }
}

/// gpu_gemm_grouped(): experts of one launch, each over its own rows read and written by index, against gpu_gemm()'s
/// GEMM of each expert's rows alone (bit for bit: a row's product does not depend on the other rows).  With `bench`,
/// one Qwen4 layer's routed products for a 2,048-token prompt batch (256 experts, 8 a token) in TFLOP/s.
void check_grouped(bool gpu, bool bench) {
    if (!gpu) return;
    for (int pass = 0; pass < 2; ++pass) {
        const int k = pass == 0 ? 2048 : 512, n = pass == 0 ? 512 : 2048, k2 = pass == 0 ? 12 : 7;
        const int n_exp = 5, tokens = 150, used = 2;
        const size_t blob = blob_bytes(k, n, k2), stride = (blob + 16 + 15) / 16 * 16;
        std::vector<Case> cs;
        std::vector<uint8_t> blobs(stride * n_exp, 0);
        for (int e = 0; e < n_exp; ++e) {
            cs.push_back(random_case("grouped", k, n, k2, 1, 500 + 10 * pass + e));
            uint8_t* p = blobs.data() + stride * e;
            std::memcpy(p, cs[e].trellis.data(), cs[e].trellis.size() * 2), p += cs[e].trellis.size() * 2;
            std::memcpy(p, cs[e].suh.data(), cs[e].suh.size() * 2), p += cs[e].suh.size() * 2;
            std::memcpy(p, cs[e].svh.data(), cs[e].svh.size() * 2);
        }
        // routing: expert 3 gets no rows, expert 1 more than one 64-row block
        std::mt19937 rng(77 + pass);
        std::vector<std::vector<int>> rows_of(n_exp);
        for (int t = 0; t < tokens; ++t)
            for (int u = 0; u < used; ++u) {
                int e = (int) (rng() % n_exp);
                if (e == 3) e = 1;
                rows_of[(size_t) e].push_back(t);
            }
        std::vector<int32_t> bounds(1, 0), in_ids, out_ids;
        for (int e = 0; e < n_exp; ++e) {
            for (int t : rows_of[(size_t) e]) in_ids.push_back(t);
            bounds.push_back((int32_t) in_ids.size());
        }
        const int rows = (int) in_ids.size();
        out_ids.resize((size_t) rows);
        for (int r = 0; r < rows; ++r) out_ids[(size_t) r] = rows - 1 - r;   // scattered
        int most = 0;
        for (int e = 0; e < n_exp; ++e) most = std::max(most, bounds[(size_t) e + 1] - bounds[(size_t) e]);
        std::vector<float> x((size_t) tokens * k);
        std::normal_distribution<float> nd;
        for (auto& v : x) v = nd(rng);

        uint8_t* dw = nullptr;
        int32_t *db = nullptr, *di = nullptr, *dout = nullptr;
        float *dx = nullptr, *dy = nullptr;
        void* scratch = nullptr;
        CU(cudaMalloc(&dw, blobs.size()));
        CU(cudaMalloc(&db, bounds.size() * 4));
        CU(cudaMalloc(&di, in_ids.size() * 4));
        CU(cudaMalloc(&dout, out_ids.size() * 4));
        CU(cudaMalloc(&dx, x.size() * 4));
        CU(cudaMalloc(&dy, (size_t) rows * n * 4));
        CU(cudaMalloc(&scratch, std::max(gpu_grouped_scratch_bytes(rows, k), gpu_scratch_bytes(k, n, most, 1))));
        CU(cudaMemcpy(dw, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(di, in_ids.data(), in_ids.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dout, out_ids.data(), out_ids.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        GroupedArgs g;
        g.w = dw, g.stride = stride, g.bounds = db, g.in_ids = di, g.x = dx, g.ldx = k, g.out_ids = dout, g.y = dy,
        g.ldy = n;
        CU(gpu_gemm_grouped(g, n_exp, k, n, k2, 0, rows, most, scratch, nullptr));
        CU(cudaDeviceSynchronize());
        std::vector<float> got((size_t) rows * n);
        CU(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int m = bounds[(size_t) e + 1] - bounds[(size_t) e];
            if (m == 0) continue;
            std::vector<float> xe((size_t) m * k);
            for (int i = 0; i < m; ++i)
                std::copy(x.begin() + (size_t) in_ids[(size_t) bounds[(size_t) e] + i] * k,
                          x.begin() + (size_t) (in_ids[(size_t) bounds[(size_t) e] + i] + 1) * k, xe.begin() + (size_t) i * k);
            float *ex = nullptr, *ey = nullptr;
            CU(cudaMalloc(&ex, xe.size() * 4));
            CU(cudaMalloc(&ey, (size_t) m * n * 4));
            CU(cudaMemcpy(ex, xe.data(), xe.size() * 4, cudaMemcpyHostToDevice));
            const Mul1Matrix mat = blob_view(dw + stride * e, k, n, k2);
            const float* xs[1] = {ex};
            float* ys[1] = {ey};
            CU(gpu_gemm(&mat, xs, ys, 1, k, n, k2, m, scratch, nullptr, 2));
            std::vector<float> want((size_t) m * n);
            CU(cudaMemcpy(want.data(), ey, want.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < m; ++i) {
                const int r = bounds[(size_t) e] + i;
                bad += std::memcmp(got.data() + (size_t) out_ids[(size_t) r] * n, want.data() + (size_t) i * n, (size_t) n * 4) != 0;
            }
            cudaFree(ex), cudaFree(ey);
        }
        CHECK(bad == 0, "grouped GEMM %dx%d: %zu of %d rows differ from gpu_gemm", k, n, bad, rows);
        std::printf("grouped GEMM k=%d n=%d bits=%.1f: %d experts (one empty), %d rows by index == gpu_gemm per expert\n",
                    k, n, k2 / 2.0, n_exp, rows);
        for (void* p : {(void*) dw, (void*) db, (void*) di, (void*) dout, (void*) dx, (void*) dy, scratch}) cudaFree(p);
    }
    if (!bench) return;
    // a 2,048-token prompt batch of one Qwen4-35B-A3B layer: 256 experts, 8 a token, routed at random
    const int E = 256, T = 2048, U = 8, embd = 2048, ff = 512;
    for (int k2 : {8, 12}) {
        const size_t gb = blob_bytes(embd, ff, k2), db_ = blob_bytes(ff, embd, k2), step = 2 * gb + db_;
        std::vector<uint8_t> host(step * E);
        std::mt19937 rng(9);
        for (auto& b : host) b = (uint8_t) rng();
        for (int e = 0; e < E; ++e)   // sane scales: fp16 1.0
            for (size_t off : {gb - 2 * (size_t) (embd + ff), 2 * gb - 2 * (size_t) (embd + ff), step - 2 * (size_t) (ff + embd)})
                for (int i = 0; i < embd + ff; ++i) {
                    host[step * e + off + 2 * i] = 0x00;
                    host[step * e + off + 2 * i + 1] = 0x3c;
                }
        std::vector<int32_t> cnt(E, 0), bounds(E + 1, 0), tok;
        std::vector<int> pick((size_t) T * U);
        for (int t = 0; t < T; ++t)
            for (int u = 0; u < U; ++u) ++cnt[(size_t) (pick[(size_t) t * U + u] = (int) ((t * 37 + u * 101 + rng() % 7) % E))];
        for (int e = 0; e < E; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + cnt[(size_t) e];
        std::vector<int32_t> at(bounds.begin(), bounds.end() - 1);
        tok.resize((size_t) T * U);
        for (int i = 0; i < T * U; ++i) tok[(size_t) at[(size_t) pick[(size_t) i]]++] = i / U;
        int most = 0;
        for (int e = 0; e < E; ++e) most = std::max(most, cnt[(size_t) e]);
        const int R = T * U;
        uint8_t* dw = nullptr;
        int32_t *dbd = nullptr, *dtok = nullptr;
        float *dx = nullptr, *dg = nullptr, *dd = nullptr;
        void* scratch = nullptr;
        CU(cudaMalloc(&dw, host.size()));
        CU(cudaMalloc(&dbd, bounds.size() * 4));
        CU(cudaMalloc(&dtok, tok.size() * 4));
        CU(cudaMalloc(&dx, (size_t) T * embd * 4));
        CU(cudaMalloc(&dg, (size_t) R * 2 * ff * 4));
        CU(cudaMalloc(&dd, (size_t) R * embd * 4));
        CU(cudaMalloc(&scratch, gpu_grouped_scratch_bytes(R, embd)));
        CU(cudaMemcpy(dw, host.data(), host.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dbd, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemset(dx, 0, (size_t) T * embd * 4));
        CU(cudaMemset(dg, 0, (size_t) R * 2 * ff * 4));
        const auto layer = [&] {
            GroupedArgs g;
            g.w = dw, g.stride = step, g.bounds = dbd, g.in_ids = dtok, g.x = dx, g.ldx = embd, g.y = dg, g.ldy = 2 * ff;
            CU(gpu_gemm_grouped(g, E, embd, ff, k2, 0, R, most, scratch, nullptr));
            g.w = dw + gb, g.y = dg + ff;
            CU(gpu_gemm_grouped(g, E, embd, ff, k2, 0, R, most, scratch, nullptr));
            GroupedArgs d;
            d.w = dw + 2 * gb, d.stride = step, d.bounds = dbd, d.x = dg, d.ldx = 2 * ff, d.y = dd, d.ldy = embd;
            CU(gpu_gemm_grouped(d, E, ff, embd, k2, 0, R, most, scratch, nullptr));
        };
        for (int i = 0; i < 5; ++i) layer();
        CU(cudaDeviceSynchronize());
        const int reps = 20;
        const double t0 = now_s();
        for (int i = 0; i < reps; ++i) layer();
        CU(cudaDeviceSynchronize());
        const double s = (now_s() - t0) / reps;
        const double flop = 2.0 * R * 3.0 * embd * ff;
        std::printf("  grouped prompt layer, %d-bit: 2,048 tokens x 8 of 256 experts (most %d rows) %.2f ms, %.1f TFLOP/s"
                    " (%.0f tokens/s for 40 layers)\n",
                    k2 / 2, most, s * 1e3, flop / s / 1e12, T / (40 * s));
        for (void* p : {(void*) dw, (void*) dbd, (void*) dtok, (void*) dx, (void*) dg, (void*) dd, scratch}) cudaFree(p);
    }
}

int main(int argc, char** argv) {
    std::vector<std::string> goldens;
    std::string model, key, model_golden;
    bool do_bench = false;
    int threads = 12;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--golden" && i + 1 < argc) goldens.push_back(argv[++i]);
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--key" && i + 1 < argc) key = argv[++i];
        else if (a == "--model-golden" && i + 1 < argc) goldens.push_back(model_golden = argv[++i]);
        else if (a == "--bench") do_bench = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else {
            std::printf("unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    int dev_count = 0;
    const bool gpu = cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0;
    if (gpu) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, 0);
        std::printf("GPU: %s (sm_%d%d)\n", p.name, p.major, p.minor);
    }
    std::printf("CPU AVX2: %s\n", cpu_has_avx2() ? "yes" : "no");
    Workers workers(4);

    check_codebook(gpu);
    // Qwen4 expert shapes at every rate family: one-window integer, half-integer, two-window integer
    const struct { const char* name; int k, n, k2, m; } shapes[] = {
        {"gate/up 4-bit decode", 2048, 512, 8, 1},   {"gate/up 4-bit batch", 2048, 512, 8, 5},
        {"down 6-bit batch", 512, 2048, 12, 3},      {"gate/up 3.5-bit batch", 2048, 512, 7, 4},
        {"down 8-bit batch", 512, 2048, 16, 2},      {"down 2-bit decode", 512, 2048, 4, 1},
        {"gate/up 5-bit prompt", 2048, 512, 10, 77},
    };
    uint32_t seed = 11;
    for (const auto& s : shapes) {
        Case c = random_case(s.name, s.k, s.n, s.k2, s.m, seed++);
        check_case(c, gpu, &workers);
    }
    check_cpu_experts(workers);
    check_int16_cuts(workers);
    check_grouped(gpu, do_bench);
    for (const auto& g : goldens) {
        Case c;
        if (!read_golden(g, c)) {
            CHECK(false, "cannot read golden %s", g.c_str());
            continue;
        }
        if (!model.empty() && g == model_golden) {
            Exl3Model mdl;
            std::string err = mdl.open(model);
            CHECK(err.empty(), "open %s: %s", model.c_str(), err.c_str());
            HostLinear lin;
            if (err.empty()) {
                err = mdl.read_linear(key, lin);
                CHECK(err.empty(), "read %s: %s", key.c_str(), err.c_str());
            }
            if (err.empty()) {
                CHECK(lin.k == c.k && lin.n == c.n && lin.k2 == c.k2, "loader shape");
                CHECK(lin.trellis == c.trellis && lin.suh == c.suh && lin.svh == c.svh, "loader bytes differ from golden");
                std::printf("loader: %s k=%d n=%d bits=%.1f read through safetensors, bytes match\n", key.c_str(), lin.k,
                            lin.n, lin.k2 / 2.0);
                c.trellis = lin.trellis;
                c.suh = lin.suh;
                c.svh = lin.svh;
            }
        }
        check_case(c, gpu, &workers);
    }
    if (do_bench) bench(gpu, threads);
    if (do_bench) bench_cpu_layer(threads);
    std::printf(g_fail ? "exl3_mul1_test: %d FAILED\n" : "exl3_mul1_test: all passed\n", g_fail);
    if (g_fail) return 1;
    return gpu ? 0 : 77;
}
