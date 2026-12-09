// src/poly/i8m_bench.cu - times the int8 prompt products (gemm_iq_i8_grouped, i8_mma.cuh) on Qwen4-35B-A3B's own
// shapes and weights, one 2,048-token prompt call of one layer, and prints a hash of every product so that two
// builds of the kernel can be checked for the same bits.  The weights are a layer's tensors as stored in the GGUF
// (raw bytes, cut out by the caller: DIR/gate.bin, up.bin, down.bin, qkvg.bin, q8q.bin, q8out.bin, hcup.bin,
// hcdown.bin).  The experts' rows follow a skewed routing of 2,048 tokens x 8 of 256 experts (fixed seed), launched
// class by class over offsets (Mmq::mul_at(), as the engine launches its cached experts).
//
// usage: poly_i8m_bench DIR [reps]   (prints one line a product: ms a launch, TOPS, % of 162 TOPS, hash)
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace sk = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
std::vector<uint8_t> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "no %s\n", p.c_str()); std::exit(2); }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}
template <typename T> T* up(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)), "alloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
uint64_t hash_dev(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    uint64_t x = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*) h.data();
    for (size_t i = 0; i < n * 4; ++i) x = (x ^ b[i]) * 1099511628211ull;
    return x;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    void start() { cudaEventRecord(a); }
    float stop() { cudaEventRecord(b); cudaEventSynchronize(b); float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms; }
};

int reps = 20;

template <class F> float time_it(F&& f) {
    f();
    ck(cudaDeviceSynchronize(), "warm");
    Timer t;
    t.start();
    for (int i = 0; i < reps; ++i) f();
    return t.stop() / reps;
}

void report(const char* name, float ms, double ops, uint64_t h) {
    const double tops = ops / (ms * 1e-3) / 1e12;
    std::printf("%-26s %8.3f ms  %6.1f TOPS  %5.1f%%  hash %016llx\n", name, ms, tops, 100.0 * tops / 162.6,
                (unsigned long long) h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: poly_i8m_bench DIR [reps]\n"); return 2; }
    const std::string dir = argv[1];
    if (argc > 2) reps = std::atoi(argv[2]);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;

    constexpr int N = 2048, E = 256, TOPK = 8, D = 2048, FF = 512;
    // activations: normal values with a few channels 30 times larger, as a transformer's
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto acts = [&](int rows, int cols) {
        std::vector<float> x((size_t) rows * cols);
        for (auto& v : x) v = nd(rng);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; c += 97) x[(size_t) r * cols + c] *= 30.f;
        return x;
    };

    // routing: each token picks 8 distinct experts, skewed (weight 1 / (rank + 8))
    std::vector<double> wexp(E);
    for (int e = 0; e < E; ++e) wexp[e] = 1.0 / (e + 8);
    std::vector<int> perm(E);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<std::vector<int>> rows_of(E);   // token-slot places (token * 8 + k) of each expert
    for (int t = 0; t < N; ++t) {
        std::vector<double> w = wexp;
        for (int k = 0; k < TOPK; ++k) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            const int r = pick(rng);
            w[r] = 0;
            rows_of[perm[r]].push_back(t * TOPK + k);
        }
    }
    // classes as the engine's cached experts: <= 32, <= 64, <= 128, more
    auto cls = [](int r) { return r <= 32 ? 0 : r <= 64 ? 1 : r <= 128 ? 2 : 3; };
    std::vector<int> order;
    for (int c = 0; c < 4; ++c)
        for (int e = 0; e < E; ++e)
            if (!rows_of[e].empty() && cls((int) rows_of[e].size()) == c) order.push_back(e);
    std::vector<int32_t> bounds(order.size() + 1), from, place;
    int at = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        bounds[i] = at;
        for (int p : rows_of[order[i]]) { from.push_back(p / TOPK); place.push_back(p); }
        at += (int) rows_of[order[i]].size();
    }
    bounds[order.size()] = at;
    const int RG = at;
    {
        int hist[4] = {};
        for (int e : order) ++hist[cls((int) rows_of[e].size())];
        std::printf("experts with rows %zu, rows %d, classes <=32 %d, <=64 %d, <=128 %d, more %d\n", order.size(), RG, hist[0],
                    hist[1], hist[2], hist[3]);
    }

    cudaStream_t s = 0;
    // ---- experts: gate|up (IQ4_XS, 1,024 rows of 2,048) by token rows, then down (Q4_K, 2,048 rows of 512)
    const auto gate = load(dir + "/gate.bin"), upw = load(dir + "/up.bin"), down = load(dir + "/down.bin");
    const size_t g_bytes = gate.size() / E, d_bytes = down.size() / E;
    const size_t slot = (2 * g_bytes + d_bytes + 255) / 256 * 256;
    std::vector<uint8_t> slots(slot * E);
    for (int e = 0; e < E; ++e) {
        std::copy_n(gate.data() + e * g_bytes, g_bytes, slots.data() + e * slot);
        std::copy_n(upw.data() + e * g_bytes, g_bytes, slots.data() + e * slot + g_bytes);
        std::copy_n(down.data() + e * d_bytes, d_bytes, slots.data() + e * slot + 2 * g_bytes);
    }
    // the slots in shuffled order (as a cache that experts trade places in)
    std::vector<int64_t> at_gu(order.size()), at_d(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        at_gu[i] = (int64_t) order[i] * (int64_t) slot;
        at_d[i] = at_gu[i] + (int64_t) (2 * g_bytes);
    }
    uint8_t* d_slots = up(slots);
    int32_t *d_bounds = up(bounds), *d_from = up(from), *d_place = up(place);
    int64_t *d_at_gu = up(at_gu), *d_at_d = up(at_d);
    std::vector<int32_t> iota(RG);
    std::iota(iota.begin(), iota.end(), 0);
    int32_t* d_iota = up(iota);

    const auto xin = acts(N, D);
    float* d_x = up(xin);
    void* xq = nullptr;
    ck(cudaMalloc(&xq, (size_t) std::max(N, RG) * 4096 * 5 / 4 + 256), "xq");
    void* xq2 = nullptr;
    ck(cudaMalloc(&xq2, (size_t) RG * FF * 5 / 4 + 256), "xq2");
    float *d_gu = nullptr, *d_dx = nullptr;
    ck(cudaMalloc(&d_gu, (size_t) RG * 2 * FF * 4), "gu");
    ck(cudaMalloc(&d_dx, (size_t) N * TOPK * D * 4), "dx");
    ck(cudaMemset(d_dx, 0, (size_t) N * TOPK * D * 4), "dx0");
    sk::gemm_iq_i8_quantize(d_x, nullptr, D, N, D, xq, s);
    const auto hx = acts(RG, FF);
    float* d_hx = up(hx);
    sk::gemm_iq_i8_quantize(d_hx, nullptr, FF, RG, FF, xq2, s);

    auto launch_classes = [&](int ty, int n_out, int K, const void* q, int64_t total, const int64_t* d_at, const int32_t* ids,
                              float* Y, int64_t ldy, const int32_t* fr) {
        for (size_t g0 = 0; g0 < order.size();) {
            const int c = cls((int) rows_of[order[g0]].size());
            size_t g1 = g0;
            int most = 0;
            for (; g1 < order.size() && cls((int) rows_of[order[g1]].size()) == c; ++g1)
                most = std::max(most, (int) rows_of[order[g1]].size());
            if (!sk::gemm_iq_i8_grouped(ty, d_slots, 0, n_out, K, q, total, d_bounds + g0, (int) (g1 - g0), most, ids, Y, ldy, s,
                                        fr ? fr : nullptr, d_at + g0))
                std::fprintf(stderr, "launch failed\n");
            g0 = g1;
        }
    };
    double ops_gu = 2.0 * RG * 2 * FF * D, ops_d = 2.0 * RG * D * FF;
    float ms = time_it([&] { launch_classes(23, 2 * FF, D, xq, N, d_at_gu, d_iota, d_gu, 2 * FF, d_from); });
    report("experts gate|up IQ4_XS", ms, ops_gu, hash_dev(d_gu, (size_t) RG * 2 * FF));
    float ms2 = time_it([&] { launch_classes(12, D, FF, xq2, RG, d_at_d, d_place, d_dx, D, nullptr); });
    report("experts down Q4_K", ms2, ops_d, hash_dev(d_dx, (size_t) N * TOPK * D));

    // ---- dense matrices: one matrix times the call's 2,048 rows
    struct Dense { const char* name; const char* file; int ty; int n_out; int K; };
    const Dense dense[] = {{"qkv_gate Q5_K", "qkvg", 13, 12288, 2048}, {"attn_q Q8_0", "q8q", 8, 8192, 2048},
                           {"ssm_out Q8_0", "q8out", 8, 2048, 4096}, {"hc_up Q6_K", "hcup", 14, 8192, 256},
                           {"hc_down_inject Q8_0", "hcdown", 8, 260, 8192}};
    for (const Dense& m : dense) {
        const auto w = load(dir + "/" + m.file + ".bin");
        uint8_t* d_w = up(w);
        const auto xm = acts(N, m.K);
        float* d_xm = up(xm);
        void* q = nullptr;
        ck(cudaMalloc(&q, (size_t) N * m.K * 5 / 4 + 256), "q");
        sk::gemm_iq_i8_quantize(d_xm, nullptr, m.K, N, m.K, q, s);
        float* Y = nullptr;
        ck(cudaMalloc(&Y, (size_t) N * m.n_out * 4), "Y");
        std::vector<int32_t> b = {0, N};
        int32_t* d_b = up(b);
        const float t = time_it([&] {
            if (!sk::gemm_iq_i8_grouped(m.ty, d_w, 0, m.n_out, m.K, q, N, d_b, 1, N, nullptr, Y, m.n_out, s))
                std::fprintf(stderr, "launch failed %s\n", m.name);
        });
        report(m.name, t, 2.0 * N * m.n_out * m.K, hash_dev(Y, (size_t) N * m.n_out));
        cudaFree(d_w); cudaFree(d_xm); cudaFree(q); cudaFree(Y); cudaFree(d_b);
    }
    return 0;
}
