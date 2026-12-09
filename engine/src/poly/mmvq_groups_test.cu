// src/poly/mmvq_groups_test.cu - native_mmvq_groups (one expert picked by several rows of a step, its weights read
// once) against native_mmvq_slots with the same slots, bit for bit, on random blocks (no model); CUDA only.
//   poly_mmvq_groups_test [--bench]   --bench also times both on Qwen4's expert shapes
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;

int failures = 0;
std::mt19937 rng(20261205);

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// random bytes with a sane fp16 scale at the start of each block (d for the k-quants, IQ4_XS, Q8_0; dm for Q4_K)
void* random_weights(int type, int n_in, int n_out) {
    const int per = (type == 8 || type == 2 || type == 6 || type == 20) ? 32 : 256;
    const size_t blk = k::native_mmvq_weight_bytes(type, per, 1);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-3f, 1e-2f);
    std::vector<uint8_t> h(k::native_mmvq_weight_bytes(type, n_in, n_out));
    for (uint8_t& c : h) c = (uint8_t) byte(rng);
    for (size_t b = 0; b < h.size() / blk; ++b) {
        const __half d = __float2half(scale(rng)), m = __float2half(scale(rng));
        if (type == 14) {   // Q6_K keeps d last
            std::memcpy(h.data() + (b + 1) * blk - 2, &d, 2);
        } else {
            std::memcpy(h.data() + b * blk, &d, 2);
            if (type == 12 || type == 13) std::memcpy(h.data() + b * blk + 2, &m, 2);
        }
    }
    void* p;
    ck(cudaMalloc(&p, h.size()), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice), "upload");
    return p;
}

void* random_q8_1(int n_in, int rows, cudaStream_t st) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h(size_t(n_in) * rows);
    for (float& v : h) v = nd(rng);
    float* x;
    ck(cudaMalloc(&x, h.size() * 4), "malloc");
    ck(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload");
    void* q;
    ck(cudaMalloc(&q, k::native_q8_1_bytes(n_in) * (size_t) rows), "malloc");
    k::native_quantize_q8_1(x, q, n_in * rows, 1, st);
    ck(cudaStreamSynchronize(st), "quantize");
    cudaFree(x);
    return q;
}

// groups of the given sizes, each its own matrix; slot j's column is its own row of x
void test_groups(int type, const char* name, int n_in, int n_out, const std::vector<int>& sizes, bool bench) {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    int count = 0;
    for (int s : sizes) count += s;
    std::vector<void*> w(sizes.size());
    for (void*& p : w) p = random_weights(type, n_in, n_out);
    void* xq = random_q8_1(n_in, count, st);
    const size_t xr = k::native_q8_1_bytes(n_in), total = size_t(n_out) * count;
    float *ya, *yb;
    ck(cudaMalloc(&ya, total * 4), "malloc");
    ck(cudaMalloc(&yb, total * 4), "malloc");
    ck(cudaMemset(ya, 0xff, total * 4), "memset");
    ck(cudaMemset(yb, 0x7f, total * 4), "memset");
    k::MmvqSlots a{}, b{};
    k::MmvqGroups g{};
    int j = 0;
    for (size_t gi = 0; gi < sizes.size(); ++gi) {
        g.first[gi] = j;
        for (int c = 0; c < sizes[gi]; ++c, ++j) {
            a.w[j] = b.w[j] = w[gi];
            a.x[j] = b.x[j] = (const uint8_t*) xq + (size_t) j * xr;
            a.y[j] = ya + size_t(j) * n_out;
            b.y[j] = yb + size_t(j) * n_out;
        }
    }
    g.first[sizes.size()] = j;
    std::string what = std::string("groups ") + name + " " + std::to_string(n_in) + " -> " + std::to_string(n_out) + " [";
    for (size_t gi = 0; gi < sizes.size(); ++gi) what += (gi ? "," : "") + std::to_string(sizes[gi]);
    what += "]";
    if (!k::native_mmvq_slots(type, a, count, n_in, n_out, st) ||
        !k::native_mmvq_groups(type, b, g, (int) sizes.size(), n_in, n_out, st)) {
        std::printf("%-58s not taken  FAIL\n", what.c_str());
        ++failures;
    } else {
        std::vector<float> x(total), y(total);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(x.data(), ya, total * 4, cudaMemcpyDeviceToHost), "download");
        ck(cudaMemcpy(y.data(), yb, total * 4, cudaMemcpyDeviceToHost), "download");
        size_t diff = 0;
        for (size_t i = 0; i < total; ++i) diff += std::memcmp(&x[i], &y[i], 4) != 0;
        std::printf("%-58s %zu of %zu values differ  %s\n", what.c_str(), diff, total, diff ? "FAIL" : "ok");
        failures += diff != 0;
        if (bench) {
            const auto time = [&](auto&& f) {
                for (int r = 0; r < 20; ++r) f();
                ck(cudaStreamSynchronize(st), "sync");
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 200; ++r) f();
                ck(cudaStreamSynchronize(st), "sync");
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
            };
            const double us_a = time([&] { k::native_mmvq_slots(type, a, count, n_in, n_out, st); });
            const double us_b = time([&] { k::native_mmvq_groups(type, b, g, (int) sizes.size(), n_in, n_out, st); });
            std::printf("%-58s slots %.1f us, groups %.1f us (%.2fx)\n", "", us_a, us_b, us_a / us_b);
        }
    }
    for (void* p : w) cudaFree(p);
    cudaFree(xq), cudaFree(ya), cudaFree(yb);
    cudaStreamDestroy(st);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    // Qwen4-35B-A3B's routed experts: gate+up IQ4_XS 2048 -> 1024, down Q4_K 512 -> 2048; and the other formats
    const std::vector<std::vector<int>> shapes = {{1}, {2}, {3, 1, 2}, {8, 1, 4, 2, 1, 3, 5, 7}, {4, 4, 4, 4}, {1, 1, 1}};
    for (const auto& s : shapes) {
        test_groups(23, "IQ4_XS", 2048, 1024, s, bench);
        test_groups(12, "Q4_K", 512, 2048, s, bench);
    }
    for (const auto& s : {std::vector<int>{3, 1, 2}, std::vector<int>{8, 2}}) {
        test_groups(8, "Q8_0", 2048, 512, s, false);
        test_groups(14, "Q6_K", 512, 2048, s, false);
        test_groups(13, "Q5_K", 2048, 1024, s, false);
        test_groups(12, "Q4_K", 2048, 1024, s, false);
    }
    std::printf("%s\n", failures ? "FAIL" : "all ok");
    return failures ? 1 : 0;
}
