// src/poly/cpu_x4_test.cpp - the four-row dot products cpu_experts() takes (cpu_dot_x4), and its products of one weight
// row against several tokens' activations, give, bit for bit, the one-row products they stand in for: random weight
// rows with real scales against activation rows quantized by the layer's own quantizer, several row lengths.  Exit 0 = pass (a type this CPU has no four-row kernel for is skipped), 1 = a value
// differs or a four-row kernel has a type this test does not know how to fill.
#include "cpu_experts.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;

namespace {

// a finite half in +/- [2^-7, 2): a block scale
uint16_t scale_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
}

// Random bytes, then each block's scale fields made finite: where they sit in each type's block.
bool fill(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (auto& b : w) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* b = w.data() + (size_t) i * ti->bytes;
        auto put = [&](size_t at) { const uint16_t h = scale_half(rng); std::memcpy(b + at, &h, 2); };
        switch (t) {
            case Q::Type::Q4_0: case Q::Type::Q8_0: case Q::Type::IQ4_XS: case Q::Type::IQ3_XXS: case Q::Type::IQ3_S:
            case Q::Type::IQ2_S: case Q::Type::IQ2_XXS: put(0); break;
            case Q::Type::Q3_K: put(108); break;
            case Q::Type::Q4_K: case Q::Type::Q5_K: put(0); put(2); break;
            case Q::Type::Q6_K: put(208); break;
            case Q::Type::MXFP4: b[0] = (uint8_t) (118 + rng() % 18); break;
            default: return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const Q::Type types[] = {Q::Type::Q4_0, Q::Type::Q8_0, Q::Type::MXFP4, Q::Type::Q4_K, Q::Type::Q5_K,
                             Q::Type::Q6_K, Q::Type::IQ4_XS, Q::Type::IQ3_XXS, Q::Type::IQ4_NL, Q::Type::Q3_K,
                             Q::Type::Q2_K, Q::Type::IQ2_S, Q::Type::IQ3_S, Q::Type::NVFP4};
    int failed = 0, checked = 0;
    for (const Q::Type t : types) {
        const strata::poly::CpuDotX4 k = strata::poly::cpu_dot_x4((int) t);
        const Q::TypeInfo* ti = Q::type_info((int) t);
        if (k.four == nullptr && k.rows == nullptr) {
            std::printf("cpu_x4_test: %-8s one row at a time\n", ti->name);
            continue;
        }
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::mt19937 rng(0x5eedu + (uint32_t) t);
        std::normal_distribution<float> nd(0.f, 1.f);
        int differ = 0, values = 0, rows_differ = 0, rows_values = 0;
        for (const int n : {256, 512, 1024, 2048, 2304, 4096}) {
            const int blocks = n / ti->blck;
            const size_t row = Q::row_bytes((int) t, n);
            std::vector<uint8_t> w(4 * row), a(Q::row_bytes((int) ti->act, n));
            std::vector<float> x((size_t) n);
            for (int trial = 0; trial < 64; ++trial) {
                if (!fill(t, w, 4 * blocks, rng)) {
                    std::printf("cpu_x4_test: %s has a four-row or several-token kernel; fill() does not know its blocks\n", ti->name);
                    return 1;
                }
                for (auto& v : x) v = nd(rng) * (trial % 4 == 0 ? 8.f : 1.f);
                act->fn(x.data(), a.data(), n);
                if (k.four) {
                    float four[4], one[4];
                    k.four(n, four, w.data(), row, a.data());
                    for (int r = 0; r < 4; ++r) k.one(n, one + r, w.data() + (size_t) r * row, a.data());
                    for (int r = 0; r < 4; ++r, ++values) differ += std::memcmp(four + r, one + r, sizeof(float)) != 0;
                }
                if (k.rows && trial % 8 == 0) {
                    // up to 9 tokens: a verify window of 8 and the token before it
                    const int m = 2 + trial / 8;
                    std::vector<uint8_t> as((size_t) m * a.size());
                    std::vector<const void*> ap((size_t) m);
                    for (int t2 = 0; t2 < m; ++t2) {
                        for (auto& v : x) v = nd(rng) * (t2 % 3 == 0 ? 8.f : 1.f);
                        act->fn(x.data(), as.data() + (size_t) t2 * a.size(), n);
                        ap[(size_t) t2] = as.data() + (size_t) t2 * a.size();
                    }
                    std::vector<float> got((size_t) m), want((size_t) m);
                    k.rows(n, m, got.data(), w.data(), ap.data());
                    for (int t2 = 0; t2 < m; ++t2) k.one(n, want.data() + t2, w.data(), ap[(size_t) t2]);
                    for (int t2 = 0; t2 < m; ++t2, ++rows_values)
                        rows_differ += std::memcmp(&got[(size_t) t2], &want[(size_t) t2], sizeof(float)) != 0;
                }
            }
        }
        ++checked;
        failed += differ != 0 || rows_differ != 0;
        std::printf("cpu_x4_test: %-8s four rows a call: %d of %d values differ; several tokens a row: %d of %d\n",
                    ti->name, differ, values, rows_differ, rows_values);
    }
    std::printf("cpu_x4_test: %d types with a four-row or several-token kernel, %s\n", checked, failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
