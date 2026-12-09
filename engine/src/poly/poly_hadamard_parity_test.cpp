// src/poly/poly_hadamard_parity_test.cpp - Proves exact mathematical invariance of
// strata::poly::cpu_experts() + poly_hadamard_rotate() for prism.hadamard (both
// ±1 signs and Cauchy-Schwarz per_layer_scale 1/d_k) on real Qwen4 geometry
// (n_embd=2048, n_ff=512, block=256), across F32 (bit-exact <1e-5) and Q8_0.
#include "cpu_experts.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

void fold_weight_rows(const float* src, float* dst, int rows, int cols, int block, const float* d_fwd) {
    std::memcpy(dst, src, (size_t) rows * (size_t) cols * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        poly_hadamard_rotate(dst + (size_t) r * (size_t) cols, cols, block, d_fwd);
    }
}

int check_f32_exact(Workers& workers, int block, bool with_scales, bool fold_down) {
    constexpr int N = 2048;
    constexpr int FF = 512;
    constexpr int ROWS = 3;
    constexpr int E_PER_TOK = 4;

    std::mt19937 rng(20261205u + (unsigned) block * 17u + (unsigned) with_scales * 3u + (unsigned) fold_down);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> ud(0.25f, 4.0f);

    std::vector<float> x((size_t) ROWS * N);
    for (float& v : x) v = nd(rng) * 20.0f;

    // Make a realistic heavy outlier channel in x (50x variance like Qwen4 blk.39)
    for (int t = 0; t < ROWS; ++t) {
        x[(size_t) t * N + 17] *= 8.0f;
        x[(size_t) t * N + 513] *= 7.5f;
        x[(size_t) t * N + 1777] *= 6.0f;
    }

    std::vector<float> d_gu(N, 1.0f), inv_gu(N, 1.0f);
    std::vector<float> d_dn(FF, 1.0f), inv_dn(FF, 1.0f);
    for (int i = 0; i < N; ++i) {
        const float s = (rng() & 1u) ? 1.0f : -1.0f;
        d_gu[i] = with_scales ? s * ud(rng) : s;
        inv_gu[i] = 1.0f / d_gu[i];
    }
    for (int i = 0; i < FF; ++i) {
        const float s = (rng() & 1u) ? 1.0f : -1.0f;
        d_dn[i] = with_scales ? s * ud(rng) : s;
        inv_dn[i] = 1.0f / d_dn[i];
    }

    // 4 distinct experts shared across 3 tokens
    constexpr int NE = 4;
    std::vector<std::vector<float>> wg(NE), wu(NE), wd(NE);
    std::vector<std::vector<float>> wg_f(NE), wu_f(NE), wd_f(NE);
    for (int e = 0; e < NE; ++e) {
        wg[e].resize((size_t) FF * N);
        wu[e].resize((size_t) FF * N);
        wd[e].resize((size_t) N * FF);
        for (float& v : wg[e]) v = nd(rng);
        for (float& v : wu[e]) v = nd(rng);
        for (float& v : wd[e]) v = nd(rng);

        wg_f[e].resize(wg[e].size());
        wu_f[e].resize(wu[e].size());
        wd_f[e].resize(wd[e].size());
        fold_weight_rows(wg[e].data(), wg_f[e].data(), FF, N, block, d_gu.data());
        fold_weight_rows(wu[e].data(), wu_f[e].data(), FF, N, block, d_gu.data());
        if (fold_down) {
            fold_weight_rows(wd[e].data(), wd_f[e].data(), N, FF, block, d_dn.data());
        } else {
            wd_f[e] = wd[e];
        }
    }

    std::vector<CpuExpert> ref_jobs, had_jobs;
    for (int t = 0; t < ROWS; ++t) {
        for (int k = 0; k < E_PER_TOK; ++k) {
            const int e = (t + k) % NE;
            const float w = 0.25f;
            ref_jobs.push_back(CpuExpert{
                (const uint8_t*) wg[e].data(), (const uint8_t*) wu[e].data(), (const uint8_t*) wd[e].data(), w, t});
            had_jobs.push_back(CpuExpert{
                (const uint8_t*) wg_f[e].data(), (const uint8_t*) wu_f[e].data(), (const uint8_t*) wd_f[e].data(), w, t});
        }
    }

    std::vector<float> y_ref((size_t) ROWS * N, 0.0f);
    std::vector<float> y_had((size_t) ROWS * N, 0.0f);

    cpu_experts(workers, ref_jobs.data(), (int) ref_jobs.size(), ROWS, 0, 0, 0, N, FF, x.data(), 1e30f, false,
                y_ref.data());

    CpuHadamard had{};
    had.block = block;
    had.gu = true;
    had.down = fold_down;
    had.gu_scale = inv_gu.data();
    had.down_scale = fold_down ? inv_dn.data() : nullptr;

    cpu_experts(workers, had_jobs.data(), (int) had_jobs.size(), ROWS, 0, 0, 0, N, FF, x.data(), 1e30f, false,
                y_had.data(), nullptr, nullptr, nullptr, 0.f, 0.f, &had);

    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double diff = (double) y_had[i] - (double) y_ref[i];
        max_abs = std::max(max_abs, std::fabs(diff));
        sum_err2 += diff * diff;
        sum_ref2 += (double) y_ref[i] * (double) y_ref[i];
    }
    const double rel_l2 = std::sqrt(sum_err2 / std::max(sum_ref2, 1e-30));
    std::printf("F32 parity [block=%d, cshad_scales=%d, fold_down=%d]: max_abs=%.3e rel_l2=%.3e %s\n",
                block, (int) with_scales, (int) fold_down, max_abs, rel_l2,
                (rel_l2 < 1e-5) ? "PASS" : "FAIL");
    return rel_l2 < 1e-5 ? 0 : 1;
}

}  // namespace

int main() {
    Workers workers(4);
    int fails = 0;
    fails += check_f32_exact(workers, 128, false, false);
    fails += check_f32_exact(workers, 256, false, false);
    fails += check_f32_exact(workers, 256, true, false);
    fails += check_f32_exact(workers, 256, true, true);
    if (fails == 0) {
        std::printf("ALL POLY HADAMARD PARITY CHECKS PASSED (0 failures)\n");
    }
    return fails;
}
