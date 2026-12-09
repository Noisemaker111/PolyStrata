// tests/quant/moe_uses_bench.cpp - what a CPU routed expert costs when several tokens of one call use it.
//
// A speculative verify window or a batch of chats sends m tokens through a layer; an expert two of them pick is read
// once and multiplied m times.  This times cpu_experts() on Qwen4-35B-A3B's shape (n_embd 2048, n_ff 512) with
// `--experts K` distinct experts per call, every one used by each of `--uses m` tokens, streaming from a pool larger
// than the last-level cache, so the time per expert against m shows whether the products or the reads are the wall.
//   moe_uses_bench [--threads N] [--experts K] [--pool-mb M] [--reps R] [--gu IQ4_XS|Q4_K|Q5_K|Q6_K|Q8_0] [--down ...]
//                  [--gap-us G] [--uses 1,2,3]
// --gap-us G waits G microseconds between calls (the caller spinning, as a decode step waits for the card's router),
// so the workers go idle between layers as they do in a live answer; the time and GB/s count the calls alone.
#include "cpu_experts.hpp"

#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;

namespace {

Q::Type type_named(const std::string& s) {
    if (s == "Q4_K") return Q::Type::Q4_K;
    if (s == "Q5_K") return Q::Type::Q5_K;
    if (s == "Q6_K") return Q::Type::Q6_K;
    if (s == "Q8_0") return Q::Type::Q8_0;
    return Q::Type::IQ4_XS;
}

// random bits with a small normal half where each format keeps its scale, so no product overflows
void fill(Q::Type t, std::vector<uint8_t>& buf, int blocks, std::mt19937& rng) {
    for (uint8_t& b : buf) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    auto half = [&]() { return (uint16_t) (((rng() & 1u) << 15) | ((10u + rng() % 5u) << 10) | (rng() & 0x3ffu)); };
    for (int i = 0; i < blocks; ++i) {
        uint8_t* p = buf.data() + (size_t) i * ti->bytes;
        uint16_t h = half(), h2 = half();
        switch (t) {
        case Q::Type::IQ4_XS:
        case Q::Type::Q8_0: std::memcpy(p, &h, 2); break;
        case Q::Type::Q4_K:
        case Q::Type::Q5_K: std::memcpy(p, &h, 2), std::memcpy(p + 2, &h2, 2); break;
        case Q::Type::Q6_K: std::memcpy(p + ti->bytes - 2, &h, 2); break;
        default: break;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n_embd = 2048, n_ff = 512, threads = 12, k = 16, pool_mb = 512, reps = 5;
    int gap_us = 0;
    std::vector<int> uses_list = {1, 2, 3, 4, 6, 8};
    std::string gu = "IQ4_XS", down = "IQ4_XS";
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads") threads = std::atoi(argv[++i]);
        else if (a == "--experts") k = std::atoi(argv[++i]);
        else if (a == "--pool-mb") pool_mb = std::atoi(argv[++i]);
        else if (a == "--reps") reps = std::atoi(argv[++i]);
        else if (a == "--gu") gu = argv[++i];
        else if (a == "--down") down = argv[++i];
        else if (a == "--gap-us") gap_us = std::atoi(argv[++i]);
        else if (a == "--uses") {
            uses_list.clear();
            for (const char* p = argv[++i]; *p;) {
                uses_list.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p) ++p;
            }
        }
    }
    const Q::Type tg = type_named(gu), td = type_named(down);
    const size_t gu_row = Q::row_bytes((int) tg, n_embd), d_row = Q::row_bytes((int) td, n_ff);
    const size_t g_bytes = (size_t) n_ff * gu_row, d_bytes = (size_t) n_embd * d_row;
    const size_t exp_bytes = 2 * g_bytes + d_bytes;
    const int pool = std::max(4 * k, (int) (((size_t) pool_mb << 20) / exp_bytes)) / k * k;

    std::mt19937 rng(20261205u);
    std::vector<uint8_t> one(exp_bytes);
    fill(tg, one, (int) (2 * g_bytes / Q::type_info((int) tg)->bytes), rng);
    {
        std::vector<uint8_t> d(d_bytes);
        fill(td, d, (int) (d_bytes / Q::type_info((int) td)->bytes), rng);
        std::memcpy(one.data() + 2 * g_bytes, d.data(), d_bytes);
    }
    std::vector<uint8_t> weights((size_t) pool * exp_bytes);
    for (int e = 0; e < pool; ++e) std::memcpy(weights.data() + (size_t) e * exp_bytes, one.data(), exp_bytes);

    P::Workers workers(threads);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::printf("moe_uses_bench: gu=%s down=%s embd=%d ff=%d threads=%d experts/call=%d pool=%d (%.0f MiB) gap=%d us isa=%s\n",
                gu.c_str(), down.c_str(), n_embd, n_ff, threads, k, pool, (double) pool * exp_bytes / 1048576.0, gap_us,
                Q::isa_name(Q::best_isa()));
    std::printf("%5s | %10s %10s %8s\n", "uses", "us/call", "us/expert", "GB/s");
    volatile float sink = 0.f;
    for (int m : uses_list) {
        std::vector<float> x((size_t) m * n_embd), out((size_t) m * n_embd);
        for (float& v : x) v = nd(rng);
        std::vector<P::CpuExpert> jobs((size_t) m * k);
        auto pass = [&]() {
            double busy = 0.0;
            for (int c = 0; c < pool / k; ++c) {
                if (gap_us > 0) {
                    const auto g0 = std::chrono::steady_clock::now();
                    while (std::chrono::steady_clock::now() - g0 < std::chrono::microseconds(gap_us)) {
                    }
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (int t = 0; t < m; ++t)
                    for (int j = 0; j < k; ++j) {
                        const uint8_t* w = weights.data() + (size_t) (c * k + j) * exp_bytes;
                        P::CpuExpert& e = jobs[(size_t) t * k + j];
                        e = P::CpuExpert{};
                        e.gate = w, e.up = w + g_bytes, e.down = w + 2 * g_bytes;
                        e.weight = 1.f / (float) k, e.row = t;
                    }
                P::cpu_experts(workers, jobs.data(), m * k, m, (int) tg, (int) tg, (int) td, n_embd, n_ff, x.data(),
                               1e9f, false, out.data());
                sink = sink + out[0];
                busy += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            }
            return busy / (double) (pool / k);
        };
        pass();
        std::vector<double> v;
        for (int r = 0; r < reps; ++r) v.push_back(pass());
        std::sort(v.begin(), v.end());
        const double us = v[(size_t) reps / 2];
        std::printf("%5d | %10.1f %10.2f %8.1f\n", m, us, us / k, (double) k * exp_bytes / (us * 1e3));
    }
    return 0;
}
