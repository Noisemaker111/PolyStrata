// src/poly/exl3_mul1.cpp - EXL3 mul1 on the CPU (scalar definition + AVX2 kernel) and the safetensors loader.
// The format is in exl3_mul1.hpp.
#include "exl3_mul1.hpp"

#include "cpu_experts.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "../image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define EXL3_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <immintrin.h>
#else
#define EXL3_X86 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define EXL3_AVX2
#define EXL3_INLINE __forceinline
#else
#define EXL3_AVX2 __attribute__((target("avx2,fma,f16c")))
#define EXL3_INLINE inline __attribute__((always_inline))
#endif

namespace strata::poly::exl3 {

// ---- format ------------------------------------------------------------------------------------------------------

bool shape_ok(int k, int n, int k2, std::string* err) {
    auto bad = [&](const char* m) { if (err) *err = m; return false; };
    if (k <= 0 || n <= 0 || k % 128 || n % 128) return bad("k and n must be positive multiples of 128");
    const bool integer = k2 >= 2 && k2 <= 16 && k2 % 2 == 0;
    const bool half = k2 == 3 || k2 == 5 || k2 == 7;
    if (!integer && !half) return bad("bitrate must be 1..8 or 1.5 / 2.5 / 3.5");
    return true;
}

const std::array<uint16_t, 256>& tile_perm() {
    static const std::array<uint16_t, 256> p = [] {
        std::array<uint16_t, 256> q{};
        for (int t = 0; t < 32; ++t) {
            const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
            const int c0 = t / 4, c1 = c0 + 8;
            const int v[8] = {r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                              r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1};
            for (int j = 0; j < 8; ++j) q[(size_t) (t * 8 + j)] = (uint16_t) v[j];
        }
        return q;
    }();
    return p;
}

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {   // subnormal: m * 2^-24
            float f = (float) m * 5.9604644775390625e-8f;
            std::memcpy(&bits, &f, 4);
            bits |= s;
        }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t s = (uint16_t) ((x >> 16) & 0x8000);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (s | 0x7c00 | (ax > 0x7f800000u ? 0x200 : 0));
    if (ax >= 0x477ff000u) return (uint16_t) (s | 0x7c00);            // rounds past 65504
    if (ax < 0x38800000u) {                                           // below 2^-14: subnormal or zero
        float a;
        std::memcpy(&a, &ax, 4);
        const float q = a * 16777216.0f;                              // in units of 2^-24, exact
        return (uint16_t) (s | (uint16_t) std::nearbyint(q));        // default rounding mode: nearest even
    }
    const uint32_t mant = ax & 0x7fffff, exp = (ax >> 23) - 112;
    uint32_t h = (exp << 10) | (mant >> 13);
    const uint32_t rest = mant & 0x1fff;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) ++h;           // carries into the exponent correctly
    return (uint16_t) (s | h);
}

namespace {
// The fma's exact sum fits fp32 (both products and the bias are integers times 2^-18 below 2^22), so one fp32 fma
// rounded once to fp16 is the fp16 fma.
constexpr float kInv = 1774.0f / 262144.0f;   // fp16 0x1eee
constexpr float kBias = -1329.0f / 128.0f;     // fp16 0xc931
float k_inv() { return kInv; }
float k_bias() { return kBias; }

uint32_t bytesum(uint32_t x) { return (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24); }

struct Codebook {
    std::array<uint16_t, 1021> by_sum;   ///< fp16 bits for byte sums 0..1020
    Codebook() {
        for (int s = 0; s <= 1020; ++s) by_sum[(size_t) s] = float_to_half(std::fma((float) (1024 + s), k_inv(), k_bias()));
    }
};
const Codebook& codebook() { static const Codebook c; return c; }
}  // namespace

uint16_t decode_half(uint16_t state) { return codebook().by_sum[bytesum((uint32_t) state * kMul1Mult)]; }
float decode(uint16_t state) { return half_to_float(decode_half(state)); }

namespace {
inline uint32_t word(const uint16_t* tile, int i) {
    uint32_t v;
    std::memcpy(&v, tile + 2 * i, 4);
    return v;
}
inline int state_end(int k2, int t) { return (((t + 1) * k2) >> 1) + 128 * k2; }
}  // namespace

uint16_t tile_state(const uint16_t* tile, int k2, int t) {
    const int nw = tile_words(k2);
    const int b1 = state_end(k2, t), b0 = b1 - 16;
    const int shift = ((b1 - 1) / 32 + 1) * 32 - b1;
    const uint64_t merged = ((uint64_t) word(tile, (b0 / 32) % nw) << 32) | word(tile, ((b1 - 1) / 32) % nw);
    return (uint16_t) (merged >> shift);
}

void dequant_inner(const Mul1Matrix& w, float* out) {
    const auto& perm = tile_perm();
    const int kt = w.k / 16, nt = w.n / 16;
    for (int i = 0; i < kt; ++i)
        for (int j = 0; j < nt; ++j) {
            const uint16_t* tile = w.trellis + ((size_t) i * nt + j) * tile_u16(w.k2);
            for (int t = 0; t < 256; ++t) {
                const int rc = perm[(size_t) t];
                out[(size_t) (i * 16 + rc / 16) * w.n + j * 16 + rc % 16] = decode(tile_state(tile, w.k2, t));
            }
        }
}

#if EXL3_X86
namespace { void had128_avx2(float* v, int len, const uint16_t* pre, const uint16_t* post); }
#endif

void had128(float* v, int len, const uint16_t* pre, const uint16_t* post) {
#if EXL3_X86
    if (cpu_has_avx2()) return had128_avx2(v, len, pre, post);
#endif
    if (pre)
        for (int i = 0; i < len; ++i) v[i] *= half_to_float(pre[i]);
    for (int b = 0; b < len; b += 128) {
        float* p = v + b;
        for (int width = 1; width < 128; width *= 2)
            for (int base = 0; base < 128; base += 2 * width)
                for (int i = 0; i < width; ++i) {
                    const float a = p[base + i], c = p[base + width + i];
                    p[base + i] = a + c;
                    p[base + width + i] = a - c;
                }
        for (int i = 0; i < 128; ++i) p[i] *= kHadScale;
    }
    if (post)
        for (int i = 0; i < len; ++i) v[i] *= half_to_float(post[i]);
}

bool cpu_has_avx2() {
    static const bool ok = [] {
#if !EXL3_X86
        return false;
#elif defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        const bool osx = (r[2] >> 27) & 1, fma = (r[2] >> 12) & 1, f16c = (r[2] >> 29) & 1, avx = (r[2] >> 28) & 1;
        if (!(osx && fma && f16c && avx)) return false;
        if ((_xgetbv(0) & 6) != 6) return false;
        __cpuidex(r, 7, 0);
        return ((r[1] >> 5) & 1) != 0;
#else
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }();
    return ok;
}

// ---- CPU product -------------------------------------------------------------------------------------------------
//
// One task per column tile streams its k tiles top to bottom.  Lane group L of a tile (states 8L..8L+7) holds rows
// r0, r0+1, r0+8, r0+9 (r0 = 2 (L % 4)) of columns c0 = L / 4 and c0 + 8; decoded as the dword order
// [s0 s4 s1 s5 s2 s6 s3 s7] its 8 values meet a per-token activation pattern [x r0, x r0, x r0+1, x r0+1, ...] and sum
// into accumulator c0 (even dwords column c0, odd ones c0 + 8).  No scatter, one fma per 8 weights per token.

namespace {

/// Where a lane group's 64-bit window comes from: bits [E - 64, E) of the ring, E the end of the group's last state.
struct Group {
    uint8_t w0, w1, w2, r;   ///< words (E/32 - 2, -1, 0) mod the tile, and E % 32
};

struct Plan {
    int k2 = 0;
    bool one_window = false;          ///< all 8 states of a lane group in one 64-bit window (k2 <= 12)
    std::array<Group, 64> g{};        ///< one_window: lane groups 0..31; else half groups 0..63 (4 states each)
    alignas(32) int64_t shift_lo[4];  ///< states 0..3 of a lane group (or of a half group)
    alignas(32) int64_t shift_hi[4];  ///< states 4..7 (one_window only)
};

Group make_group(int k2, int end) {
    const int nw = tile_words(k2), q = end >> 5;
    return {(uint8_t) ((q - 2) % nw), (uint8_t) ((q - 1) % nw), (uint8_t) (q % nw), (uint8_t) (end & 31)};
}

const Plan& plan(int k2) {
    static const std::array<std::unique_ptr<Plan>, 17> plans = [] {
        std::array<std::unique_ptr<Plan>, 17> a;
        for (int k2v = 2; k2v <= 16; ++k2v) {
            auto p = std::make_unique<Plan>();
            p->k2 = k2v;
            p->one_window = state_end(k2v, 7) - state_end(k2v, 0) + 16 <= 64;
            if (p->one_window) {
                for (int L = 0; L < 32; ++L) p->g[(size_t) L] = make_group(k2v, state_end(k2v, 8 * L + 7));
                for (int j = 0; j < 4; ++j) {
                    p->shift_lo[j] = state_end(k2v, 7) - state_end(k2v, j);
                    p->shift_hi[j] = state_end(k2v, 7) - state_end(k2v, 4 + j);
                }
            } else {
                for (int h = 0; h < 64; ++h) p->g[(size_t) h] = make_group(k2v, state_end(k2v, 4 * h + 3));
                for (int j = 0; j < 4; ++j) p->shift_lo[j] = state_end(k2v, 3) - state_end(k2v, j);
            }
            a[(size_t) k2v] = std::move(p);
        }
        return a;
    }();
    return *plans[(size_t) k2];
}

#if EXL3_X86
EXL3_INLINE uint64_t window(const uint32_t* w, const Group& g) {
    const uint64_t hi = ((uint64_t) w[g.w0] << 32) | w[g.w1];
    return (hi << g.r) | ((uint64_t) w[g.w2] >> (32 - g.r));
}

/// The 8 values of lane group L of a tile, in dword order [s0 s4 s1 s5 s2 s6 s3 s7].
EXL3_AVX2 EXL3_INLINE __m256 lane_values(const uint32_t* w, const Plan& p, int L, __m256i slo, __m256i shi) {
    __m256i a, b;
    if (p.one_window) {
        const __m256i v = _mm256_set1_epi64x((long long) window(w, p.g[(size_t) L]));
        a = _mm256_srlv_epi64(v, slo);
        b = _mm256_srlv_epi64(v, shi);
    } else {
        a = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) window(w, p.g[(size_t) (2 * L)])), slo);
        b = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) window(w, p.g[(size_t) (2 * L + 1)])), slo);
    }
    __m256i s = _mm256_blend_epi32(a, _mm256_slli_epi64(b, 32), 0xaa);
    s = _mm256_and_si256(s, _mm256_set1_epi32(0xffff));
    const __m256i x = _mm256_mullo_epi32(s, _mm256_set1_epi32((int) kMul1Mult));
    const __m256i pair = _mm256_maddubs_epi16(x, _mm256_set1_epi8(1));        // u8 x 1 pair sums, <= 510
    const __m256i sum = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));        // byte sum per dword
    const __m256 h = _mm256_cvtepi32_ps(_mm256_add_epi32(sum, _mm256_set1_epi32(1024)));
    const __m256 f = _mm256_fmadd_ps(h, _mm256_set1_ps(kInv), _mm256_set1_ps(kBias));
    return _mm256_cvtph_ps(_mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
}

#endif  // EXL3_X86

/// Scalar twin of lane_values (same dword order), for CPUs without AVX2 and as the test's reference.
inline void lane_values_scalar(const uint16_t* tile, int k2, int L, float v[8]) {
    static const int order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for (int d = 0; d < 8; ++d) v[d] = decode(tile_state(tile, k2, 8 * L + order[d]));
}

/// Activation pattern of a token for one k tile: pat[q][d] = x[16 kt + r0 + {0,0,1,1,8,8,9,9}[d]], r0 = 2q.
void make_patterns(const float* xh, int k, float* pat) {
    static const int off[8] = {0, 0, 1, 1, 8, 8, 9, 9};
    for (int kt = 0; kt < k / 16; ++kt)
        for (int q = 0; q < 4; ++q)
            for (int d = 0; d < 8; ++d) pat[((size_t) kt * 4 + q) * 8 + d] = xh[kt * 16 + 2 * q + off[d]];
}

constexpr int kTokChunk = 8;

#if EXL3_X86
EXL3_AVX2 inline void store_columns(const __m256 acc[8], float* out) {
    for (int c = 0; c < 8; ++c) {
        alignas(32) float a[8];
        _mm256_store_ps(a, acc[c]);
        out[c] = (a[0] + a[2]) + (a[4] + a[6]);
        out[c + 8] = (a[1] + a[3]) + (a[5] + a[7]);
    }
}

/// One token: the accumulators stay in registers.
EXL3_AVX2 void column_tile_avx2_m1(const Mul1Matrix& w, int nt, const float* pat, float* yi) {
    const Plan& p = plan(w.k2);
    const __m256i slo = _mm256_load_si256((const __m256i*) p.shift_lo);
    const __m256i shi = _mm256_load_si256((const __m256i*) p.shift_hi);
    const int kts = w.k / 16, nts = w.n / 16;
    const size_t stride = (size_t) nts * tile_u16(w.k2);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    const uint16_t* tile = w.trellis + (size_t) nt * tile_u16(w.k2);
    for (int kt = 0; kt < kts; ++kt, tile += stride, pat += 32) {
        const uint32_t* words = reinterpret_cast<const uint32_t*>(tile);
        if (kt + 4 < kts) _mm_prefetch((const char*) (tile + 4 * stride), _MM_HINT_T0);
        const __m256 x0 = _mm256_loadu_ps(pat), x1 = _mm256_loadu_ps(pat + 8);
        const __m256 x2 = _mm256_loadu_ps(pat + 16), x3 = _mm256_loadu_ps(pat + 24);
#define EXL3_COL(acc, c)                                                              \
        acc = _mm256_fmadd_ps(lane_values(words, p, 4 * (c) + 0, slo, shi), x0, acc); \
        acc = _mm256_fmadd_ps(lane_values(words, p, 4 * (c) + 1, slo, shi), x1, acc); \
        acc = _mm256_fmadd_ps(lane_values(words, p, 4 * (c) + 2, slo, shi), x2, acc); \
        acc = _mm256_fmadd_ps(lane_values(words, p, 4 * (c) + 3, slo, shi), x3, acc);
        EXL3_COL(a0, 0) EXL3_COL(a1, 1) EXL3_COL(a2, 2) EXL3_COL(a3, 3)
        EXL3_COL(a4, 4) EXL3_COL(a5, 5) EXL3_COL(a6, 6) EXL3_COL(a7, 7)
#undef EXL3_COL
    }
    const __m256 acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    store_columns(acc, yi + nt * 16);
}

EXL3_AVX2 void column_tile_avx2(const Mul1Matrix& w, int nt, const float* pat, int m, float* yi) {
    const int kts = w.k / 16, nts = w.n / 16;
    const size_t pat_tok = (size_t) kts * 32;
    if (m == 1) return column_tile_avx2_m1(w, nt, pat, yi);
    const Plan& p = plan(w.k2);
    const __m256i slo = _mm256_load_si256((const __m256i*) p.shift_lo);
    const __m256i shi = _mm256_load_si256((const __m256i*) p.shift_hi);
    for (int t0 = 0; t0 < m; t0 += kTokChunk) {
        const int mc = std::min(kTokChunk, m - t0);
        __m256 acc[kTokChunk][8];
        for (int t = 0; t < mc; ++t)
            for (int c = 0; c < 8; ++c) acc[t][c] = _mm256_setzero_ps();
        for (int kt = 0; kt < kts; ++kt) {
            const uint16_t* tile = w.trellis + ((size_t) kt * nts + nt) * tile_u16(w.k2);
            const uint32_t* words = reinterpret_cast<const uint32_t*>(tile);
            if (kt + 2 < kts)
                _mm_prefetch((const char*) (w.trellis + ((size_t) (kt + 2) * nts + nt) * tile_u16(w.k2)), _MM_HINT_T0);
            {
                __m256 v[32];
                for (int L = 0; L < 32; ++L) v[L] = lane_values(words, p, L, slo, shi);
                for (int t = 0; t < mc; ++t) {
                    const float* pp = pat + (size_t) (t0 + t) * pat_tok + (size_t) kt * 32;
                    const __m256 x0 = _mm256_loadu_ps(pp), x1 = _mm256_loadu_ps(pp + 8);
                    const __m256 x2 = _mm256_loadu_ps(pp + 16), x3 = _mm256_loadu_ps(pp + 24);
                    for (int c = 0; c < 8; ++c) {
                        __m256 a = acc[t][c];
                        a = _mm256_fmadd_ps(v[4 * c + 0], x0, a);
                        a = _mm256_fmadd_ps(v[4 * c + 1], x1, a);
                        a = _mm256_fmadd_ps(v[4 * c + 2], x2, a);
                        a = _mm256_fmadd_ps(v[4 * c + 3], x3, a);
                        acc[t][c] = a;
                    }
                }
            }
        }
        for (int t = 0; t < mc; ++t) store_columns(acc[t], yi + (size_t) (t0 + t) * w.n + nt * 16);
    }
}

#else
void column_tile_avx2(const Mul1Matrix&, int, const float*, int, float*) { std::abort(); }   // cpu_has_avx2() is false
#endif  // EXL3_X86

void column_tile_scalar(const Mul1Matrix& w, int nt, const float* pat, int m, float* yi) {
    const int kts = w.k / 16, nts = w.n / 16;
    const size_t pat_tok = (size_t) kts * 32;
    std::vector<float> acc((size_t) m * 64, 0.f);
    float v[32][8];
    for (int kt = 0; kt < kts; ++kt) {
        const uint16_t* tile = w.trellis + ((size_t) kt * nts + nt) * tile_u16(w.k2);
        for (int L = 0; L < 32; ++L) lane_values_scalar(tile, w.k2, L, v[L]);
        for (int t = 0; t < m; ++t) {
            const float* pp = pat + (size_t) t * pat_tok + (size_t) kt * 32;
            for (int L = 0; L < 32; ++L)
                for (int d = 0; d < 8; ++d) {
                    float& a = acc[(size_t) t * 64 + (L >> 2) * 8 + d];
                    a = std::fma(v[L][d], pp[(L & 3) * 8 + d], a);
                }
        }
    }
    for (int t = 0; t < m; ++t)
        for (int c = 0; c < 8; ++c) {
            const float* a = &acc[(size_t) t * 64 + c * 8];
            yi[(size_t) t * w.n + nt * 16 + c] = (a[0] + a[2]) + (a[4] + a[6]);
            yi[(size_t) t * w.n + nt * 16 + c + 8] = (a[1] + a[3]) + (a[5] + a[7]);
        }
}

// ---- Int16 kernel ----------------------------------------------------------------------------------------------
//
// A weight is fp16(a (1024 + s) + bias), s the byte sum of state * kMul1Mult; without the fp16 rounding that is
// a s + c.  So y_j = a sum_i x_i s_ij + c sum_i x_i, and with x_i = q_i scale (q int16 per 128-block) the first sum is
// integers.  Everything runs in 16-bit lanes, 16 weights a register: a state is cut from the tile's bytes by two
// vpshufb and a 16-bit multiply pair (x << o by vpmullw, y >> (8 - o) by vpmulhuw: the RAM-bound part of the 3900X
// does integer multiplies at one a cycle and variable 32-bit shifts at one in two, so 16-bit multiplies are the
// cheapest shifter), its product with kMul1Mult mod 2^32 is three 16-bit multiplies (low and high halves), the four
// bytes are summed by masks, vpshufb and adds, and vpmaddwd meets two weights of one column with their two
// activations.  4 x 1020 x 32767 a lane a k tile and 8 tiles a block stay under 2^31.  At 4 bits a state is 4
// nibbles of the stream: an odd position's state is two whole bytes, and the even one before it that state shifted
// by a nibble with one more nibble on top, so no multiply cuts them.
//
// Every tile offset and mask is known at compile time (a kernel per rate): read from a table at run time, the
// source word's index made each load wait for another load and the kernel ran at half the speed (3900X, measured).

constexpr float kA = 1774.0f / 262144.0f;
constexpr float kC = 1024.0f * 1774.0f / 262144.0f - 1329.0f / 128.0f;

constexpr int cfloor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

/// Generic rate.  Register r of a tile holds lane groups 2r (low 128 bits) and 2r + 1 (high), states j = 0 2 1 3 4 6 5 7
/// of a group in the 16-bit lanes of its half: the pairs vpmaddwd sums are one column each, and their rows (r0 r0+8),
/// (r0+1 r0+9) are the dwords of a k tile's rows interleaved with the rows 8 below (make_int_acts).
struct GPlan {
    int src[32] = {};   ///< first tile word of lane group L's 16 source bytes (below 0: from the ring's end)
    uint8_t mx[16][32] = {}, my[16][32] = {};   ///< vpshufb: x = bytes (B0 B1), y = (B1 B2) of the state's 3
    uint16_t ux[16][16] = {}, uy[16][16] = {};  ///< 2^o, 2^(8 + o): the state is x << o | y >> (8 - o)
    bool ok = true;
};
constexpr int kGLane[8] = {0, 2, 1, 3, 4, 6, 5, 7};   ///< state j of a lane group -> its 16-bit lane
constexpr GPlan make_gplan(int k2) {
    GPlan p;
    const int nw = tile_words(k2);
    for (int L = 0; L < 32; ++L) {
        int lo = 1 << 30;
        for (int j = 0; j < 8; ++j) {
            const int start = cfloor_div((((8 * L + j + 1) * k2) >> 1) - 16, 8) * 8;   // unwrapped ring bits
            lo = start < lo ? start : lo;
        }
        int o = cfloor_div(lo, 32);
        if (o >= 0 && o + 4 > nw) o = nw - 4;
        if (o < -4) p.ok = false;
        p.src[L] = o;
        for (int j = 0; j < 8; ++j) {
            const int end = ((8 * L + j + 1) * k2) >> 1, pos = cfloor_div(end - 16, 8) * 8;
            const int off = end - 16 - pos, qb = pos / 8;   // pos is a multiple of 8
            auto rel = [&](int q) {   // ring byte q (MSB first, so bytes reversed within words) -> source byte
                const int wi = cfloor_div(q, 4), v = (wi - o) * 4 + 3 - (q - wi * 4);
                if (v < 0 || v > 15) p.ok = false;
                return (uint8_t) v;
            };
            const int r = L >> 1, lane = (L & 1) * 8 + kGLane[j];
            p.mx[r][2 * lane] = rel(qb + 1);
            p.mx[r][2 * lane + 1] = rel(qb);
            p.my[r][2 * lane] = off ? rel(qb + 2) : (uint8_t) 0x80;
            p.my[r][2 * lane + 1] = rel(qb + 1);
            p.ux[r][lane] = (uint16_t) (1u << off);
            p.uy[r][lane] = (uint16_t) (1u << (8 + off));
        }
    }
    return p;
}
template <int K2> struct GPlanOf {
    alignas(32) static constexpr GPlan p = make_gplan(K2);
    static_assert(p.ok, "a lane group's states must lie in 16 bytes of its tile");
};

/// 4 bits.  Column pair c's lane groups 4c..4c+3: O holds the odd states, groups 4c, 4c+1 in the low half and 4c+2,
/// 4c+3 in the high, each half (j 1 3 of its first group, j 1 3 of its second, then j 5 7 of each): dwords 0 1 of a
/// half are column c, 2 3 column c + 8, as in the generic order.  E holds the even state before each.  Low half from
/// tile word 4c - 1, high from 4c.
struct F4Plan {
    uint8_t mo[32] = {}, mw[32] = {};   ///< vpshufb: O's two bytes; the byte whose low nibble tops E's state
    bool ok = true;
};
constexpr F4Plan make_f4plan() {
    F4Plan p;
    for (int h = 0; h < 2; ++h)
        for (int i = 0; i < 8; ++i) {
            const int pr = i / 2, g = 2 * h + (pr & 1), j = (pr >= 2 ? 5 : 1) + 2 * (i & 1);
            const int t = 8 * g + j, base = h == 0 ? -1 : 0;   // t from 32 c
            auto rel = [&](int d) {   // ring byte 16 c + d
                const int wi = cfloor_div(d, 4), v = (wi - base) * 4 + 3 - (d - wi * 4);
                if (v < 0 || v > 15) p.ok = false;
                return (uint8_t) v;
            };
            const int lane = 8 * h + i;
            p.mo[2 * lane] = rel(cfloor_div(t - 1, 2));
            p.mo[2 * lane + 1] = rel(cfloor_div(t - 3, 2));
            p.mw[2 * lane] = rel(cfloor_div(t - 5, 2));
            p.mw[2 * lane + 1] = 0x80;
        }
    return p;
}
struct F4PlanOf {
    alignas(32) static constexpr F4Plan p = make_f4plan();
    static_assert(p.ok, "a column pair's states must lie in its two 16-byte sources");
};

#if EXL3_X86
template <int O, int NW> EXL3_AVX2 EXL3_INLINE __m128i words16(const uint32_t* w) {
    if constexpr (O >= 0) return _mm_loadu_si128((const __m128i*) (w + O));
    else return _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) w), _mm_loadu_si128((const __m128i*) (w + NW - 4)), 4 * (4 + O));
}

template <int K2, int R> EXL3_AVX2 EXL3_INLINE __m256i g_states(const uint32_t* w) {
    constexpr const GPlan& P = GPlanOf<K2>::p;
    const __m256i src = _mm256_inserti128_si256(_mm256_castsi128_si256(words16<P.src[2 * R], tile_words(K2)>(w)),
                                                words16<P.src[2 * R + 1], tile_words(K2)>(w), 1);
    const __m256i x = _mm256_shuffle_epi8(src, _mm256_load_si256((const __m256i*) P.mx[R]));
    const __m256i y = _mm256_shuffle_epi8(src, _mm256_load_si256((const __m256i*) P.my[R]));
    return _mm256_or_si256(_mm256_mullo_epi16(x, _mm256_load_si256((const __m256i*) P.ux[R])),
                           _mm256_mulhi_epu16(y, _mm256_load_si256((const __m256i*) P.uy[R])));
}

template <int C> EXL3_AVX2 EXL3_INLINE void f4_states(const uint32_t* w, __m256i& o, __m256i& e) {
    const __m256i src = _mm256_inserti128_si256(_mm256_castsi128_si256(words16<4 * C - 1, 32>(w)), words16<4 * C, 32>(w), 1);
    o = _mm256_shuffle_epi8(src, _mm256_load_si256((const __m256i*) F4PlanOf::p.mo));
    const __m256i top = _mm256_shuffle_epi8(src, _mm256_load_si256((const __m256i*) F4PlanOf::p.mw));
    e = _mm256_or_si256(_mm256_srli_epi16(o, 4), _mm256_slli_epi16(top, 12));
}

struct Consts {
    __m256i mlo, mhi, ff, hi8;
};
EXL3_AVX2 EXL3_INLINE Consts consts() {
    return {_mm256_set1_epi16((short) (kMul1Mult & 0xffff)), _mm256_set1_epi16((short) (kMul1Mult >> 16)),
            _mm256_set1_epi16(0xff),
            _mm256_set_epi8(-128, 15, -128, 13, -128, 11, -128, 9, -128, 7, -128, 5, -128, 3, -128, 1,
                            -128, 15, -128, 13, -128, 11, -128, 9, -128, 7, -128, 5, -128, 3, -128, 1)};
}

/// Byte sums of 16 states * kMul1Mult mod 2^32.
EXL3_AVX2 EXL3_INLINE __m256i sums16(__m256i s, const Consts& k) {
    const __m256i lo = _mm256_mullo_epi16(s, k.mlo);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(s, k.mlo), _mm256_mullo_epi16(s, k.mhi));
    const __m256i a = _mm256_add_epi16(_mm256_and_si256(lo, k.ff), _mm256_and_si256(hi, k.ff));
    const __m256i b = _mm256_add_epi16(_mm256_shuffle_epi8(lo, k.hi8), _mm256_shuffle_epi8(hi, k.hi8));
    return _mm256_add_epi16(a, b);
}

/// A tile's 16 registers of byte sums: [2c] meets the tile's activations 0..15, [2c + 1] 16..31, both column pair c.
template <int K2> EXL3_AVX2 EXL3_INLINE void tile_sums(const uint32_t* w, const Consts& k, __m256i* s) {
    // Unrolled by hand: MSVC calls the lambda of a fold expression instead of inlining it (half the speed)
    if constexpr (K2 == 8) {
        __m256i o, e;
#define EXL3_F4(C) f4_states<C>(w, o, e), s[2 * C] = sums16(o, k), s[2 * C + 1] = sums16(e, k);
        EXL3_F4(0) EXL3_F4(1) EXL3_F4(2) EXL3_F4(3) EXL3_F4(4) EXL3_F4(5) EXL3_F4(6) EXL3_F4(7)
#undef EXL3_F4
    } else {
#define EXL3_G(R) s[R] = sums16(g_states<K2, R>(w), k);
        EXL3_G(0) EXL3_G(1) EXL3_G(2) EXL3_G(3) EXL3_G(4) EXL3_G(5) EXL3_G(6) EXL3_G(7)
        EXL3_G(8) EXL3_G(9) EXL3_G(10) EXL3_G(11) EXL3_G(12) EXL3_G(13) EXL3_G(14) EXL3_G(15)
#undef EXL3_G
    }
}

/// The 16 column sums of a tile's 8 registers (register c: column c in dwords 0 1 4 5, column c + 8 in 2 3 6 7), in
/// one fixed order of additions: every way the products are cut into tasks gives a column the same bits.
EXL3_AVX2 EXL3_INLINE void store_columns_int(const __m256* f, float* out) {
    __m128 h[8];
    for (int c = 0; c < 8; ++c) h[c] = _mm_add_ps(_mm256_castps256_ps128(f[c]), _mm256_extractf128_ps(f[c], 1));
    const __m128 x0 = _mm_hadd_ps(h[0], h[1]), x1 = _mm_hadd_ps(h[2], h[3]);   // [c, c+8, c+1, c+9]
    const __m128 x2 = _mm_hadd_ps(h[4], h[5]), x3 = _mm_hadd_ps(h[6], h[7]);
    _mm_storeu_ps(out, _mm_shuffle_ps(x0, x1, _MM_SHUFFLE(2, 0, 2, 0)));
    _mm_storeu_ps(out + 4, _mm_shuffle_ps(x2, x3, _MM_SHUFFLE(2, 0, 2, 0)));
    _mm_storeu_ps(out + 8, _mm_shuffle_ps(x0, x1, _MM_SHUFFLE(3, 1, 3, 1)));
    _mm_storeu_ps(out + 12, _mm_shuffle_ps(x2, x3, _MM_SHUFFLE(3, 1, 3, 1)));
}

template <int K2> EXL3_AVX2 EXL3_INLINE void prefetch_tile(const uint16_t* tile) {
    constexpr int bytes = tile_u16(K2) * 2;
    for (int l = 0; l < bytes; l += 64) _mm_prefetch((const char*) tile + l, _MM_HINT_T0);
    _mm_prefetch((const char*) tile + bytes - 1, _MM_HINT_T0);
}

/// block_product() for one rate.
template <int K2>
EXL3_AVX2 void block_product_k(const Mul1Matrix& w, int b0, int b1, int n0, int nc, const int16_t* pat,
                               const float* scale, int m, float* out, size_t ld_tok, size_t ld_blk) {
    constexpr int kAcc = 32;     // (token, column tile) accumulators held at once
    constexpr int kAhead = 4;    // tiles prefetched ahead by a task one or two tiles wide
    constexpr size_t tu = tile_u16(K2);
    const int kts = w.k / 16, nts = w.n / 16, blocks = kts / 8;
    const size_t pat_tok = (size_t) kts * 32;
    const Consts k = consts();
    for (int t0 = 0; t0 < m; t0 += kTokChunk) {
        const int mc = std::min(kTokChunk, m - t0), nj_max = kAcc / mc;
        for (int j0 = n0; j0 < n0 + nc; j0 += nj_max) {
            const int nj = std::min(nj_max, n0 + nc - j0);
            // A task a tile or two wide steps a whole row of tiles each k tile: the hardware prefetcher stops at the
            // page; wider ones read whole rows, which it follows (and a prefetch there measured slower)
            const bool narrow = nj <= 2;
            for (int b = b0; b < b1; ++b) {
                __m256i acc[kAcc][8];
                for (int i = 0; i < mc * nj; ++i)
                    for (int c = 0; c < 8; ++c) acc[i][c] = _mm256_setzero_si256();
                for (int kt = 8 * b; kt < 8 * b + 8; ++kt) {
                    const uint16_t* row = w.trellis + ((size_t) kt * nts + j0) * tu;
                    if (narrow && kt + kAhead < kts)
                        for (int j = 0; j < nj; ++j) prefetch_tile<K2>(row + (size_t) kAhead * nts * tu + j * tu);
                    for (int j = 0; j < nj; ++j) {
                        __m256i s[16];
                        tile_sums<K2>(reinterpret_cast<const uint32_t*>(row + j * tu), k, s);
                        for (int t = 0; t < mc; ++t) {
                            const int16_t* pp = pat + (size_t) (t0 + t) * pat_tok + (size_t) kt * 32;
                            const __m256i x0 = _mm256_loadu_si256((const __m256i*) pp);
                            const __m256i x1 = _mm256_loadu_si256((const __m256i*) (pp + 16));
                            __m256i* a = acc[t * nj + j];
                            for (int c = 0; c < 8; ++c)
                                a[c] = _mm256_add_epi32(a[c], _mm256_add_epi32(_mm256_madd_epi16(s[2 * c], x0),
                                                                               _mm256_madd_epi16(s[2 * c + 1], x1)));
                        }
                    }
                }
                for (int t = 0; t < mc; ++t) {
                    const __m256 sc = _mm256_set1_ps(scale[(size_t) (t0 + t) * blocks + b]);
                    for (int j = 0; j < nj; ++j) {
                        __m256 f[8];
                        for (int c = 0; c < 8; ++c) f[c] = _mm256_mul_ps(_mm256_cvtepi32_ps(acc[t * nj + j][c]), sc);
                        float* o = out + (size_t) (t0 + t) * ld_tok + (size_t) b * ld_blk + (size_t) (j0 + j) * 16;
                        if (ld_blk || b == b0) store_columns_int(f, o);
                        else {
                            alignas(16) float sum[16];
                            store_columns_int(f, sum);
                            for (int i = 0; i < 16; ++i) o[i] += sum[i];
                        }
                    }
                }
            }
        }
    }
}

/// Int16 products of k-blocks [b0, b1) (8 k tiles each) for column tiles [n0, n0 + nc) and m tokens (activations from
/// make_int_acts, token after token).  Block b's sums for token t go to out + t ld_tok + b ld_blk; with ld_blk 0 the
/// blocks add up in order there instead (the first one stored).  No bias: finish_int() adds it.
void block_product(const Mul1Matrix& w, int b0, int b1, int n0, int nc, const int16_t* pat, const float* scale, int m,
                   float* out, size_t ld_tok, size_t ld_blk) {
    switch (w.k2) {
#define EXL3_K2(K) case K: return block_product_k<K>(w, b0, b1, n0, nc, pat, scale, m, out, ld_tok, ld_blk);
        EXL3_K2(2) EXL3_K2(3) EXL3_K2(4) EXL3_K2(5) EXL3_K2(6) EXL3_K2(7) EXL3_K2(8) EXL3_K2(10) EXL3_K2(12)
        EXL3_K2(14) EXL3_K2(16)
#undef EXL3_K2
    default: std::abort();   // shape_ok() lets no other rate through
    }
}

/// had128() with AVX2: the same additions in the same order (fma(a, +-1, c) rounds as a +- c does), bit for bit.
EXL3_AVX2 void had128_avx2(float* v, int len, const uint16_t* pre, const uint16_t* post) {
    const __m256 s1 = _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1), s2 = _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256 s4 = _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1), sc = _mm256_set1_ps(kHadScale);
    for (int b = 0; b < len; b += 128) {
        __m256 r[16];
        for (int i = 0; i < 16; ++i) {
            r[i] = _mm256_loadu_ps(v + b + 8 * i);
            if (pre) r[i] = _mm256_mul_ps(r[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (pre + b + 8 * i))));
            r[i] = _mm256_fmadd_ps(r[i], s1, _mm256_permute_ps(r[i], 0xb1));                       // width 1
            r[i] = _mm256_fmadd_ps(r[i], s2, _mm256_permute_ps(r[i], 0x4e));                       // width 2
            r[i] = _mm256_fmadd_ps(r[i], s4, _mm256_permute2f128_ps(r[i], r[i], 1));              // width 4
        }
        for (int width = 1; width < 16; width *= 2)                                                // widths 8..64
            for (int base = 0; base < 16; base += 2 * width)
                for (int i = 0; i < width; ++i) {
                    const __m256 a = r[base + i], c = r[base + width + i];
                    r[base + i] = _mm256_add_ps(a, c);
                    r[base + width + i] = _mm256_sub_ps(a, c);
                }
        for (int i = 0; i < 16; ++i) {
            __m256 x = _mm256_mul_ps(r[i], sc);
            if (post) x = _mm256_mul_ps(x, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (post + b + 8 * i))));
            _mm256_storeu_ps(v + b + 8 * i, x);
        }
    }
}

/// make_int_acts() with AVX2, the same values.
EXL3_AVX2 void make_int_acts_avx2(int k2, const float* xh, int k, int16_t* pat, float* scale, float* bias) {
    double sum = 0;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int b = 0; b < k / 128; ++b) {
        const float* v = xh + b * 128;
        __m256 mx8 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) mx8 = _mm256_max_ps(mx8, _mm256_and_ps(_mm256_loadu_ps(v + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx8), _mm256_extractf128_ps(mx8, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float mx = _mm_cvtss_f32(m4);
        const float sc = mx > 0 ? mx / 32767.0f : 0.f, inv = mx > 0 ? 32767.0f / mx : 0.f;
        const __m256 iv = _mm256_set1_ps(inv);
        __m256i qs8 = _mm256_setzero_si256();
        alignas(32) int16_t q[128];
        for (int i = 0; i < 128; i += 16) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + i), iv));
            const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + i + 8), iv));
            qs8 = _mm256_add_epi32(qs8, _mm256_add_epi32(a, c));
            _mm256_store_si256((__m256i*) (q + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, c), 0xd8));
        }
        alignas(32) int32_t qq[8];
        _mm256_store_si256((__m256i*) qq, qs8);
        const int64_t qs = (int64_t) qq[0] + qq[1] + qq[2] + qq[3] + qq[4] + qq[5] + qq[6] + qq[7];
        scale[b] = sc * kA;
        sum += (double) qs * sc;
        // A k tile's 16 rows as 8 dwords (r, r + 8): (rows 0 8) (1 9) .. (7 15); the kernels' orders pick dwords
        for (int kt = 0; kt < 8; ++kt) {
            const __m128i lo = _mm_load_si128((const __m128i*) (q + kt * 16)), hi = _mm_load_si128((const __m128i*) (q + kt * 16 + 8));
            const __m256i d = _mm256_setr_m128i(_mm_unpacklo_epi16(lo, hi), _mm_unpackhi_epi16(lo, hi));   // dword i = (r_i, r_i+8)
            int16_t* o = pat + (size_t) (b * 8 + kt) * 32;
            __m256i x0, x1;
            if (k2 == 8) {
                // O: half h, groups g = 2h, 2h+1: dwords (2g+1 of each) twice = rows (2g+1, 2g+9); E: (2g, 2g+8)
                x0 = _mm256_permutevar8x32_epi32(d, _mm256_setr_epi32(1, 3, 1, 3, 5, 7, 5, 7));
                x1 = _mm256_permutevar8x32_epi32(d, _mm256_setr_epi32(0, 2, 0, 2, 4, 6, 4, 6));
            } else {
                // register hh, half: group g = 2hh + half: dwords (2g, 2g+1) twice
                x0 = _mm256_permutevar8x32_epi32(d, _mm256_setr_epi32(0, 1, 0, 1, 2, 3, 2, 3));
                x1 = _mm256_permutevar8x32_epi32(d, _mm256_setr_epi32(4, 5, 4, 5, 6, 7, 6, 7));
            }
            _mm256_storeu_si256((__m256i*) o, x0);
            _mm256_storeu_si256((__m256i*) (o + 16), x1);
        }
    }
    *bias = (float) (sum * kC);
}
#else
void block_product(const Mul1Matrix&, int, int, int, int, const int16_t*, const float*, int, float*, size_t, size_t) {
    std::abort();
}
#endif  // EXL3_X86

/// A token's int16 activations in the kernel's lane order for k2 (32 a k tile), a scale per 128-block (with kA in it),
/// and c * the sum of the quantized activations.
struct IntActs {
    int16_t* pat;    ///< [k / 16][32]
    float* scale;    ///< [k / 128]
    float* bias;     ///< 1
};

void make_int_acts(int k2, const float* xh, int k, IntActs out) {
#if EXL3_X86
    return make_int_acts_avx2(k2, xh, k, out.pat, out.scale, out.bias);
#else
    (void) k2, (void) xh, (void) k, (void) out;
    std::abort();
#endif
}

void run(Workers* workers, int n, const std::function<void(int)>& fn) {
    if (workers) workers->run(n, fn);
    else
        for (int i = 0; i < n; ++i) fn(i);
}

}  // namespace

// ---- routed experts ----------------------------------------------------------------------------------------------

int blob_k2(size_t bytes, int k, int n) {
    for (int k2 = 2; k2 <= 16; ++k2)
        if (shape_ok(k, n, k2) && blob_bytes(k, n, k2) == bytes) return k2;
    return 0;
}

CpuKernel engine_cpu_kernel() {
    static const CpuKernel k = [] {
        const char* v = std::getenv("STRATA_EXL3_CPU");
        return v && std::strcmp(v, "exact") == 0 ? CpuKernel::Exact : CpuKernel::Int16;
    }();
    return cpu_has_avx2() ? k : CpuKernel::Scalar;
}

namespace {

/// One token's activations for one matrix, as the kernel takes them (patterns, or int16 patterns + block scales +
/// the codebook offset's sum), in buffers laid out token after token for each product.
struct Acts {
    float* pat = nullptr;
    int16_t* ipat = nullptr;
    float* scale = nullptr;
    float* bias = nullptr;
};

void prep_token(const Mul1Matrix& w, const float* x, bool ints, const Acts& a, int t) {
    thread_local std::vector<float> r;
    r.assign(x, x + w.k);
    had128(r.data(), w.k, w.suh, nullptr);
    const size_t pt = (size_t) t * (w.k / 16) * 32;
    if (ints) make_int_acts(w.k2, r.data(), w.k, {a.ipat + pt, a.scale + (size_t) t * (w.k / 128), a.bias + t});
    else make_patterns(r.data(), w.k, a.pat + pt);
}

/// A column tile of a float kernel's product (Int16 products go through block_product()).
void tile_product(const Mul1Matrix& w, int nt, CpuKernel kernel, const Acts& a, int m, float* y) {
    if (kernel == CpuKernel::Exact) column_tile_avx2(w, nt, a.pat, m, y);
    else column_tile_scalar(w, nt, a.pat, m, y);
}

/// Storage for `tokens` tokens' activations of k-wide matrices.
struct ActStore {
    std::vector<float> pat, scale, bias;
    std::vector<int16_t> ipat;
    void size(int tokens, int k, bool ints) {
        const size_t per = (size_t) (k / 16) * 32;
        if (ints) {
            ipat.resize((size_t) tokens * per);
            scale.resize((size_t) tokens * (k / 128));
            bias.resize((size_t) tokens);
        } else pat.resize((size_t) tokens * per);
    }
    /// The activations from token p on.
    Acts at(int p, int k, bool ints) {
        const size_t per = (size_t) (k / 16) * 32;
        Acts a;
        if (ints) {
            a.ipat = ipat.data() + (size_t) p * per;
            a.scale = scale.data() + (size_t) p * (k / 128);
            a.bias = bias.data() + p;
        } else a.pat = pat.data() + (size_t) p * per;
        return a;
    }
};

/// How a product's columns and k-blocks are cut into tasks.  Int16 products of up to kTokChunk tokens in a call of
/// few uses (decode: a token's experts, a few chats, a verify window) are RAM-bound: a task takes one k-block (8 k
/// tiles) of every column tile, so it reads 8 whole rows of tiles, one run of memory the hardware prefetcher follows
/// (column-tile tasks, 128 bytes every 4 KB, read 28 GB/s on the 3900X where these read 34 of its 46; 32 of a down's
/// 128 tiles a task took its downs 13% longer), and the products have a task a block to share out.  Each block's sums go to a partial buffer, added up in block order
/// by finish_int().  Other products (a prompt's: each tile serves many tokens) take every block of 4 column tiles (the
/// float kernels: 1), summing the blocks in the same order straight into y: a column gets the same bits either way.
struct Cut {
    bool split = false;
    int blocks = 0, kparts = 1, cparts = 0, cw = 0;
    int tasks() const { return kparts * cparts; }
};
constexpr int kSplitUses = 128;   ///< the most uses in a call whose small products split k
Cut cut_of(const Mul1Matrix& w, CpuKernel kernel, int m, int uses) {
    Cut c;
    c.blocks = w.k / 128;
    const int nts = w.n / 16;
    if (kernel != CpuKernel::Int16) c.cw = 1;
    else if (m <= kTokChunk && uses <= kSplitUses) c.split = true, c.kparts = c.blocks, c.cw = nts;
    else c.cw = std::min(4, nts);
    c.cparts = (nts + c.cw - 1) / c.cw;
    return c;
}
/// Partial floats a token of a product with this cut needs.
size_t part_floats(const Cut& c, int n) { return c.split ? (size_t) c.blocks * n : 0; }

/// Task i of a product's cut, over its m tokens.  part: their partials, [token][block][n] (split cuts only).
void run_task(const Mul1Matrix& w, const Cut& c, int i, CpuKernel kernel, const Acts& a, int m, float* y, float* part) {
    const int kp = i / c.cparts, n0 = (i % c.cparts) * c.cw, nc = std::min(c.cw, w.n / 16 - n0);
    if (kernel == CpuKernel::Int16) {
        if (c.split) block_product(w, kp, kp + 1, n0, nc, a.ipat, a.scale, m, part, (size_t) c.blocks * w.n, (size_t) w.n);
        else block_product(w, 0, c.blocks, n0, nc, a.ipat, a.scale, m, y, (size_t) w.n, 0);
    } else
        for (int nt = n0; nt < n0 + nc; ++nt) tile_product(w, nt, kernel, a, m, y);
}

/// Int16: one token's outputs [i0, i0 + len) as the tasks left them (split: its block partials, part [block][n], summed
/// in block order), plus its bias.
void finish_int(const Cut& c, int n, const float* part, float bias, float* y, int i0, int len) {
    if (c.split)
        for (int i = i0; i < i0 + len; ++i) {
            float s = part[i];
            for (int b = 1; b < c.blocks; ++b) s += part[(size_t) b * n + i];
            y[i] = s + bias;
        }
    else
        for (int i = i0; i < i0 + len; ++i) y[i] += bias;
}

float act_value(float g, float u, float limit, bool gelu, float situ_beta, float situ_lb) {
    if (situ_beta > 0.f) {
        if (situ_lb > 0.f) u = situ_lb * std::tanh(u / situ_lb);
        return situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * u;
    }
    if (gelu) return 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
    return g / (1.f + std::exp(-g)) * u;
}

}  // namespace

void gemm_cpu_batch(const Mul1Matrix* w, const float* const* x, float* const* y, int count, int m, Workers* workers,
                    CpuKernel kernel) {
    if (kernel != CpuKernel::Scalar && !cpu_has_avx2()) kernel = CpuKernel::Scalar;
    const bool ints = kernel == CpuKernel::Int16;
    // Per entry: its activations at act_off[e], its tasks at task_off[e] in the one task list, its partials at part_off[e]
    std::vector<size_t> act_off((size_t) count + 1, 0), blk_off((size_t) count + 1, 0), part_off((size_t) count + 1, 0);
    std::vector<int> task_off((size_t) count + 1, 0);
    std::vector<Cut> cuts((size_t) count);
    for (int e = 0; e < count; ++e) {
        cuts[(size_t) e] = cut_of(w[e], kernel, m, count * m);
        act_off[(size_t) e + 1] = act_off[(size_t) e] + (size_t) m * (w[e].k / 16) * 32;
        blk_off[(size_t) e + 1] = blk_off[(size_t) e] + (size_t) m * (w[e].k / 128);
        part_off[(size_t) e + 1] = part_off[(size_t) e] + (cuts[(size_t) e].split ? (size_t) m * (w[e].k / 128) * w[e].n : 0);
        task_off[(size_t) e + 1] = task_off[(size_t) e] + cuts[(size_t) e].tasks();
    }
    std::vector<float> pat(ints ? 0 : act_off[(size_t) count]), part(part_off[(size_t) count]);
    std::vector<int16_t> ipat(ints ? act_off[(size_t) count] : 0);
    std::vector<float> scale(ints ? blk_off[(size_t) count] : 0), bias(ints ? (size_t) count * m : 0);
    auto acts = [&](int e) {
        Acts a;
        if (ints) a.ipat = ipat.data() + act_off[(size_t) e], a.scale = scale.data() + blk_off[(size_t) e], a.bias = bias.data() + (size_t) e * m;
        else a.pat = pat.data() + act_off[(size_t) e];
        return a;
    };
    run(workers, count * m, [&](int i) {
        const int e = i / m, t = i % m;
        prep_token(w[e], x[e] + (size_t) t * w[e].k, ints, acts(e), t);
    });
    run(workers, task_off[(size_t) count], [&](int i) {
        const int e = (int) (std::upper_bound(task_off.begin(), task_off.end(), i) - task_off.begin()) - 1;
        run_task(w[e], cuts[(size_t) e], i - task_off[(size_t) e], kernel, acts(e), m, y[e], part.data() + part_off[(size_t) e]);
    });
    run(workers, count * m, [&](int i) {
        const int e = i / m, t = i % m, n = w[e].n;
        float* yt = y[e] + (size_t) t * n;
        if (ints) finish_int(cuts[(size_t) e], n, part.data() + part_off[(size_t) e] + (size_t) t * cuts[(size_t) e].blocks * n,
                             bias[(size_t) e * m + t], yt, 0, n);
        had128(yt, n, nullptr, w[e].svh);
    });
}

void gemm_cpu(const Mul1Matrix& w, const float* x, float* y, int m, Workers* workers, CpuKernel kernel) {
    gemm_cpu_batch(&w, &x, &y, 1, m, workers, kernel);
}


void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, uint32_t gu_type, uint32_t u_type,
                 uint32_t d_type, int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb) {
    const int kg = k2_of(gu_type), ku = k2_of(u_type), kd = k2_of(d_type);
    const CpuKernel kernel = engine_cpu_kernel();
    const bool ints = kernel == CpuKernel::Int16;
    if (late && wait)
        for (int i = 0; i < n; ++i)
            if (late[i]) (*wait)(i);
    // The uses of one expert next to each other (by: position -> use), and where each expert's run starts
    static thread_local std::vector<int> by, run, pos;
    by.resize((size_t) n);
    pos.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int p = 0; p < n; ++p) {
        pos[(size_t) by[(size_t) p]] = p;
        if (p == 0 || experts[by[(size_t) p]].gate != experts[by[(size_t) p - 1]].gate) run.push_back(p);
    }
    const int n_run = (int) run.size();
    run.push_back(n);

    static thread_local ActStore ag, au, ad;
    static thread_local std::vector<float> G, U, D, PG, PU, PD;
    ag.size(n, n_embd, ints);
    au.size(n, n_embd, ints);
    ad.size(n, n_ff, ints);
    G.resize((size_t) n * n_ff);
    U.resize((size_t) n * n_ff);
    D.resize((size_t) n * n_embd);
    // Each run's cut of its gate and up (one shape) and of its down, its first task, its partials (from its first use)
    static thread_local std::vector<Cut> cgu, cd;
    static thread_local std::vector<int> gu_at, d_at;
    static thread_local std::vector<size_t> pgu_at, pd_at;
    cgu.resize((size_t) n_run), cd.resize((size_t) n_run);
    gu_at.assign((size_t) n_run + 1, 0), d_at.assign((size_t) n_run + 1, 0);
    pgu_at.assign((size_t) n_run + 1, 0), pd_at.assign((size_t) n_run + 1, 0);
    for (int u = 0; u < n_run; ++u) {
        const int p0 = run[(size_t) u], m = run[(size_t) u + 1] - p0;
        cgu[(size_t) u] = cut_of(blob_view(experts[by[(size_t) p0]].gate, n_embd, n_ff, kg), kernel, m, n);
        cd[(size_t) u] = cut_of(blob_view(experts[by[(size_t) p0]].down, n_ff, n_embd, kd), kernel, m, n);
        gu_at[(size_t) u + 1] = gu_at[(size_t) u] + 2 * cgu[(size_t) u].tasks();
        d_at[(size_t) u + 1] = d_at[(size_t) u] + cd[(size_t) u].tasks();
        pgu_at[(size_t) u + 1] = pgu_at[(size_t) u] + (size_t) m * part_floats(cgu[(size_t) u], n_ff);
        pd_at[(size_t) u + 1] = pd_at[(size_t) u] + (size_t) m * part_floats(cd[(size_t) u], n_embd);
    }
    PG.resize(pgu_at[(size_t) n_run]), PU.resize(pgu_at[(size_t) n_run]), PD.resize(pd_at[(size_t) n_run]);
    ActStore *agp = &ag, *aup = &au, *adp = &ad;
    float *Gp = G.data(), *Up = U.data(), *Dp = D.data(), *PGp = PG.data(), *PUp = PU.data(), *PDp = PD.data();
    // The workers see this thread's buffers only through these pointers: their own thread_locals are other ones
    const int* byp = by.data();
    const int* runp = run.data();
    const int* posp = pos.data();
    const Cut *cgup = cgu.data(), *cdp = cd.data();
    const int *gu_atp = gu_at.data(), *d_atp = d_at.data();
    const size_t *pgu_atp = pgu_at.data(), *pd_atp = pd_at.data();
    static thread_local std::vector<int> run_of;   // use position -> its run
    run_of.resize((size_t) n);
    for (int u = 0; u < n_run; ++u)
        for (int p = run[(size_t) u]; p < run[(size_t) u + 1]; ++p) run_of[(size_t) p] = u;
    const int* run_ofp = run_of.data();
    auto gate_of = [&](int p) { return blob_view(experts[byp[p]].gate, n_embd, n_ff, kg); };
    auto up_of = [&](int p) { return blob_view(experts[byp[p]].up, n_embd, n_ff, ku); };
    auto down_of = [&](int p) { return blob_view(experts[byp[p]].down, n_ff, n_embd, kd); };
    auto run_at = [](const int* at, int n_at, int t) { return (int) (std::upper_bound(at, at + n_at + 1, t) - at) - 1; };

    // The sum's rows: a row's uses listed in the order given (row_at), so a prompt's rows each find theirs without
    // passing every use.
    static thread_local std::vector<int> row_at, row_use;
    row_at.assign((size_t) rows + 1, 0);
    for (int j = 0; j < n; ++j) ++row_at[(size_t) experts[j].row + 1];
    for (int r = 0; r < rows; ++r) row_at[(size_t) r + 1] += row_at[(size_t) r];
    row_use.resize((size_t) n);
    {
        static thread_local std::vector<int> fill;
        fill.assign(row_at.begin(), row_at.end() - 1);
        for (int j = 0; j < n; ++j) row_use[(size_t) fill[(size_t) experts[j].row]++] = j;
    }
    const int* row_atp = row_at.data();
    const int* row_usep = row_use.data();
    const int blocks = n_embd / 128;

    // One round of the workers, its tasks in the order of what they need: each use's gate and up activations, the
    // runs' gate and up products, each use's activation (and down's activations), the downs, each row's sum by
    // 128-block.  A task waits for the earlier tasks it reads, which were all taken before it.  A round a step left
    // the threads idle at the end of each: Qwen4's layers after a 2,048-token prompt on the 3900X took 344 us for
    // 5.3 experts with five rounds and take 316 with one.
    static thread_local std::unique_ptr<std::atomic<int>[]> counts;
    static thread_local size_t n_counts = 0;
    const size_t want = (size_t) 3 * n_run + 1;
    if (n_counts < want) counts.reset(new std::atomic<int>[want]), n_counts = want;
    std::atomic<int>* const acts_left = counts.get();          // a run's gate and up activations not made yet
    std::atomic<int>* const gu_left = acts_left + n_run;       // its gate and up tasks not done yet
    std::atomic<int>* const act_left = gu_left + n_run;        // its uses whose activation is not made yet
    std::atomic<int>* const d_left = act_left + n_run;         // down tasks not done yet, of every run
    for (int u = 0; u < n_run; ++u) {
        const int m = run[(size_t) u + 1] - run[(size_t) u];
        acts_left[u].store(2 * m, std::memory_order_relaxed);
        gu_left[u].store(gu_at[(size_t) u + 1] - gu_at[(size_t) u], std::memory_order_relaxed);
        act_left[u].store(m, std::memory_order_relaxed);
    }
    d_left->store(d_at[(size_t) n_run], std::memory_order_relaxed);
    const auto until_zero = [](const std::atomic<int>& c) {
        while (c.load(std::memory_order_acquire) != 0) strata_cpu_pause();
    };
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    const int t_gu = first + 2 * n, t_act = t_gu + gu_atp[n_run], t_d = t_act + n, t_sum = t_d + d_atp[n_run];
    workers.run(t_sum + rows * blocks, [&](int t) {
        if (t < first) return (*meanwhile)();
        if (t < t_gu) {
            const int p = (t - first) / 2;
            const bool up = (t - first) % 2;
            const float* xr = x + (size_t) experts[byp[p]].row * n_embd;
            if (up) prep_token(up_of(p), xr, ints, aup->at(0, n_embd, ints), p);
            else prep_token(gate_of(p), xr, ints, agp->at(0, n_embd, ints), p);
            acts_left[run_ofp[p]].fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        if (t < t_act) {
            t -= t_gu;
            const int u = run_at(gu_atp, n_run, t), p0 = runp[u], m = runp[u + 1] - p0, nt = cgup[u].tasks();
            const int i = t - gu_atp[u];
            until_zero(acts_left[u]);
            if (i < nt) run_task(gate_of(p0), cgup[u], i, kernel, agp->at(p0, n_embd, ints), m, Gp + (size_t) p0 * n_ff, PGp + pgu_atp[u]);
            else run_task(up_of(p0), cgup[u], i - nt, kernel, aup->at(p0, n_embd, ints), m, Up + (size_t) p0 * n_ff, PUp + pgu_atp[u]);
            gu_left[u].fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        if (t < t_d) {   // a use's gate and up summed up (Int16) and out of their rotation, the activation, down's
            const int p = t - t_act, r = run_ofp[p];
            until_zero(gu_left[r]);
            float* g = Gp + (size_t) p * n_ff;
            float* u = Up + (size_t) p * n_ff;
            if (ints) {
                const size_t at = pgu_atp[r] + (size_t) (p - runp[r]) * part_floats(cgup[r], n_ff);
                finish_int(cgup[r], n_ff, PGp + at, agp->at(0, n_embd, ints).bias[p], g, 0, n_ff);
                finish_int(cgup[r], n_ff, PUp + at, aup->at(0, n_embd, ints).bias[p], u, 0, n_ff);
            }
            had128(g, n_ff, nullptr, gate_of(p).svh);
            had128(u, n_ff, nullptr, up_of(p).svh);
            const CpuExpert& e = experts[byp[p]];
            for (int i = 0; i < n_ff; ++i) g[i] = act_value(g[i] * e.gate_scale, u[i] * e.up_scale, limit, gelu, situ_beta, situ_lb);
            prep_token(down_of(p), g, ints, adp->at(0, n_ff, ints), p);
            act_left[r].fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        if (t < t_sum) {
            t -= t_d;
            const int u = run_at(d_atp, n_run, t), p0 = runp[u], m = runp[u + 1] - p0;
            until_zero(act_left[u]);
            run_task(down_of(p0), cdp[u], t - d_atp[u], kernel, adp->at(p0, n_ff, ints), m, Dp + (size_t) p0 * n_embd, PDp + pd_atp[u]);
            d_left->fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        // a row's sum, a 128-block of it: its experts' downs out of their rotation, in the order given
        t -= t_sum;
        until_zero(*d_left);
        const int row = t / blocks, b = t % blocks;
        float* o = out + (size_t) row * n_embd + b * 128;
        std::fill(o, o + 128, 0.f);
        for (int q = row_atp[row]; q < row_atp[row + 1]; ++q) {
            const int j = row_usep[q];
            const int p = posp[j];
            float* d = Dp + (size_t) p * n_embd + b * 128;
            if (ints) {
                const int r = run_ofp[p];
                finish_int(cdp[r], n_embd, PDp + pd_atp[r] + (size_t) (p - runp[r]) * part_floats(cdp[r], n_embd),
                           adp->at(0, n_ff, ints).bias[p], Dp + (size_t) p * n_embd, b * 128, 128);
            }
            had128(d, 128, nullptr, down_of(p).svh + b * 128);
            const float wgt = experts[j].weight;
            for (int i = 0; i < 128; ++i) o[i] += wgt * d[i];
        }
    });
}

// ---- loader ------------------------------------------------------------------------------------------------------

std::string Exl3Model::open(const std::string& path) {
    namespace fs = std::filesystem;
    files_.clear();
    data_start_.clear();
    table_.clear();
    std::vector<std::string> paths;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.path().extension() == ".safetensors") paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
    } else paths.push_back(path);
    if (paths.empty()) return "no .safetensors in " + path;
    for (const auto& p : paths) {
        strata::image::StFile f;
        std::string err = strata::image::st_read_header(p, f);
        if (!err.empty()) return err;
        const int idx = (int) files_.size();
        files_.push_back(p);
        data_start_.push_back(f.data_start);
        for (auto& kv : f.tensors)
            table_.push_back({kv.first, Entry{idx, kv.second.dtype, kv.second.shape, kv.second.begin, kv.second.end}});
    }
    std::sort(table_.begin(), table_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return "";
}

const Exl3Model::Entry* Exl3Model::find(const std::string& name) const {
    auto it = std::lower_bound(table_.begin(), table_.end(), name,
                               [](const auto& a, const std::string& b) { return a.first < b; });
    return it != table_.end() && it->first == name ? &it->second : nullptr;
}

bool Exl3Model::has(const std::string& name) const { return find(name) != nullptr; }

std::string Exl3Model::read_raw(const std::string& name, std::vector<uint8_t>& bytes, const Entry** out) const {
    const Entry* e = find(name);
    if (!e) return "missing tensor " + name;
    if (out) *out = e;
    strata::image::StFile f;
    f.data_start = data_start_[(size_t) e->file];
    strata::image::StTensor t;
    t.begin = e->begin;
    t.end = e->end;
    std::vector<unsigned char> b;
    std::string err = strata::image::st_read_tensor(files_[(size_t) e->file], f, t, b);
    bytes.assign(b.begin(), b.end());
    return err;
}

namespace {
/// su / sv of older files: one sign per bit, LSB first in u16 words, set = -1 (exl3.py unpack_bf).
std::vector<uint16_t> unpack_signs(const std::vector<uint8_t>& raw, int len) {
    std::vector<uint16_t> out((size_t) len);
    for (int i = 0; i < len; ++i) {
        const uint16_t wv = (uint16_t) (raw[(size_t) (i / 16) * 2] | (raw[(size_t) (i / 16) * 2 + 1] << 8));
        out[(size_t) i] = ((wv >> (i % 16)) & 1) ? 0xbc00 : 0x3c00;
    }
    return out;
}
}  // namespace

std::string Exl3Model::read_linear(const std::string& key, HostLinear& out) const {
    std::vector<uint8_t> raw;
    const Entry* e = nullptr;
    if (has(key + ".mcg")) return key + ": mcg codebook, not mul1";
    std::string err = read_raw(key + ".mul1", raw, &e);
    if (!err.empty()) return key + ": no mul1 marker (" + err + ")";
    uint32_t mark = 0;
    if (raw.size() != 4) return key + ".mul1: not an int32 scalar";
    std::memcpy(&mark, raw.data(), 4);
    if (mark != kMul1Mult) return key + ".mul1: unexpected multiplier";

    err = read_raw(key + ".trellis", raw, &e);
    if (!err.empty()) return err;
    if (e->dtype != "I16" || e->shape.size() != 3) return key + ".trellis: expected I16 [k/16, n/16, 8*k2]";
    out.k = (int) e->shape[0] * 16;
    out.n = (int) e->shape[1] * 16;
    if (e->shape[2] % 8) return key + ".trellis: tile width not a multiple of 8";
    out.k2 = (int) e->shape[2] / 8;
    if (!shape_ok(out.k, out.n, out.k2, &err)) return key + ": " + err;
    out.trellis.resize(raw.size() / 2);
    std::memcpy(out.trellis.data(), raw.data(), raw.size());

    auto vec = [&](const char* half_name, const char* bits_name, int len, std::vector<uint16_t>& dst) -> std::string {
        if (has(key + half_name)) {
            std::string r = read_raw(key + half_name, raw, &e);
            if (!r.empty()) return r;
            if (e->dtype != "F16" || raw.size() != (size_t) len * 2) return key + half_name + ": expected F16 [" +
                                                                            std::to_string(len) + "]";
            dst.resize((size_t) len);
            std::memcpy(dst.data(), raw.data(), raw.size());
            return "";
        }
        std::string r = read_raw(key + bits_name, raw, &e);
        if (!r.empty()) return key + ": neither " + half_name + " nor " + bits_name;
        if (raw.size() * 8 < (size_t) len) return key + bits_name + ": too short";
        dst = unpack_signs(raw, len);
        return "";
    };
    if (!(err = vec(".suh", ".su", out.k, out.suh)).empty()) return err;
    if (!(err = vec(".svh", ".sv", out.n, out.svh)).empty()) return err;
    if (has(key + ".bias")) return key + ": bias not supported";
    return "";
}

std::string qwen4_expert_key(int layer, int expert, const char* proj) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + "." + proj;
}

std::string qwen4_shared_expert_key(int layer, const char* proj) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.shared_expert." + proj;
}

}  // namespace strata::poly::exl3
