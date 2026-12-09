// src/poly/exl3_mul1.cu - EXL3 mul1 products on NVIDIA cards (sm_80+ tensor cores for the GEMM, any sm_61+ for the
// GEMV).  Format and math: exl3_mul1.hpp.
//
// Decode (m <= kGemvMaxM): one warp streams one 16-column tile down its share of k; lane L decodes states 8L..8L+7
// (rows r0, r0+1, r0+8, r0+9 of columns c0 = L/4 and c0+8, r0 = 2 (L%4)) from a 64-bit window of the tile, the tile
// staged in shared memory one coalesced load ahead.  A block is the 8 tiles of one 128-column Hadamard block over one
// k slice; the slices' partial sums are added in a fixed order by the output kernel (no atomics: deterministic).
// Prompt (larger m): a block decodes a 16 x 128 weight slab into shared memory as fp16 and multiplies 64 tokens on
// the tensor cores (fp16 x fp16 -> fp32, as exllamav3's hgemm), then applies the output Hadamard to its own 128
// columns.  Both decode with exllamav3's own fp16 instructions (dp4a byte sum, hfma), which the CPU twin matches bit
// for bit.
#include "exl3_mul1.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <type_traits>

namespace strata::poly::exl3 {

namespace {

constexpr int kGemvMaxM = 8;
constexpr int kGemmTokens = 64;

__host__ __device__ constexpr int st_end(int k2, int t) { return (((t + 1) * k2) >> 1) + 128 * k2; }

__device__ __forceinline__ float decode_dev(uint32_t state) {
    const uint32_t x = state * kMul1Mult;
    const uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);   // fp16 bits of 1024 + byte sum
    const __half h = __ushort_as_half((unsigned short) sum);
    return __half2float(__hfma(h, __ushort_as_half(0x1eee), __ushort_as_half(0xc931)));
}

__device__ __forceinline__ __half decode_dev_h(uint32_t state) {
    const uint32_t x = state * kMul1Mult;
    const uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
    return __hfma(__ushort_as_half((unsigned short) sum), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

/// Bits [E - 64, E) of the tile ring (words in shared memory).
template <int K2>
__device__ __forceinline__ uint64_t window64(const uint32_t* w, int end) {
    constexpr int nw = 4 * K2;
    const int q = end >> 5, r = end & 31;
    const uint64_t hi = ((uint64_t) w[(q - 2) % nw] << 32) | w[(q - 1) % nw];
    return (hi << r) | ((uint64_t) w[q % nw] >> (32 - r));
}

/// The 8 states of lane group L: st[j] = state 8L + j.
template <int K2>
__device__ __forceinline__ void lane_states(const uint32_t* w, int L, uint32_t st[8]) {
    constexpr bool one = st_end(K2, 7) - st_end(K2, 0) + 16 <= 64;
    const int base = 4 * L * K2;   // state_end(8L + j) = base + state_end(j)
    if constexpr (one) {
        const uint64_t v = window64<K2>(w, base + st_end(K2, 7));
#pragma unroll
        for (int j = 0; j < 8; ++j) st[j] = (uint32_t) (v >> (st_end(K2, 7) - st_end(K2, j))) & 0xffffu;
    } else {
        const uint64_t a = window64<K2>(w, base + st_end(K2, 3));
        const uint64_t b = window64<K2>(w, base + st_end(K2, 7));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            st[j] = (uint32_t) (a >> (st_end(K2, 3) - st_end(K2, j))) & 0xffffu;
            st[4 + j] = (uint32_t) (b >> (st_end(K2, 7) - st_end(K2, 4 + j))) & 0xffffu;
        }
    }
}

/// In place over a warp: lane holds v[0..3] = values 4 lane .. 4 lane + 3 of a 128-block.  Same butterflies, same
/// operand order as the CPU had128.
__device__ __forceinline__ void warp_had128(float v[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[2] = a0 - a2;
    v[1] = a1 + a3;
    v[3] = a1 - a3;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool upper = lane & m;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = upper ? o - v[j] : v[j] + o;
        }
    }
}

// ---- input rotation ----------------------------------------------------------------------------------------------

/// xh[b][t][:] = had128(x[b][t] * suh): one warp per (b, t, 128-block).  OutT float (GEMV) or __half (GEMM).
template <typename OutT>
__global__ void had_in_kernel(const GpuList bt, OutT* xh, int k, int m) {
    const int lane = threadIdx.x & 31;
    const int blocks = k / 128;
    const int gw = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    if (gw >= m * blocks) return;
    const int t = gw / blocks, blk = gw % blocks;
    const float* x = bt.x[b] + (size_t) t * k + blk * 128 + lane * 4;
    const uint16_t* suh = bt.mats[b].suh + blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = x[j] * __half2float(__ushort_as_half(suh[j]));
    warp_had128(v, lane);
    OutT* o = xh + ((size_t) b * m + t) * k + blk * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (sizeof(OutT) == 2) o[j] = __float2half_rn(v[j] * kHadScale);
        else o[j] = v[j] * kHadScale;
    }
}

// ---- GEMV --------------------------------------------------------------------------------------------------------

/// Block (blockIdx.x = 128-column block, blockIdx.y = k slice, blockIdx.z = batch entry), 8 warps = 8 column tiles.
/// part[b][s][t][n]: this slice's inner sums.
template <int K2, int M>
__global__ void __launch_bounds__(256) gemv_kernel(const GpuList bt, const float* xh, float* part, int k, int n,
                                                   int m, int slices) {
    constexpr int nw = 4 * K2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = blockIdx.z, s = blockIdx.y;
    const int kts = k / 16, nts = n / 16;
    const int per = (kts + slices - 1) / slices;
    const int kt0 = s * per, kt1 = min(kts, kt0 + per);
    const int nt = blockIdx.x * 8 + warp;

    extern __shared__ float smem[];
    float* sx = smem;                                       // [M][per * 16]
    uint32_t* sw = reinterpret_cast<uint32_t*>(sx + M * per * 16) + warp * 2 * nw;   // two tile buffers a warp

    const float* x = xh + (size_t) b * m * k;
    for (int i = threadIdx.x; i < M * per * 16; i += blockDim.x) {
        const int t = i / (per * 16), r = i % (per * 16);
        const int kk = kt0 * 16 + r;
        sx[i] = (t < m && kk < k) ? x[(size_t) t * k + kk] : 0.f;
    }

    const uint32_t* g = reinterpret_cast<const uint32_t*>(bt.mats[b].trellis);
    const size_t tstride = (size_t) nts * nw;                 // words from one k tile to the next
    const uint32_t* gt = g + ((size_t) kt0 * nts + nt) * nw;
    uint32_t r0w = 0, r1w = 0;
    if (kt0 < kt1) {
        if (lane < nw) r0w = gt[lane];
        if (lane + 32 < nw) r1w = gt[lane + 32];
    }
    __syncthreads();

    float acc0[M], acc1[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc0[t] = acc1[t] = 0.f;
    const int rr = (lane & 3) * 2;

    for (int kt = kt0, buf = 0; kt < kt1; ++kt, buf ^= 1) {
        uint32_t* w = sw + buf * nw;
        if (lane < nw) w[lane] = r0w;
        if (lane + 32 < nw) w[lane + 32] = r1w;
        __syncwarp();
        if (kt + 1 < kt1) {                                 // next tile in flight while this one decodes
            const uint32_t* nx = gt + (size_t) (kt + 1 - kt0) * tstride;
            if (lane < nw) r0w = nx[lane];
            if (lane + 32 < nw) r1w = nx[lane + 32];
        }
        uint32_t st[8];
        lane_states<K2>(w, lane, st);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = decode_dev(st[j]);
        const float* xr = sx + (kt - kt0) * 16 + rr;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float* xt = xr + t * per * 16;
            const float x0 = xt[0], x1 = xt[1], x8 = xt[8], x9 = xt[9];
            acc0[t] = fmaf(v[0], x0, acc0[t]);
            acc0[t] = fmaf(v[1], x1, acc0[t]);
            acc0[t] = fmaf(v[2], x8, acc0[t]);
            acc0[t] = fmaf(v[3], x9, acc0[t]);
            acc1[t] = fmaf(v[4], x0, acc1[t]);
            acc1[t] = fmaf(v[5], x1, acc1[t]);
            acc1[t] = fmaf(v[6], x8, acc1[t]);
            acc1[t] = fmaf(v[7], x9, acc1[t]);
        }
        // The buffer written next iteration is the other one; this one is rewritten two tiles on, after a syncwarp
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        acc0[t] += __shfl_xor_sync(0xffffffffu, acc0[t], 1);
        acc0[t] += __shfl_xor_sync(0xffffffffu, acc0[t], 2);
        acc1[t] += __shfl_xor_sync(0xffffffffu, acc1[t], 1);
        acc1[t] += __shfl_xor_sync(0xffffffffu, acc1[t], 2);
    }
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
        float* p = part + (((size_t) b * slices + s) * m) * n + nt * 16;
#pragma unroll
        for (int t = 0; t < M; ++t)
            if (t < m) {
                p[(size_t) t * n + c0] = acc0[t];
                p[(size_t) t * n + c0 + 8] = acc1[t];
            }
    }
}

/// y[b][t][128-block] = had128(sum over slices, in order) * svh: one warp per (b, t, 128-block).
__global__ void had_out_kernel(const GpuList bt, const float* part, int n, int m, int slices) {
    const int lane = threadIdx.x & 31;
    const int blocks = n / 128;
    const int gw = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    if (gw >= m * blocks) return;
    const int t = gw / blocks, blk = gw % blocks;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < slices; ++s) {
        const float* p = part + (((size_t) b * slices + s) * m + t) * n + blk * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += p[j];
    }
    warp_had128(v, lane);
    const uint16_t* svh = bt.mats[b].svh + blk * 128 + lane * 4;
    float* y = bt.y[b] + (size_t) t * n + blk * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) y[j] = v[j] * kHadScale * __half2float(__ushort_as_half(svh[j]));
}

// ---- GEMM (tensor cores) -----------------------------------------------------------------------------------------

/// One block's 64 tokens x 128 columns (column block `cb`): x has the block's mt <= 64 tokens' rotated rows, k apart,
/// and row(t) is token t's output row.  8 warps.
template <int K2, class Row>
__device__ __forceinline__ void gemm_block(const uint16_t* trellis, const uint16_t* svh_all, const __half* x, int mt,
                                           int k, int n, int cb, Row row) {
    using namespace nvcuda;
    constexpr int nw = 4 * K2;
    constexpr int AP = 16 + 8, BP = 128 + 8, CP = 128 + 4;
    __shared__ __align__(32) __half sa[kGemmTokens * AP];
    __shared__ __align__(32) __half sb[16 * BP];
    __shared__ uint32_t sw[8][nw];
    __shared__ __align__(32) float sc[kGemmTokens * CP];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nt = cb * 8 + warp;
    const int kts = k / 16, nts = n / 16;
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(trellis) + (size_t) nt * nw;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(acc[i], 0.f);
    const int wr = (warp & 3) * 16, wc = (warp >> 2) * 64;

    for (int kt = 0; kt < kts; ++kt) {
        // weights: warp decodes its column tile into sb[r][warp*16 + c]
        const uint32_t* tg = gt + (size_t) kt * nts * nw;
        if (lane < nw) sw[warp][lane] = tg[lane];
        if (lane + 32 < nw) sw[warp][lane + 32] = tg[lane + 32];
        // activations: 64 x 16 halves, 4 per thread
        {
            const int i = threadIdx.x * 4, t = i / 16, c = i % 16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sa[t * AP + c + j] = t < mt ? x[(size_t) t * k + kt * 16 + c + j] : __float2half(0.f);
        }
        __syncwarp();
        uint32_t st[8];
        lane_states<K2>(sw[warp], lane, st);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (lane & 3) * 2 + ((j & 1) ? 1 : 0) + ((j & 2) ? 8 : 0);
            const int c = (lane >> 2) + ((j & 4) ? 8 : 0);
            sb[r * BP + warp * 16 + c] = decode_dev_h(st[j]);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, sa + wr * AP, AP);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fb, sb + wc + i * 16, BP);
            wmma::mma_sync(acc[i], fa, fb, acc[i]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::store_matrix_sync(sc + wr * CP + wc + i * 16, acc[i], CP, wmma::mem_row_major);
    __syncthreads();
    // output Hadamard on this block's 128 columns: warp w takes token rows w, w + 8, ...
    const uint16_t* svh = svh_all + cb * 128 + lane * 4;
    float sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sv[j] = __half2float(__ushort_as_half(svh[j]));
    for (int t = warp; t < mt; t += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sc[t * CP + lane * 4 + j];
        warp_had128(v, lane);
        float* y = row(t) + cb * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = v[j] * kHadScale * sv[j];
    }
}

/// Block: 64 tokens x 128 columns (blockIdx.x column block, blockIdx.y token block, blockIdx.z batch entry), 8 warps.
template <int K2>
__global__ void __launch_bounds__(256) gemm_kernel(const GpuList bt, const __half* xh, int k, int n, int m) {
    const int b = blockIdx.z, tok0 = blockIdx.y * kGemmTokens;
    float* y = bt.y[b] + (size_t) tok0 * n;
    gemm_block<K2>(bt.mats[b].trellis, bt.mats[b].svh, xh + ((size_t) b * m + tok0) * k, min(kGemmTokens, m - tok0), k,
                   n, blockIdx.x, [&](int t) { return y + (size_t) t * n; });
}

// ---- grouped: experts of one launch, each its own rows (a prompt's routed experts) -------------------------------

/// Expert j of row r: bounds[j] <= r < bounds[j + 1].
__device__ __forceinline__ int group_of(const int32_t* bounds, int count, int r) {
    int lo = 0, hi = count;   // bounds[lo] <= r < bounds[hi]
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid;
        else hi = mid;
    }
    return lo;
}

/// xh[r - r_lo] = had128(x[in_ids[r]] * suh of r's expert): one warp per (row, 128-block).
__global__ void had_in_rows_kernel(const GroupedArgs g, int count, __half* xh, int k, int r_lo, int r_hi,
                                   size_t suh_at) {
    const int lane = threadIdx.x & 31;
    const int blocks = k / 128;
    const int gw = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (gw >= (r_hi - r_lo) * blocks) return;
    const int r = r_lo + gw / blocks, blk = gw % blocks;
    const int j = group_of(g.bounds, count, r);
    const int src = g.in_ids ? g.in_ids[r] : r;
    const float* x = g.x + (size_t) src * g.ldx + blk * 128 + lane * 4;
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(g.w + (size_t) j * g.stride + suh_at) + blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[i] * __half2float(__ushort_as_half(suh[i]));
    warp_had128(v, lane);
    __half* o = xh + (size_t) (r - r_lo) * k + blk * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __float2half_rn(v[i] * kHadScale);
}

/// Block (blockIdx.x column block, blockIdx.y 64-row block of expert blockIdx.z's rows).
template <int K2>
__global__ void __launch_bounds__(256) gemm_rows_kernel(const GroupedArgs g, const __half* xh, int k, int n, int r_lo,
                                                        size_t svh_at) {
    const int j = blockIdx.z;
    const int r0 = g.bounds[j] + blockIdx.y * kGemmTokens, r1 = g.bounds[j + 1];
    if (r0 >= r1) return;
    const uint8_t* blob = g.w + (size_t) j * g.stride;
    gemm_block<K2>(reinterpret_cast<const uint16_t*>(blob), reinterpret_cast<const uint16_t*>(blob + svh_at),
                   xh + (size_t) (r0 - r_lo) * k, min(kGemmTokens, r1 - r0), k, n, blockIdx.x, [&](int t) {
                       const int r = r0 + t;
                       return g.y + (size_t) (g.out_ids ? g.out_ids[r] : r) * g.ldy;
                   });
}

/// W_inner fp16 bits [k, n]: one warp per tile.
template <int K2>
__global__ void dequant_kernel(const uint16_t* trellis, int k, int n, uint16_t* out) {
    constexpr int nw = 4 * K2;
    __shared__ uint32_t sw[8][nw];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x * 8 + warp;
    const int nts = n / 16;
    if (tile >= (k / 16) * nts) return;
    const uint32_t* g = reinterpret_cast<const uint32_t*>(trellis) + (size_t) tile * nw;
    if (lane < nw) sw[warp][lane] = g[lane];
    if (lane + 32 < nw) sw[warp][lane + 32] = g[lane + 32];
    __syncwarp();
    uint32_t st[8];
    lane_states<K2>(sw[warp], lane, st);
    const int kt = tile / nts, nt = tile % nts;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = (lane & 3) * 2 + ((j & 1) ? 1 : 0) + ((j & 2) ? 8 : 0);
        const int c = (lane >> 2) + ((j & 4) ? 8 : 0);
        out[(size_t) (kt * 16 + r) * n + nt * 16 + c] = __half_as_ushort(decode_dev_h(st[j]));
    }
}

// ---- dispatch ----------------------------------------------------------------------------------------------------

int slices_for(int k, int n, int m, int count) {
    if (m > kGemvMaxM) return 0;
    const int kts = k / 16;
    const int col_blocks = (n / 128) * count;
    // Enough blocks for every SM of a big card twice over, but at least 8 tiles a warp
    int s = 1;
    while (col_blocks * s < 2 * 84 && kts / (2 * s) >= 8) s *= 2;
    return s;
}

template <typename F>
int dispatch_k2(int k2, F&& f) {
    switch (k2) {
        case 2: return f(std::integral_constant<int, 2>{});
        case 3: return f(std::integral_constant<int, 3>{});
        case 4: return f(std::integral_constant<int, 4>{});
        case 5: return f(std::integral_constant<int, 5>{});
        case 6: return f(std::integral_constant<int, 6>{});
        case 7: return f(std::integral_constant<int, 7>{});
        case 8: return f(std::integral_constant<int, 8>{});
        case 10: return f(std::integral_constant<int, 10>{});
        case 12: return f(std::integral_constant<int, 12>{});
        case 14: return f(std::integral_constant<int, 14>{});
        case 16: return f(std::integral_constant<int, 16>{});
        default: return (int) cudaErrorInvalidValue;
    }
}

template <int K2, int M>
int launch_gemv(const GpuList& bt, int k, int n, int m, const float* xh, float* part, int slices, cudaStream_t st) {
    const int kts = k / 16;
    const int per = (kts + slices - 1) / slices;
    const size_t sm = sizeof(float) * (size_t) M * per * 16 + sizeof(uint32_t) * 8 * 2 * 4 * K2;
    if (sm > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(gemv_kernel<K2, M>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   (int) sm);
        if (e != cudaSuccess) return (int) e;
    }
    gemv_kernel<K2, M><<<dim3(n / 128, slices, bt.count), 256, sm, st>>>(bt, xh, part, k, n, m, slices);
    return (int) cudaGetLastError();
}

}  // namespace

size_t gpu_scratch_bytes(int k, int n, int m, int count) {
    count = std::min(count, kGpuListMax);
    const int s = slices_for(k, n, m, count);
    const size_t xh = (size_t) count * m * k * (s ? sizeof(float) : sizeof(__half));
    const size_t part = (size_t) count * s * m * n * sizeof(float);
    return ((xh + 255) & ~(size_t) 255) + part;
}

namespace {
int gemm_list(const GpuList& bt, int k, int n, int k2, int m, void* scratch, cudaStream_t st, bool gemv) {
    const int blocks_in = (m * (k / 128) + 7) / 8;
    if (gemv) {
        const int slices = slices_for(k, n, m, bt.count);
        float* xh = (float*) scratch;
        const size_t xh_bytes = (((size_t) bt.count * m * k * sizeof(float)) + 255) & ~(size_t) 255;
        float* part = (float*) ((char*) scratch + xh_bytes);
        had_in_kernel<float><<<dim3(blocks_in, bt.count), 256, 0, st>>>(bt, xh, k, m);
        int e = dispatch_k2(k2, [&](auto kc) {
            constexpr int K2 = decltype(kc)::value;
            switch (m) {
                case 1: return launch_gemv<K2, 1>(bt, k, n, m, xh, part, slices, st);
                case 2: return launch_gemv<K2, 2>(bt, k, n, m, xh, part, slices, st);
                case 3:
                case 4: return launch_gemv<K2, 4>(bt, k, n, m, xh, part, slices, st);
                default: return launch_gemv<K2, 8>(bt, k, n, m, xh, part, slices, st);
            }
        });
        if (e) return e;
        had_out_kernel<<<dim3((m * (n / 128) + 7) / 8, bt.count), 256, 0, st>>>(bt, part, n, m, slices);
        return (int) cudaGetLastError();
    }
    __half* xh = (__half*) scratch;
    had_in_kernel<__half><<<dim3(blocks_in, bt.count), 256, 0, st>>>(bt, xh, k, m);
    return dispatch_k2(k2, [&](auto kc) {
        constexpr int K2 = decltype(kc)::value;
        gemm_kernel<K2><<<dim3(n / 128, (m + kGemmTokens - 1) / kGemmTokens, bt.count), 256, 0, st>>>(bt, xh, k, n, m);
        return (int) cudaGetLastError();
    });
}
}  // namespace

int gpu_gemm(const Mul1Matrix* mats, const float* const* x, float* const* y, int count, int k, int n, int k2, int m,
             void* scratch, void* stream, int force) {
    std::string err;
    if (!shape_ok(k, n, k2, &err) || m <= 0 || count <= 0) return (int) cudaErrorInvalidValue;
    const bool gemv = force == 1 || (force == 0 && m <= kGemvMaxM);
    if (gemv && m > kGemvMaxM) return (int) cudaErrorInvalidValue;
    // Launches of up to kGpuListMax products share the scratch one after the other on the stream
    for (int b0 = 0; b0 < count; b0 += kGpuListMax) {
        GpuList bt{};
        bt.count = std::min(kGpuListMax, count - b0);
        for (int i = 0; i < bt.count; ++i) {
            bt.mats[i] = mats[b0 + i];
            bt.x[i] = x[b0 + i];
            bt.y[i] = y[b0 + i];
        }
        if (const int e = gemm_list(bt, k, n, k2, m, scratch, (cudaStream_t) stream, gemv)) return e;
    }
    return 0;
}

size_t gpu_grouped_scratch_bytes(int rows, int k) { return (size_t) rows * k * sizeof(__half); }

int gpu_gemm_grouped(const GroupedArgs& g, int count, int k, int n, int k2, int r_lo, int r_hi, int most, void* scratch,
                     void* stream) {
    std::string err;
    if (!shape_ok(k, n, k2, &err) || count <= 0 || r_lo < 0 || most < 0) return (int) cudaErrorInvalidValue;
    if (r_hi <= r_lo || most == 0) return 0;
    const cudaStream_t st = (cudaStream_t) stream;
    const size_t suh_at = trellis_u16(k, n, k2) * 2, svh_at = suh_at + 2 * (size_t) k;
    __half* xh = (__half*) scratch;
    const int warps = (r_hi - r_lo) * (k / 128);
    had_in_rows_kernel<<<(warps + 7) / 8, 256, 0, st>>>(g, count, xh, k, r_lo, r_hi, suh_at);
    if (const cudaError_t e = cudaGetLastError()) return (int) e;
    return dispatch_k2(k2, [&](auto kc) {
        constexpr int K2 = decltype(kc)::value;
        gemm_rows_kernel<K2><<<dim3(n / 128, (most + kGemmTokens - 1) / kGemmTokens, count), 256, 0, st>>>(
            g, xh, k, n, r_lo, svh_at);
        return (int) cudaGetLastError();
    });
}

int gpu_dequant_inner(const uint16_t* trellis, int k, int n, int k2, uint16_t* out, void* stream) {
    std::string err;
    if (!shape_ok(k, n, k2, &err)) return (int) cudaErrorInvalidValue;
    const int tiles = (k / 16) * (n / 16);
    return dispatch_k2(k2, [&](auto kc) {
        constexpr int K2 = decltype(kc)::value;
        dequant_kernel<K2><<<(tiles + 7) / 8, 256, 0, (cudaStream_t) stream>>>(trellis, k, n, out);
        return (int) cudaGetLastError();
    });
}

}  // namespace strata::poly::exl3
