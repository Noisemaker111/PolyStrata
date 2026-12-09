// src/poly/qwen4_loop.cuh - CUDA kernels for Looped Qwen4-35B-A3B (HCPreFoldedWorkspaceEntry,
// HCPreFoldedCrossPassMixer, and LoopCD-Hidden per-stream RMS-matched extrapolation).
#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace strata::poly {

// Per-(row, stream) RMSNorm: out[r, s, d] = x[r, s, d] * rsqrt(mean_d(x^2) + eps) * w[s, d]
// Grid: (n_rows * hc, 1, 1), Block: (256, 1, 1)
__global__ static void k_q4_grouped_rms_norm_f32(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ out,
        int hc,
        int dim,
        float eps) {
    const int rs = blockIdx.x;
    const int s = rs % hc;
    const float* xr = x + (size_t) rs * dim;
    const float* ws = w + (size_t) s * dim;
    float* yr = out + (size_t) rs * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    __shared__ float smem[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / (float) dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * ws[i];
    }
}

// Fused HCPreFoldedWorkspaceEntry combine:
//   s_hat = ns * rms_per_stream(anchor)
//   delta_eff = delta * (rms_per_stream(anchor) / rms_per_stream(delta))
//   out = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta_eff
// Grid: (n_rows * hc, 1, 1), Block: (256, 1, 1)
__global__ static void k_q4_loop_entry_combine_f32(
        const float* __restrict__ anchor,
        const float* __restrict__ ns,
        const float* __restrict__ delta,
        const float* __restrict__ gs_eff,
        const float* __restrict__ gm_eff,
        float* __restrict__ out,
        int hc,
        int dim,
        float eps) {
    const int rs = blockIdx.x;
    const int s = rs % hc;
    const float* ar = anchor + (size_t) rs * dim;
    const float* nsr = ns + (size_t) rs * dim;
    const float* dr = delta + (size_t) rs * dim;
    const float* gsr = gs_eff + (size_t) s * dim;
    const float* gmr = gm_eff + (size_t) s * dim;
    float* yr = out + (size_t) rs * dim;

    float sa = 0.0f, sd = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float a = ar[i];
        const float d = dr[i];
        sa += a * a;
        sd += d * d;
    }
    __shared__ float smem_a[8], smem_d[8];
    for (int off = 16; off > 0; off >>= 1) {
        sa += __shfl_down_sync(0xffffffff, sa, off);
        sd += __shfl_down_sync(0xffffffff, sd, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem_a[threadIdx.x >> 5] = sa;
        smem_d[threadIdx.x >> 5] = sd;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ta = 0.0f, td = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) {
            ta += smem_a[i];
            td += smem_d[i];
        }
        const float rms_a = sqrtf(ta / (float) dim + eps);
        const float rms_d = sqrtf(td / (float) dim + eps);
        smem_a[0] = rms_a;
        smem_d[0] = rms_a / rms_d;
    }
    __syncthreads();
    const float rms_a = smem_a[0];
    const float ratio = smem_d[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float a = ar[i];
        const float s_hat = nsr[i] * rms_a;
        const float d_eff = dr[i] * ratio;
        yr[i] = a + gsr[i] * (s_hat - a) + gmr[i] * d_eff;
    }
}

// Fused HCPreFoldedCrossPassMixer combine:
//   delta_eff = delta * (rms_per_stream(x) / rms_per_stream(delta))
//   x = x + dk_eff * x + g_eff * delta_eff
// Grid: (n_rows * hc, 1, 1), Block: (256, 1, 1)
__global__ static void k_q4_loop_mixer_combine_f32(
        float* __restrict__ x,
        const float* __restrict__ delta,
        const float* __restrict__ g_eff,
        const float* __restrict__ dk_eff,
        int hc,
        int dim,
        float eps) {
    const int rs = blockIdx.x;
    const int s = rs % hc;
    float* xr = x + (size_t) rs * dim;
    const float* dr = delta + (size_t) rs * dim;
    const float* gr = g_eff + (size_t) s * dim;
    const float* dkr = dk_eff + (size_t) s * dim;

    float sx = 0.0f, sd = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float xv = xr[i];
        const float dv = dr[i];
        sx += xv * xv;
        sd += dv * dv;
    }
    __shared__ float smem_x[8], smem_d[8];
    for (int off = 16; off > 0; off >>= 1) {
        sx += __shfl_down_sync(0xffffffff, sx, off);
        sd += __shfl_down_sync(0xffffffff, sd, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem_x[threadIdx.x >> 5] = sx;
        smem_d[threadIdx.x >> 5] = sd;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tx = 0.0f, td = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) {
            tx += smem_x[i];
            td += smem_d[i];
        }
        smem_x[0] = sqrtf(tx / (float) dim + eps) / sqrtf(td / (float) dim + eps);
    }
    __syncthreads();
    const float ratio = smem_x[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float xv = xr[i];
        xr[i] = xv + dkr[i] * xv + gr[i] * (dr[i] * ratio);
    }
}

// Fused LoopCD-Hidden: ext = r + omega * (r - s_ref), per-stream RMS-matched back to r.
// Grid: (n_rows * hc, 1, 1), Block: (256, 1, 1)
__global__ static void k_q4_loop_cd_hidden_f32(
        float* __restrict__ r,
        const float* __restrict__ s_ref,
        float omega,
        int dim,
        float eps) {
    const int rs = blockIdx.x;
    float* rr = r + (size_t) rs * dim;
    const float* sr = s_ref + (size_t) rs * dim;

    float s_orig = 0.0f, s_ext = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float rv = rr[i];
        const float ev = rv + omega * (rv - sr[i]);
        s_orig += rv * rv;
        s_ext += ev * ev;
    }
    __shared__ float smem_o[8], smem_e[8];
    for (int off = 16; off > 0; off >>= 1) {
        s_orig += __shfl_down_sync(0xffffffff, s_orig, off);
        s_ext += __shfl_down_sync(0xffffffff, s_ext, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem_o[threadIdx.x >> 5] = s_orig;
        smem_e[threadIdx.x >> 5] = s_ext;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float to = 0.0f, te = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) {
            to += smem_o[i];
            te += smem_e[i];
        }
        smem_o[0] = sqrtf(to / (float) dim + eps) / sqrtf(te / (float) dim + eps);
    }
    __syncthreads();
    const float ratio = smem_o[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float rv = rr[i];
        rr[i] = (rv + omega * (rv - sr[i])) * ratio;
    }
}

// Entropy/drift-gated adaptive loop scalar (zero-extra-GEMM):
// Computes max_{t in [0, rows)} mean_{c in [0, hc)} (1 - cos(anchor[t, c], exit_r[t, c]))
// into *out_max_drift in a single 256-thread CTA (zero atomics, ~2 us for n=1).
// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ static void k_q4_loop_adaptive_drift_f32(
        const float* __restrict__ anchor,
        const float* __restrict__ exit_r,
        float* __restrict__ out_max_drift,
        int hc,
        int dim,
        int rows,
        float eps) {
    __shared__ float smem_dot[8];
    __shared__ float smem_a[8];
    __shared__ float smem_r[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    const float inv_hc = 1.0f / (float) hc;
    float max_drift = 0.0f;

    for (int t = 0; t < rows; ++t) {
        float row_dist = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t off = ((size_t) t * hc + c) * dim;
            const float* ar = anchor + off;
            const float* rr = exit_r + off;
            float s_dot = 0.0f, s_a = 0.0f, s_r = 0.0f;
            for (int i = tid; i < dim; i += blockDim.x) {
                const float a = ar[i];
                const float r = rr[i];
                s_dot = fmaf(a, r, s_dot);
                s_a = fmaf(a, a, s_a);
                s_r = fmaf(r, r, s_r);
            }
            for (int sh = 16; sh > 0; sh >>= 1) {
                s_dot += __shfl_down_sync(0xffffffff, s_dot, sh);
                s_a += __shfl_down_sync(0xffffffff, s_a, sh);
                s_r += __shfl_down_sync(0xffffffff, s_r, sh);
            }
            if (lane == 0) {
                smem_dot[warp] = s_dot;
                smem_a[warp] = s_a;
                smem_r[warp] = s_r;
            }
            __syncthreads();
            if (tid == 0) {
                float t_dot = 0.0f, t_a = 0.0f, t_r = 0.0f;
                for (int w = 0; w < nw; ++w) {
                    t_dot += smem_dot[w];
                    t_a += smem_a[w];
                    t_r += smem_r[w];
                }
                float cos_sim = t_dot * rsqrtf(t_a + eps) * rsqrtf(t_r + eps);
                cos_sim = fminf(1.0f, fmaxf(-1.0f, cos_sim));
                row_dist += (1.0f - cos_sim);
            }
            __syncthreads();
        }
        if (tid == 0) {
            const float d = row_dist * inv_hc;
            if (d > max_drift) max_drift = d;
        }
    }
    if (tid == 0) {
        *out_max_drift = max_drift;
    }
}

}  // namespace strata::poly
