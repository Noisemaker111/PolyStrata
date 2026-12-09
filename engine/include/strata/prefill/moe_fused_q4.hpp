// include/strata/prefill/moe_fused_q4.hpp - the fused int8 prompt-expert kernels for Qwen4-35B-A3B's UD-IQ4_XS experts (n_embd 2048, n_ff 512,
// IQ4_XS gate/up + Q4_K down): the copy of moe_fused_iq.cu that src/prefill/moe_fused_iq_q4.cu compiles in its own namespace (CUDA), for
// strata-poly's prompt reads (engine.cpp moe_rows, opt-in STRATA_PF_FUSED=1).  The grouping tables (fused::group_bounds, group_bytes,
// act_bytes) do not depend on the shape and are moe_fused.cu's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused_q4 {

constexpr int kQ4Embd = 2048, kQ4FF = 512;   ///< the shape this copy is compiled for
constexpr int kQ4MaxBatch = 256;             ///< experts per launch (moe_fused.hpp's kMaxBatch)

#if !defined(STRATA_FUSED_Q4_TU)
struct Batch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kQ4MaxBatch] = {};
};
struct NativeGeom {
    int gu_type = -1, d_type = -1;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
};
/// x [rows][cols] FP32 -> int8 per 32 values in natural order (fused::act_bytes(rows, cols)).
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);
/// STRATA_PF_FUSED=1 on this card and the kernels set up for the IQ4_XS gate/up + Q4_K down pair.
bool native_rows_supported(int gu_type, int d_type);
/// Experts [gu.e0, gu.e1) of a group whose tables fused::group_bounds wrote into `scratch` (n_expert of them, n rows in all): gate/up at
/// gu.blob[e - e0] (+ g.up_off), down at down.blob[e - e0] + g.down_off; H in `ha` (fused::act_bytes(n, 512)); grouped row r's down result
/// into dm row dm_row[r].  `src[r]`: the row of `xa` a grouped row reads.
void experts_native_rows(const Batch& gu, const Batch& down, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                         const void* xa, const int32_t* src, void* ha, float* dm, const int32_t* dm_row, void* stream);
#endif

}  // namespace strata::prefill::fused_q4
