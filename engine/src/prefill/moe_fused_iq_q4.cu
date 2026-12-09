// src/prefill/moe_fused_iq_q4.cu - the fused int8 prompt-expert kernels (moe_fused_iq.cu, upstream Strata #8211) compiled a third time for
// Qwen4-35B-A3B's expert shape (n_embd 2048, n_ff 512) WITH the K-quant down dispatch (STRATA_FUSED_GEO_KQD: the UD-IQ4_XS pair, IQ4_XS gate/up +
// Q4_K down), so strata-poly's Qwen4 prompt reads (engine.cpp moe_rows, STRATA_PF_FUSED=1) take one gate/up+SwiGLU launch and one down launch a
// round instead of PolyStrata's per-run grouped GEMMs.  The copy mechanism is moe_fused_iq_q36.cu's: the original is included with the shape
// override and its namespace renamed (strata::prefill::fused_q4).  CUDA only.  API: include/strata/prefill/moe_fused_q4.hpp.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

#include "strata/core/emulate.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/prefill/pf_fused_override.hpp"

#define STRATA_FUSED_GEO_N_EMBD 2048
#define STRATA_FUSED_GEO_N_FF 512
#define STRATA_FUSED_GEO_KQD 1
#define fused fused_q4
#include "moe_fused_iq.cu"
#undef fused
#undef STRATA_FUSED_GEO_KQD
#undef STRATA_FUSED_GEO_N_EMBD
#undef STRATA_FUSED_GEO_N_FF

#define STRATA_FUSED_Q4_TU 1
#include "strata/prefill/moe_fused_q4.hpp"

namespace strata::prefill::fused_q4 {
static_assert(kMoeEmbd == kQ4Embd && kMoeFF == kQ4FF && kMaxBatch == kQ4MaxBatch, "the Qwen4 shape");
static_assert(sizeof(Batch) == 2 * sizeof(int) + kQ4MaxBatch * sizeof(const uint8_t*) && offsetof(Batch, blob) == 2 * sizeof(int),
              "fused_q4::Batch as moe_fused_q4.hpp declares it");
static_assert(sizeof(NativeGeom) == 2 * sizeof(int) + 4 * sizeof(size_t) && offsetof(NativeGeom, up_off) == 2 * sizeof(int) + 2 * sizeof(size_t),
              "fused_q4::NativeGeom as moe_fused_q4.hpp declares it");
}  // namespace strata::prefill::fused_q4

namespace strata::prefill::fused {
bool requested();
}  // namespace strata::prefill::fused
namespace strata::prefill::fused_q4 {
// the one function of moe_fused.cu (outside the renamed copy) the kernels' rules call: the same answer for every copy
bool requested() { return strata::prefill::fused::requested(); }
}  // namespace strata::prefill::fused_q4
