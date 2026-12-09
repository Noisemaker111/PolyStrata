// src/poly/exl3_mul1.hpp - EXL3 linears quantized with the mul1 trellis codebook (turboderp-org/exllamav3), natively.
//
// A tensor y = x W (x [m, k], W [k, n]) is stored as
//   trellis [k/16, n/16, 8*k2] u16   tile (kt, nt) covers rows 16kt.., columns 16nt..; k2 = bits per weight in
//                                    half-bits (2K for K = 1..8, or 3 / 5 / 7 for 1.5 / 2.5 / 3.5)
//   suh [k], svh [n] fp16            input / output channel signs times scales
// and computes y = had128(had128(x * suh) W_inner) * svh, had128 = H_128 / sqrt(128) per 128-block (Sylvester order).
//
// Inside a tile the 256 weights are a ring of 128*k2 bits read MSB first across little-endian u32 words: position
// t's 16-bit state is the window ending at bit ((t+1)*k2)/2 (mod the ring).  Its weight is the fp16 value
// fma(1024 + bytesum(state * 0x83DCD12D), fp16 0x1eee, fp16 0xc931), and it sits at tile row/col kTilePerm[t]
// (the tensor-core fragment order exllamav3 stores).  exl3_mul1_ref.py is the same thing in numpy, checked against
// a published quant of Qwen4-35B-A3B-OBLITERATED (cos 0.9998 vs its Q8_0).
//
// Every kernel here (scalar, AVX2, CUDA) turns a state into the same fp16 value bit for bit; products differ only by
// fp32 summation order.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <functional>

namespace strata::poly {
class Workers;
struct CpuExpert;
}

namespace strata::poly::exl3 {

constexpr uint32_t kMul1Mult = 0x83DCD12Du;
constexpr float kHadScale = 0.088388347648f;   // 1 / sqrt(128), as exllamav3's had_r_128

/// One mul1 linear as the kernels read it (host or device pointers, by context).
struct Mul1Matrix {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;   ///< fp16 bits [k]
    const uint16_t* svh = nullptr;   ///< fp16 bits [n]
    int k = 0, n = 0;
    int k2 = 0;                      ///< bits per weight * 2
};

constexpr int tile_u16(int k2) { return 8 * k2; }
constexpr int tile_words(int k2) { return 4 * k2; }
inline size_t trellis_u16(int k, int n, int k2) { return (size_t) (k / 16) * (n / 16) * tile_u16(k2); }
/// Matrix shape the kernels take: k and n multiples of 128, k2 in 2..16 (integer K) or 3, 5, 7.
bool shape_ok(int k, int n, int k2, std::string* err = nullptr);

/// Tile position t -> row * 16 + col.
const std::array<uint16_t, 256>& tile_perm();

/// fp16 bits of a 16-bit state's weight (exllamav3 decode_3inst<2>), and the float it is.
uint16_t decode_half(uint16_t state);
float decode(uint16_t state);
float half_to_float(uint16_t h);
uint16_t float_to_half(float f);   ///< round to nearest even

/// State of position t (0..255) of one packed tile.
uint16_t tile_state(const uint16_t* tile, int k2, int t);

/// Rotated-basis W_inner [k, n] as floats (scalar, the definition).
void dequant_inner(const Mul1Matrix& w, float* out);

/// In place: v[i] *= pre[i] (fp16 bits, may be null), then H_128 / sqrt(128) per 128-block, then v[i] *= post[i].
void had128(float* v, int len, const uint16_t* pre, const uint16_t* post);

bool cpu_has_avx2();

/// Which CPU kernel a product takes.  Both AVX2 ones fall back to Scalar on a CPU without AVX2.
///   Scalar  the definition: fp16 codebook values, fp32 sums
///   Exact   AVX2, bit for bit the Scalar product (same values, same summation order)
///   Int16   AVX2, the fast one: each 128-block of the rotated activations quantized to int16 (absmax / 32767), and
///           a weight taken as the affine a * bytesum + c the fp16 codebook rounds (|diff| <= 2^-10, codebook std ~1).
///           The byte sums meet the activations in vpmaddubsw / vpmaddwd integer sums, no float per weight.
enum class CpuKernel { Scalar, Exact, Int16 };

/// y [m, n] = forward(x [m, k]) on the CPU, x and y fp32 row-major.  `workers` null: the calling thread alone.
void gemm_cpu(const Mul1Matrix& w, const float* x, float* y, int m, Workers* workers = nullptr,
              CpuKernel kernel = CpuKernel::Int16);
/// `count` independent products (a token's experts) in three passes over the pool instead of three each.
void gemm_cpu_batch(const Mul1Matrix* w, const float* const* x, float* const* y, int count, int m,
                    Workers* workers = nullptr, CpuKernel kernel = CpuKernel::Int16);

// ---- CUDA (exl3_mul1.cu); every pointer in a Mul1Matrix and below is device memory -------------------------------

/// Independent products of one shape, handed to the kernels by value (no device arrays, so a launch can be recorded
/// into a CUDA graph): entry b computes y[b] = forward(x[b]) with weights mats[b].
constexpr int kGpuListMax = 16;
struct GpuList {
    Mul1Matrix mats[kGpuListMax];
    const float* x[kGpuListMax];
    float* y[kGpuListMax];
    int count = 0;
};
/// Scratch for gpu_gemm() of `count` products (any count: they go kGpuListMax a launch through the same scratch).
size_t gpu_scratch_bytes(int k, int n, int m, int count);
/// y[b] = forward(x[b]) for b < count: host arrays of device pointers, x and y fp32 [m, k] / [m, n].  Small m (decode)
/// takes the CUDA-core GEMV, larger m the tensor-core GEMM (fp16 activations, fp32 sums).  Deterministic: no atomics.
/// Returns a CUDA error code (0 = cudaSuccess).  force: 0 auto, 1 GEMV, 2 GEMM.
int gpu_gemm(const Mul1Matrix* mats, const float* const* x, float* const* y, int count, int k, int n, int k2, int m,
             void* scratch, void* stream, int force = 0);
/// A launch of `count` experts' products, each over its own rows (a prompt's routed experts, grouped by expert).
/// Expert j's blob (trellis | suh | svh) is at w + j * stride, and its rows are r in [bounds[j], bounds[j + 1])
/// (device array).  Row r reads x row in_ids[r] (or r), ldx floats apart, and writes y row out_ids[r] (or r), ldy
/// floats apart.  Device pointers.
struct GroupedArgs {
    const uint8_t* w = nullptr;
    size_t stride = 0;
    const int32_t* bounds = nullptr;
    const int32_t* in_ids = nullptr;
    const float* x = nullptr;
    int ldx = 0;
    const int32_t* out_ids = nullptr;
    float* y = nullptr;
    int ldy = 0;
};
/// Scratch for gpu_gemm_grouped() of `rows` rows of k inputs.
size_t gpu_grouped_scratch_bytes(int rows, int k);
/// The tensor-core GEMM of gpu_gemm() for every row in [r_lo, r_hi) = [bounds[0], bounds[count]) (host copies of
/// the first and last bounds), `most` the most rows an expert has.  Each row's product is the one gpu_gemm(force 2)
/// gives that row alone.  Returns a CUDA error code.
int gpu_gemm_grouped(const GroupedArgs& g, int count, int k, int n, int k2, int r_lo, int r_hi, int most, void* scratch,
                     void* stream);
/// W_inner [k, n] fp16 bits from one device trellis (tests).
int gpu_dequant_inner(const uint16_t* trellis, int k, int n, int k2, uint16_t* out, void* stream);

// ---- Routed experts in a GGUF ------------------------------------------------------------------------------------
//
// tools/exl3_gguf.py writes a layer's routed experts as blk.N.ffn_{gate,up,down}_exps.exl3, I8 [blob, n_expert]: one
// blob an expert, trellis | suh | svh, every expert of a tensor at the same bit rate.  So the engine's expert cache,
// mirror and staging copy them as any expert's bytes, and only the products know the format.  A layer's types say
// the bit rate (type_of(k2)): ids no GGUF type has, which every ggml kernel check turns down.

constexpr uint32_t kTypeBase = 0x45330000u;
constexpr uint32_t type_of(int k2) { return kTypeBase | (uint32_t) k2; }
constexpr bool is_type(uint32_t t) { return (t & 0xffff0000u) == kTypeBase; }
constexpr int k2_of(uint32_t t) { return (int) (t & 0xffffu); }
inline size_t blob_bytes(int k, int n, int k2) { return trellis_u16(k, n, k2) * 2 + 2 * (size_t) k + 2 * (size_t) n; }
/// The bit rate whose blob of a k x n matrix is `bytes` long; 0: none.
int blob_k2(size_t bytes, int k, int n);
inline Mul1Matrix blob_view(const uint8_t* blob, int k, int n, int k2) {
    const uint16_t* tr = reinterpret_cast<const uint16_t*>(blob);
    const uint16_t* suh = tr + trellis_u16(k, n, k2);
    return {tr, suh, suh + k, k, n, k2};
}

/// The CPU kernel the engine's products take: Int16, or Exact with STRATA_EXL3_CPU=exact (read once).
CpuKernel engine_cpu_kernel();

/// poly::cpu_experts() for routed experts of types type_of(k2) (cpu_experts.hpp: same arguments, same sums in the
/// same order; tokens a few at a time, an expert several of them chose read once for all of them).
void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, uint32_t gu_type, uint32_t u_type,
                 uint32_t d_type, int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb);

// ---- Loading from an EXL3 safetensors model ---------------------------------------------------------------------

/// One linear's tensors read from the files, host memory.
struct HostLinear {
    std::vector<uint16_t> trellis, suh, svh;
    int k = 0, n = 0, k2 = 0;
    Mul1Matrix view() const { return {trellis.data(), suh.data(), svh.data(), k, n, k2}; }
};

/// The tensor table of an EXL3 model directory (every *.safetensors in it) or of one file.
class Exl3Model {
public:
    std::string open(const std::string& path);   ///< "" on success
    bool has(const std::string& name) const;
    /// key without suffix, e.g. qwen4_expert_key(0, 10, "gate_proj").  Requires the mul1 marker; reads suh/svh, or
    /// unpacks su/sv sign bitfields where an older file has those.
    std::string read_linear(const std::string& key, HostLinear& out) const;

private:
    struct Entry { int file; std::string dtype; std::vector<int64_t> shape; uint64_t begin, end; };
    std::string read_raw(const std::string& name, std::vector<uint8_t>& bytes, const Entry** e = nullptr) const;
    std::vector<std::string> files_;
    std::vector<uint64_t> data_start_;
    std::vector<std::pair<std::string, Entry>> table_;   ///< sorted by name
    const Entry* find(const std::string& name) const;
};

/// exllamav3's names for Qwen4-35B-A3B (architecture/qwen4_exp.py).
std::string qwen4_expert_key(int layer, int expert, const char* proj);   ///< proj: gate_proj / up_proj / down_proj
std::string qwen4_shared_expert_key(int layer, const char* proj);

}  // namespace strata::poly::exl3
