# EXL3 routed experts

strata-poly can run a model's routed experts from an EXL3 quant made with
[exllamav3](https://github.com/turboderp-org/exllamav3) and its `mul1` codebook. Everything else (attention, shared
experts, router, embeddings, the PLE table) still comes from a GGUF. This is opt-in: a GGUF without EXL3 tensors
loads and runs exactly as before.

## Making the model

```
python tools/exl3_gguf.py --gguf BASE-00001-of-00002.gguf --exl3 EXL3_DIR --out OUT/NAME-00001-of-00002.gguf
```

`BASE` is the GGUF of the same model (for Qwen4-35B-A3B, its Q8_0). Each layer's routed experts become
`blk.N.ffn_{gate,up,down}_exps.exl3`: one byte blob per expert, the EXL3 trellis followed by its two sign/scale
vectors. The engine copies those blobs between disk, RAM and VRAM like any other expert. A split GGUF stays split:
hardlink BASE's other shards next to the output under the same names. The tool checks that every expert of a tensor
has the same bit rate. `python tools/test_exl3_gguf.py` checks the tool on a tiny model.

## How it runs

- Experts in VRAM: the CUDA kernels in `engine/src/poly/exl3_mul1.cu` (CUDA builds only; on HIP and Metal the EXL3
  experts run on the CPU).
- Experts in RAM: `engine/src/poly/exl3_mul1.cpp`. By default the Int16 kernel: the rotated activations are
  quantized to int16 per 128 values and the weights decoded as integers, 16 to a register: each weight's 16-bit
  trellis state comes out of two byte shuffles and two multiplies whose source offsets are fixed when the kernel is
  compiled for its bit rate (4-bit takes the odd states as whole bytes), and its value is `a * state_bytesum + c`.
  A token or a few (up to 8, 128 experts) split each matrix by 128-row block so every thread reads one contiguous run
  of RAM; more tokens split by 64 columns. Both add the blocks in the same order, so a token gets the same bits
  however many tokens share the call (`exl3_mul1_test`). A layer's CPU experts are one round of the threads, each task
  waiting only for the earlier ones it reads. `STRATA_EXL3_CPU=exact` takes the slower kernel that matches the
  definition bit for bit.
- Prompts: a batch of 32 tokens or more takes the same path as a GGUF's (routing, staging the experts outside VRAM,
  the CPU's share), with `exl3::gpu_gemm_grouped()` in place of MMQ: one tensor-core launch for a run of experts,
  each over its own tokens, read by token and written by place.  A row's product is the one `gpu_gemm()` gives it
  alone, bit for bit (`exl3_mul1_test`).  `STRATA_EXL3_ROWS=0` sends prompts through the per-token path instead.

## Checking quality

`python tools/poly_kld.py --base BASE.kld --dump engine/build/poly_logits_dump.exe --model OUT.gguf` gives the KL
divergence and Same top-p against a llama.cpp `--kl-divergence-base` file (for example one made with the model's
Q8_0), computed the way `llama-perplexity --kl-divergence` does. It runs the model once over every chunk of the base
file's corpus (`poly_logits_dump --sequences`); arguments it does not know go to `poly_logits_dump`, such as
`--no-gpu-experts`. `python tools/test_poly_kld.py` checks the scorer.

## Measured

On an RTX 3070 PC with a Ryzen 9 3900X (RAM reads 41-46 GB/s), one token's 8 Qwen4-35B-A3B experts (24 matrices),
from `exl3_mul1_test --bench --threads 12`, 2026-12-06 (the engine's layer takes 2 and 4 tokens in 761 and 1,534 us at
4-bit, 33 GB/s):

| | 4-bit | 6-bit |
|---|---|---|
| CPU Int16, 12 threads, the engine's layer (`cpu_experts`) | 384 us (32.7 GB/s) | 468 us at 5-bit (33.6 GB/s) |
| CPU Int16, 12 threads, 24 products one by one | 449 us (28.0 GB/s; 765 us before 16-bit lanes) | 599 us (31.5 GB/s; 764 before) |
| CPU Int16, 1 thread | 2,695 us (4.7 GB/s; 5,597 before) | 3,380 us (5.6 GB/s) |
| CPU Exact, 12 threads | 1086 us (11.6 GB/s) | 1066 us (17.7 GB/s) |
| GPU, one token (m=1) | 64-82 us (154-198 GB/s) | 70 us (269 GB/s) |
| GPU, 512 tokens | 1.51 ms (17.1 TFLOP/s) | 1.55 ms (16.6 TFLOP/s) |
| GPU, one layer of a 2,048-token prompt (256 experts, 8 a token, grouped) | 8.00 ms (12.9 TFLOP/s) | 8.13 ms (12.7 TFLOP/s) |

The Int16 kernel's products differ from the exact ones by at most 2.8e-4 of the largest output (cosine 0.99999997 or
better), on random tensors and on a real 6-bit expert of Qwen4-35B-A3B-OBLITERATED.

A whole model: `mazinb/Qwen4-35B-A3B-OBLITERATED-EXL3-6.0bpw` (6 bits for every routed expert) with the Q8_0's
attention, shared experts and PLE table, on the same PC, 2026-12-06 (`tools/poly_bench.py`, latest's arguments, no
expert profile; 952 of 10,496 experts in VRAM with per-token prompts, 778 with batched ones, whose buffers take VRAM
between prompts):

| | EXL3, per-token prompts | EXL3, batched prompts | DP-Q6Q8-29G (GGUF) |
|---|---|---|---|
| KLD against Q8_0, 32 x 512 tokens | 0.0226 (0.0219 an earlier run) | 0.0224 | 0.0223 (llama.cpp) |
| Same top-p | 95.81% (95.78%) | 95.72% | 95.77% (llama.cpp) |
| Prompt, 2,048 tokens | 43.7 tok/s | 358-431 tok/s | 183 tok/s |
| Prompt, 14,800 tokens | 289 s (51 tok/s) | 11.0 s (1,345 tok/s) | 12.0 s (1,235 tok/s) |
| Decode after 2,048 / 14,800 tokens | 24.4 / 20.7 tok/s | 23.3 / 21.7 tok/s | 23.4 / 18.9 tok/s |
| Solo turn (4,096-token prompt): prompt, decode (`--chats`) | 49.8 tok/s, 23.7 tok/s | 736 tok/s, 25.9 tok/s | |
| 1 / 2 / 3 / 4 chats at once (2,048-token prompts, 128 tokens each), total | 19.2 / 21.1 / 19.4 / 30.4 tok/s | 27.8 / 33.8 / 35.5 / 41.9 tok/s | |

The KLD rows are the same day's runs of one build, `STRATA_EXL3_ROWS=0` and not; the two differ by less than their
error (+-0.0010).  The 14,800-token answer's tokens are the same either way.  At the same size the EXL3 experts
match the GGUF's quality, read prompts faster and decode about as fast.  The experts' products are now a small part of
a prompt: 40 x 8.1 ms = 0.33 s of the 2,048-token prompt's 4.8-5.7 s, where the experts outside VRAM (21.7 GiB) are
copied to the card for each batch (not broken down further yet).
A GGUF model's results do not change: UD-IQ4_XS's logits (`poly_logits_dump --freeze-experts --gpu-experts 800`)
are byte-identical to `3f1471e`'s.

### OBLITERATED 4.59 bpw mul1 (our own quant) against latest's UD-IQ4_XS

Our exllamav3 v1.7.0 quant of the BF16 checkpoint (`convert.py -b 4.5 -hq -cb mul1`: 21 layers' experts at 4 bits,
19 at 5, 16.9 GiB of experts), packed onto the Q8_0's attention, shared experts and PLE table with
`tools/exl3_gguf.py` (2 min, 22.2 GB shard 1). RTX 3070 + 3900X, 2026-12-06, this branch rebased on `jonslatest`
`e7e4532`, one build for both models, `poly_bench --prompt-tokens 14800 --max-tokens 256 --chats 1,2,3,4`, two
interleaved runs each:

| | EXL3 mul1 4.59 bpw | UD-IQ4_XS (latest) |
|---|---|---|
| KLD against Q8_0, 32 x 512 (`tools/poly_kld.py`) | 0.0342 | 0.0546 |
| Same top-p | 94.98% | 94.04% (93.81% in llama.cpp) |
| Ready | 3.38-3.71 s | 2.81-3.60 s |
| Prompt, 14,800 tokens | 12.0-12.1 s (1,226 tok/s) | 9.3-10.3 s (1,441-1,589 tok/s) |
| Decode after it, solo | 38.3-38.5 tok/s | 87.5-96.3 tok/s |
| 1 / 2 / 3 / 4 chats at once, total | 25.5 / 43.2 / 48.3 / 57.5 tok/s | 48.3 / 86.8 / 102.7 / 123.8 tok/s |

Latest without its expert profile gives the same speed (solo 86.7, 4 chats 122.9), so the gap is the EXL3 experts'
products, not placement. The packed model scores better than the Colab run's 94.73% / 0.0371 because attention stays
Q8_0 here.

The CPU kernel since (16-bit lanes with compile-time trellis offsets, whole-row k-block tasks, a layer in one round of
the threads), same PC and day, `poly_bench` as above (old build and new interleaved, then new, latest, new):

| | EXL3 before | EXL3 now | UD-IQ4_XS (latest) |
|---|---|---|---|
| KLD / Same top-p (`tools/poly_kld.py`) | 0.0342 / 94.98% | 0.0346 / 94.91% | 0.0546 / 94.04% |
| Decode after 14,800 tokens, solo | 37.1-39.1 tok/s | 51.6-53.7 tok/s | 89.3 tok/s |
| 1 / 2 / 3 / 4 chats at once, total | 25.3-26.8 / 44.8-45.4 / 46.9-49.2 / 57.8-58.7 | 35.6-37.0 / 65.8-66.1 / 73.6-76.1 / 90.1-90.7 | 48.9 / 84.6 / 101.2 / 124.7 |
| Prompt, 14,800 tokens | 10.0-12.1 s | 11.9-12.2 s | 9.7 s |

Where a token's time goes, after a 2,048-token prompt with no drafts (`--no-draft --lookup 0 --expert-swaps 0
--cpu-share 0`, so both models keep the same 34-36% of their experts in VRAM): EXL3 23.1 ms, latest 20.0. The CPU
experts' layer (5.3 experts on average) takes 316 us against latest's 258 (344 before one round), 2.3 ms of the 3.1 ms
gap; per byte that is 26 GB/s against 28 at 8 experts (555 us against 473), and EXL3's experts are 8% bigger (4.59 bits
against 4.25). The GPU's EXL3 products and the rest are the other 0.8 ms. Workers that never sleep, wider or narrower
tasks gave nothing more. With drafts the gap per token is the same: after the 14,800-token prompt (`poly_bench`
without `--chats`) EXL3 wrote 68.5 tok/s and latest 92.3, EXL3 in steps of 39.7 ms for 2.9 tokens (162 of 179 drafts
kept), latest 35.1 ms for 3.6 (177 of 202), so 3.8 ms more a token, against 3.1 without drafts. Latest's answer also
keeps more drafts. To match latest the CPU experts would have to read about 1.3x faster in the engine than they do
(26 GB/s there, 33 in `exl3_mul1_test`), or the experts be the size of latest's.
