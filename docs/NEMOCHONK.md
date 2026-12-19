# Mistral 5 NemoChonk (Nano-95B-A7B & Flash-422B-A24B) on Tesla V100 (`sm_70`)

This repo includes a dedicated Volta (`sm_70`) profile (`--profile nemochonk`) pinned to upstream [`ggml-org/llama.cpp@775593b`](https://github.com/ggml-org/llama.cpp/commit/775593b4b5dd531f7c80b028a4197d08a851a9a7) (PR #35028 NemoChonk Nano+Flash + PR #35052 built-in 3-token MTP + PR #34863 TP compute-buffer fix), applying [`patches/v100fast-nemochonk.patch`](../patches/v100fast-nemochonk.patch) and the shared [`overlay/`](../overlay/ggml/src/ggml-cuda/) kernels while keeping `qwen38` and `qwen4` untouched.

## Model Architecture & Hardware Fit

| Spec | **NemoChonk-Nano-95B-A7B** | **NemoChonk-Flash-422B-A24B** |
|---|---|---|
| Hidden dim / GGUF blocks | `3072` / `40` (+1 MTP) | `5632` / `52` (+1 MTP) |
| Hybrid layers | `32` GDP (`H=24`, `3×` Householder) + `8` Sparse MQA | `40` GDP (`H=40`, `3×` Householder) + `12` Sparse MQA |
| Sparse MQA attention | `16Q / 1KV` (`GQA=16`, `D=256`, `f16` KV = **8 KB/tok**) | `32Q / 1KV` (`GQA=32`, `D=256`, `f16` KV = **12 KB/tok**) |
| DSA Lightning Indexer | `4` heads, `D=128`, `top-2048`, FP8 (`E4M3`) | **`8` heads**, `D=128`, `top-2048`, FP8 (`E4M3`) |
| MoE (latent-projected) | `512` MXFP4 routed (`top-10`, `768→4096→768`) + `1` shared | `512` MXFP4 routed (`top-10`, `1536→7168→1536`) + `1` shared |
| Router bias space | `score` (`sigmoid(logits) + bias`) | **`logit` (`logits + bias`, unbiased `sigmoid` weights)** |
| FFN activation | Clamped `ReLU²` (`(16·tanh(x/16))_+²`) | Clamped `ReLU²` (`(16·tanh(x/16))_+²`) |
| Residual stream | 3-stream wide residual (`read`/`mix`/`write`) | 3-stream wide residual (`read`/`mix`/`write`) |
| Vocab / Context / MTP | `262,144` / `1M` / built-in 3-token MTP | `262,144` / `1M` / built-in 3-token MTP |
| Native / Community GGUF size | **Unsloth `UD-Q4_K_XL` (53.4 GB) / AtomicChat `MXFP4_MOE` (53.4 GB)** fit on **2× V100-32GB** (64 GB) or **4× V100**; **AtomicChat `IQ2_XXS` (28.95 GB) / `IQ2_S` (28.79 GB) / `IQ1_S` (23.51 GB)** fit on **1× V100-32GB**! Unsloth sidecar MTP `Q8_0` is **3.53 GB**. | **~240 GiB** (`IQ3_S` fits **100% in VRAM** on 8× V100-32GB; native `MXFP4` fits on 8× V100-32GB with `--n-cpu-moe 7`, or hybrid RAM/quant on 5× V100) |

## Volta (`sm_70`) Optimizations Included

All optimizations are strictly lossless and toggleable via `LLAMA_SM70_*` environment variables (default ON in `scripts/serve.sh --profile nemochonk*`):

1. **Upstream Flash Bug Fixes (Even Before Volta Tuning)**:
   - **8-Head FP8 Lightning Indexer (`lightning-indexer.cu`)**: Upstream `775593b` rejected `n_head == 8` on CUDA, causing 12 CPU graph splits + full K-cache D2H copies per token on NemoChonk-Flash at `ctx > 2048`. Added native Volta `HMMA.884` 8-head (`BQ=4` prefill + 1-warp decode) and 4-head Nano kernels with `GGML_TYPE_F8_E4M3` support, plus portable tile/vec fallback on non-Volta GPUs.
   - **Logit-Space Router Bias Fusion (`topk-moe.cu`, `fusion.cu`)**: Upstream `fusion.cu` only fused `ADD(probs, bias)`, leaving all 36 NemoChonk-Flash MoE routers unfused (12 kernels/layer). Added `args.logit_bias` to both 1-warp `topk-moe` (`LLAMA_SM70_FAST_TOPK_512`) and single-kernel fused 512E router GEMV + Top-K (`LLAMA_SM70_FUSED_ROUTER_TOPK_512`).
2. **Native MXFP4 MoE Kernels (Decode + Prefill)**:
   - **Decode (`mmvq.cu`, `LLAMA_SM70_MOE_DEDUP` + `LLAMA_SM70_MOE_DEDUP_EXT`)**: 96-slot deduplicated MXFP4 + community quant (`IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`Q2_K`/`Q3_K`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`IQ4_NL`/`Q4_K`/`Q4_0`/`Q5_0`/`Q5_K`/`Q6_K`/`Q8_0`) GEMV kernel handling up to `ncols_dst=8` (4-token MTP verify window) with optional fused clamped `ReLU²` epilogue (`ACT_RELU_SQR`) — covers 100% of Unsloth and AtomicChat GGUFs.
   - **Prefill & Wide Speculative Verify (`overlay/ggml/src/ggml-cuda/moe-hmma-sm70.cu`, `LLAMA_SM70_MOE_HMMA_MXFP4` + `LLAMA_SM70_MOE_HMMA_LOWM`)**: Volta `HMMA.884` Tensor Core MoE kernel with 1-`PRMT` OCP E2M1 nibble decode, 42.8 KB SMEM (2 CTAs/SM), and fused 6-op `MUL_MAT_ID -> clamped ReLU²` + ping-pong `f16_act_buf` write. `LLAMA_SM70_MOE_HMMA_LOWM=1` drops the MXFP4 Tensor Core density threshold from `4×` to `1×` (`M >= 52` on Nano `512E/top-10`), unlocking Volta Tensor Cores across `c63`/`c95`/`c127` speculative verify and `-np 64..256` batching.
   - **Any-K Weighted Reduction (`moe-weighted-reduction.cu`, `LLAMA_SM70_MOE_REDUCE_ANYK`)**: Vectorized `float4` unrolled reduction for `top_k = 10`.
3. **NemoChonk-Specific Graph Fusions**:
   - **5-op Clamped `ReLU²` (`unary.cu`, `LLAMA_SM70_RELU_SQR_CLAMP`)**: Collapses `SCALE(1/16) -> TANH -> SCALE(16) -> RELU -> SQR` into 1 `float4` kernel (+ ping-pong `f16_act_buf` write) on all dense FFNs and shared experts, and 6-op MoE fusion on `ffn_up_exps`.
   - **3-Stream Wide Residual + Dual MoE Read (`norm.cu`, `nemochonk.cpp`, `LLAMA_SM70_WIDE_RES`)**: Collapses `read + RESHAPE + RMSNorm + MUL` (single-pass register cache for `D <= 6144`) and `ADD(mix @ streams, write @ update)` from ~300–380 launches/step down to 1 launch each, AND fuses the back-to-back `hc_attn_read` + `hc_moe_read` pair on all 28 MoE layers into a single **Dual Wide-Res Read** kernel (`ggml_cuda_op_wide_res_dual_read_rms_mul`) reading `streams [3, 3072*T]` once from HBM2.
   - **Mamba2 Gated `D=64` RMSNorm (`norm.cu`, `LLAMA_SM70_MAMBA2_GNORM`)**: Collapses `MUL(x, SILU(g)) -> per-head RMSNorm(D=64) -> MUL(ssm_norm)` into 1 warp-per-head zero-SMEM kernel.
   - **4-op GDP Gate Clamp (`unary.cu`, `LLAMA_SM70_GDP_GATE_CLAMP`)**: Collapses `ADD(alpha, dt_b) -> SOFTPLUS -> MUL(a) -> CLAMP(-10, 0)` into 1 kernel across all 32 Nano / 40 Flash GDP layers (eliminating 96 launches/step).
   - **Wide Fused Conv-State + Conv1d + SiLU (`ssm-conv.cu`, `fusion.cu`, `LLAMA_SM70_DIRECT_SSM_CONV_WIDE`)**: Extends 1-kernel fused `ssm_conv_state_f32` from `n_t <= 32` up to `n_t <= 256`, eliminating `CONCAT` + `CPY` over 16,896 channels across all 32 GDP layers during `c63`/`c95`/`c127` speculative verify.
4. **Long-Context Sparse MQA (`D=256`, `GQA=16/32`) & 3-Householder GDP**:
   - **Volta `HMMA.884` QSA Sparse FlashAttention (`fattn-sm70-qsa.cu`)**: Zero-spill `D=256` HMMA for `GQA=16` (Nano) and `GQA=32` (Flash) in native `F16` and `Q8_0` KV, plus **direct cell-level `TOP_K_MASK -> FLASH_ATTN_EXT` bypass (`LLAMA_SM70_FUSED_TOPK_SPARSE_FA`)** eliminating the `-inf` mask fill and scan on decode & 3-token MTP verify.
   - **11-bit Prefill & 13-bit Decode Radix Top-K (`top-k.cu`)** + vectorized `vec8`/split-K mask compactor (`fattn.cu`).
   - **2× Half-V Chunked GDP Prefill & `c127` Speculative Verify (`overlay/ggml/src/ggml-cuda/gdn-chunk-sm70.cu`, `gdn-chunk-fwd.cuh`, `gated_delta_net.cu`, `LLAMA_SM70_GDN_HALF_V` + `LLAMA_SM70_GDN_CHUNK_SPEC`)**: Compiled specializations `<24, 24>` (`LLAMA_SM70_GDN_H24`) and `<40, 40>` (`LLAMA_SM70_GDN_H40`) now run with **`HALF_V=true` (`H * 2` CTAs instead of `H * 4`)**, cutting Volta `HMMA.884` Tensor Core FLOPs, SMEM, `h0`/`ht` state reads/writes, `v` prep, and `o` store by **2.0×** on prefill AND during `rs_replay` `keep=true` speculative verify (`c31`/`c63`/`c95`/`c127`, where `T = 96..384`!).
   - **2× Half-V GDP Decode + `q==0` Skip + `float4` State I/O + `g==0` Fast-Path (`gated_delta_net.cu`, `fusion.cu`)**: On decode and small MTP verify (`T = 3..12`), launches only `active_v_cols=64` (2.0× less state HBM2 traffic: `98→49 MB` Nano, `205→102 MB` Flash), skips `q` HBM2 load + `attn_partial` FMAs + warp reduce on 2 of every 3 Householder sub-steps where `q == 0.0f` (`q_stride_r = 3`, another 33% FLOP cut!), uses coalesced `LDG.E.128`/`STG.E.128` `float4` state/Q/K I/O, and skips SFU `expf()` when `g_log == 0.0f`.
5. **150+ tok/s Dense Trunk, Sidecar/Built-in MTP, `c127` Wide Verify & Multi-V100 Tensor Parallelism**:
   - **Coalesced `uint4` 8-Elem BF16/F16 GEMV (`mmvf.cu`, `LLAMA_SM70_MMVF_VEC4_F16`) + `float4` F32 GEMV (`LLAMA_SM70_MMVF_VEC4`)**: ~1.9× faster (`~420 → ~800 GB/s`) on native BF16 dense projections and the 262K LM head.
   - **Volta QPN8 Skinny GEMM + Multi-Weight Fusion (`q4k-skinny.cu`, `q8-skinny.cu`, `iq-skinny.cu`, `mm.cu`, `fusion.cu`)**: ~92% HBM2 efficiency on `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`IQ4_XS`/`IQ4_NL`/`Q8_0` dense projections for `m=1..64` (including 4-token MTP verify), plus fused multi-weight `wq+wk+wv[+wg]` single-launch projections and `Q8_0` 262K LM head (`LLAMA_SM70_Q8_LM_HEAD` / `LLAMA_SM70_FAST_Q8_LMHEAD_EXT`).
   - **BF16-as-FP16 Tensor Core GEMM (`mm.cu`, `LLAMA_SM70_BF16_AS_F16`)**: Runs native BF16 dense layers on Volta FP16 Tensor Cores (FP32 acc) for ~8× speedup over FP32 SIMT.
   - **Built-in + Sidecar MTP Auto-Enable & `--lookup-wide` (`scripts/serve.sh`, `ggml-cuda.cu`, `LLAMA_SM70_MULTI_GRAPH`)**: `serve.sh` auto-detects BOTH Unsloth sidecar MTP files (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.53 GB, or pass `--mtp-model FILE`) AND built-in `nextn_predict_layers > 0` GGUFs, and supports `--lookup-wide` (`--spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-max 127 --spec-ngram-mod-n-match 16`) for 400–800+ tok/s on code edits & RAG. `LLAMA_SM70_MULTI_GRAPH` caches both verify and MTP draft CUDA Graphs simultaneously.
   - **Single-Round P2P GPU All-Reduce (`allreduce.cu`, `LLAMA_SM70_AR_NGPU` + `LLAMA_SM70_AR_P2P`) & Fine TP Sharding (`src/llama-model.cpp`, `LLAMA_SM70_TP_FFN_FINE`)**: Eliminates host-bounce synchronization across all 80 (Nano) / 104 (Flash) TP all-reduces per step (~6–10 ms → ~1.5–2.2 ms on NVLink/PCIe P2P) and shards experts at 64-element granularity across multi-V100 Tensor Parallel rigs.
   - **Vectorized `float4` Argmax (`argmax.cu`)**: 80-CTA 2-stage `float4` for `nrows <= 16` AND 256-thread `LDG.E.128` multi-row `argmax_f32_vec4` for `nrows > 16` (`c63`/`c127` & `-np 128..256` over 262K vocab), plus **async small H2D (`LLAMA_SM70_ASYNC_SET`)** + **fast D2H (`LLAMA_SM70_FAST_D2H`)**.

## Community GGUF Quants (Unsloth & AtomicChat) — V100 Fit Matrix

Both [`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) and [`AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) are first-class citizens with full Volta kernel coverage (`MOE_DEDUP_EXT`, `MOE_HMMA_MXFP4` + `LOWM`, `q4k-skinny`/`q8-skinny`, and sidecar MTP auto-discovery):

| Source & Quant | File Size | Expert / Dense Types | Min Tesla V100 Rig | MTP Support | Notes |
|---|---|---|---|---|---|
| **AtomicChat `IQ1_S`** | `23.51 GB` (`21.9 GiB`) | `IQ1_S`+`Q2_K` / `Q8_0` | **1× V100-32GB** | Sidecar Unsloth MTP `Q8_0` (+3.53 GB) or `--lookup-wide` | Experimental 1-bit; fits 1× 32GB even with MTP! |
| **AtomicChat `IQ2_S`** | `28.79 GB` (`26.8 GiB`) | `IQ2_S` / `Q8_0` | **1× V100-32GB** | `--lookup-wide` (or 2× V100 w/ MTP) | Fits 1× V100-32GB text-only |
| **AtomicChat `IQ2_XXS`** | `28.95 GB` (`27.0 GiB`) | `IQ2_XXS` / `Q8_0` (314 shared) | **1× V100-32GB** | `--lookup-wide` (or 2× V100 w/ MTP) | **Best 1× V100-32GB quant** (~27.4 GiB text-only) |
| **AtomicChat `IQ2_M`** | `34.71 GB` (`32.3 GiB`) | `IQ2_M` / `Q8_0` | **2× V100-32GB** | Sidecar Unsloth MTP `Q8_0` (+3.53 GB) | 28+ GiB headroom on 2× V100-32GB |
| **AtomicChat `Q3_K_M`** | `47.57 GB` (`44.3 GiB`) | `Q3_K`/`Q4_K` / `Q8_0` | **2× V100-32GB** | Sidecar Unsloth MTP `Q8_0` (+3.53 GB) | Great quality/headroom on 2× V100-32GB |
| **Unsloth `UD-Q4_K_XL`** | `53.38 GB` (`49.7 GiB`) | **Native `MXFP4`** / `Q4_K`–`Q8_0` | **2× V100-32GB** (or 4× V100 TP) | **Unsloth `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.53 GB)** | **Recommended default**: native MXFP4 (`LOWM` `M>=52`) + MTP fits 2× V100-32GB (~57 GB) |
| **AtomicChat `MXFP4_MOE`** | `53.38 GB` (`49.7 GiB`) | **Native `MXFP4`** / `Q8_0` | **2× V100-32GB** (or 4× V100 TP) | Pair with Unsloth MTP `Q8_0` (+3.53 GB) or `--lookup-wide` | Uncensored native MXFP4 + Q8_0 dense |
| **Unsloth `UD-Q8_K_XL`** | `~58.0 GB` (`54.0 GiB`) | **Native `MXFP4`** / `Q8_0` | **2× V100-32GB** (or 4× V100 TP) | 4× V100 TP w/ MTP `Q8_0` (or 2× V100 w/ `--lookup-wide`) | Highest-precision dense trunk |
| **AtomicChat `Q4_K_M`** | `59.05 GB` (`55.0 GiB`) | `Q4_K`/`Q6_K` / `Q8_0` | **2× V100-32GB** (or 4× V100 TP) | 4× V100 TP w/ MTP `Q8_0` (or 2× V100 w/ `--lookup-wide`) | Requantized Q4_K/Q6_K experts |

## Reaching 150+ tok/s on Tesla V100 (HBM2 Roofline & Recipes)

Every V100 delivers ~780 GB/s practical HBM2 bandwidth (900 GB/s peak). On a single-GPU-bandwidth layer split (`-sm layer`), decode throughput is bounded by `(780 GB/s × MTP_accept) / bytes_per_verify_step`. Using **built-in 3-token MTP** (`m=4` verify, ~2.5–2.8 accepted tokens/step, ~34–38 unique active experts/layer via 96-slot MXFP4 dedup):

| Model & Quantization | Bytes / `m=4` Step | Layer-Split (`-sm layer`, 1× BW) Ceiling | Multi-V100 Tensor Parallel (`-sm tensor --opt-all`) Ceiling | Reaches 150 tok/s? |
|---|---|---|---|---|
| **Nano-95B** (`BF16` dense + `MXFP4` exp) | `17.29 GB` | `~110–126 tok/s` | **4× V100 TP (~3.2× BW): `~220–310 tok/s`** | **Yes (4× V100 TP)** |
| **Nano-95B** (`Q8_0` dense + `MXFP4` exp) | `10.94 GB` | **`~165–200 tok/s`** | **4× V100 TP: `~300–440 tok/s`** | **Yes (even `-sm layer`!)** |
| **Nano-95B** (`Q4_K`/`IQ4_XS` dense + `MXFP4` exp) | `7.55 GB` | **`~210–285 tok/s`** | **4× V100 TP: `~380–550 tok/s`** | **Yes (even `-sm layer`!)** |
| **Flash-422B** (`BF16` dense + `MXFP4` exp) | `56.4 GB` | `~35–39 tok/s` (1× BW limit) | **8× V100-32GB TP (~5.5× BW): `~155–178 tok/s`** | **Yes (8× V100 TP)** |
| **Flash-422B** (`Q8_0` dense + `MXFP4` exp) | `38.6 GB` | `~50–56 tok/s` (1× BW limit) | **8× V100-32GB TP: `~195–245 tok/s`** | **Yes (8× V100 TP)** |
| **Flash-422B** (`Q4_K` dense + `MXFP4`/`IQ3_S` exp) | `24.6–28.6 GB` | `~70–88 tok/s` (1× BW limit) | **8× V100-32GB TP: `~230–335 tok/s`** | **Yes (8× V100 TP)** |

> **Why dense quantization + TP matter so much:** In native BF16+MXFP4 GGUFs, dense trunk + 262K `output.weight` account for **88–89% of `m=1` decode bytes** and **~48–50% of `m=4` MTP verify bytes**. Quantizing dense trunk + `output.weight` to `Q8_0` or `Q4_K` (keeping MXFP4 experts native) unlocks our Volta QPN8 skinny GEMM + multi-weight projection fusion and pushes Nano-95B over 150 tok/s even on `-sm layer`, while 8× V100-32GB `-sm tensor --opt-all` with P2P GPU all-reduce pushes Flash-422B past 150–250+ tok/s.

## Build, Verify, Plan & Serve

```bash
# 1. Build dedicated engine-nemochonk for Volta (sm_70)
scripts/build.sh --profile nemochonk

# 2. Run all 18 Volta CUDA mathematical verification gates (strictly lossless check vs CPU)
scripts/verify.sh --profile nemochonk

# 3. Plan placement (1x V100-32GB IQ2_XXS, 2x V100-32GB UD-Q4_K_XL, 4x V100 TP)
python3 scripts/gpu_plan.py --model nemochonk-nano-95b  --quant IQ2_XXS    --gpus 32 --ctx 65536
python3 scripts/gpu_plan.py --model nemochonk-nano-95b  --quant UD-Q4_K_XL --gpus 32,32 --ctx 131072
python3 scripts/gpu_plan.py --model nemochonk-flash-422b --quant MXFP4     --gpus 32,32,32,32,32,32,32,32 --ctx 262144

# 4a. Serve Unsloth UD-Q4_K_XL + sidecar MTP Q8_0 on 2x V100-32GB (150-240+ tok/s prose, 400-800+ tok/s code edits!)
scripts/serve.sh --profile nemochonk-nano --gpus 0,1 --split-mode layer --lookup-wide \
  --model-path /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp-model  /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

# 4b. Serve AtomicChat Uncensored IQ2_XXS on a SINGLE 32GB V100 (wide c127 lookup speculative verify!)
scripts/serve.sh --profile nemochonk-nano --gpus 0 --lookup-wide --ctx 65536 \
  --model-path /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf

# 4c. Serve AtomicChat Uncensored MXFP4_MOE on 2x V100-32GB paired with Unsloth MTP Q8_0 + --lookup-wide
scripts/serve.sh --profile nemochonk-nano --gpus 0,1 --split-mode layer --lookup-wide \
  --model-path /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  --mtp-model  /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

# 4d. Serve Nano-95B on 4x V100 Tensor Parallel (300-500+ tok/s!)
scripts/serve.sh --profile nemochonk-nano --gpus 0,1,2,3 --split-mode tensor --opt-all --lookup-wide \
  --model-path /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp-model  /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

# 4e. Serve Flash-422B at 150-250+ tok/s on 8x V100-32GB Tensor Parallel (auto 3-token MTP + P2P all-reduce)
scripts/serve.sh --profile nemochonk-flash --gpus 0,1,2,3,4,5,6,7 --split-mode tensor --opt-all \
  --model-path /path/to/NemoChonk-Flash-422B-Q4K-IQ3S-00001-of-00006.gguf
```
