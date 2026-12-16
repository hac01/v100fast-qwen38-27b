# DeepSeek V4.1-Flash on the V100 rig

For one V100-32GB plus three or four V100-16GB cards (150 W, PCIe x16/x8), 64 GB of DDR4 ECC and an NVMe drive.
Sizes are from Strata's fit calculator (`strata_control/dsv41_fit.py`, decimal GB); speeds are other people's
measurements, quoted as such. Nothing here has run on this rig yet.

## What the model needs

DeepSeek-V4.1-Flash-1214 (`news261214`, Dec 14 2026 — drop-in checkpoint for `deepseek41`): 552B backbone + 196B Engram
(763B total, 8B active prefill / 16B active decode), 40 layers, `hidden_size = 5120`, `moe_intermediate_size = 2304`,
384 routed experts per layer (6 per token + 1 shared), CSA2 Compressed Sparse Attention 2 with a 32-head Lightning Indexer
(`index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`, `candidate_block_size = 8`, 1M native context),
hyper-connections, a 110.6 GB Engram table, and an 8 GB DSpark drafter (`dspark_block_size = 5`, Markov head).

| Pack | Experts | Dense | Model | Quality against the original (Strata's numbers) |
| --- | ---: | ---: | ---: | --- |
| ISTA-DAS **Coder** | 66.0 | 6.1 | **72.1** | keeps 192 of 384 experts per layer; strong on code, weaker elsewhere |
| ISTA-DAS 1.75 bpw (IQ1_M) | 114.6 | 6.2 | 120.7 | perplexity +21% |
| ISTA-DAS **2.00 bpw** | 132.1 | 6.2 | **138.2** | perplexity +16%; code +8.5% |
| ISTA-DAS 2.25 bpw | 149.1 | 6.2 | 155.2 | perplexity +7.7-8.3%; code +3.5% |

All packs share one Engram file (110.6 GB, IQ4_NL). It stays on the NVMe drive: each token reads a few rows of it, so
keep the model folder on NVMe. It is not counted in RAM.

## What fits here

Usable VRAM after ~1.15 GB of engine reserve per card: about 80 GB on four cards, 96 GB on five. Take off ~6 GB of dense
weights and ~3 GB of KV and buffers.

| Pack | 4 cards (32 + 3×16) | 5 cards (32 + 4×16) |
| --- | --- | --- |
| **Coder** | every expert on the GPUs | every expert **and** the DSpark drafter on the GPUs |
| 1.75 bpw | ~43 GB of experts in RAM | ~28 GB in RAM |
| **2.00 bpw** | ~61 GB in RAM: more than 64 GB leaves, part read from SSD | **~45 GB in RAM**: fits |
| 2.25 bpw | read from SSD | ~62 GB in RAM: too tight, part read from SSD |

**Recommendation**

- **For code and agents: the Coder pack**, on either rig. Every expert sits in VRAM, which is what makes DeepSeek fast
  (Strata measured ~59 tok/s with all Coder experts in VRAM on 4× R9700; V100s will be slower, not measured).
- **For general use: 2.00 bpw on five cards**, or 1.75 bpw on four. Strata's engine fills the GPUs with the most-used
  experts first (a routing profile ships with each pack), so the ~45 GB in RAM is the less-used tail.
- Use **Full quality** (6 experts per token, `--full-quality`): Strata's "Faster" mode drops to 5 experts, which is an
  extra quality change on top of the 2-bit pack.

Reference points on V100s (Strata engine, CUDA 12 build): 3× V100-PCIe-32GB with 128 GB RAM, 2.00 bpw: 17-22 tok/s
decode, 176 tok/s on a 7K prompt. 4× V100-SXM2 (32+32+16+16 GB, the same 96 GB as the five-card rig here) with 248 GB RAM,
2.00 bpw, 1M context: 24-27 tok/s decode, 392-1,072 tok/s prompts. With 64 GB of RAM, expect the lower end of these
for 2.00 bpw and more for Coder.

## Which engine

**Use Strata's DeepSeek engine (`strata-dsv41`), not this repo's.** Neon's pinned llama.cpp does have a `deepseek41`
model, but:

- it places experts statically (`--n-cpu-moe` keeps the *first* N layers' experts in RAM), while Strata ranks experts by
  how often they are used and keeps the hot ones on the GPUs, with a RAM store and SSD reads for the rest;
- the v100fast kernels do not reach this model: the sparse attention, hyper-connection and router fusions are wired to
  the Qwen4 graph and shapes, and the fast GEMV paths cover Q4_K-Q6_K, IQ4 and Q8_0, not the 1-2-bit expert types;
- Strata has the DSpark drafter, parallel slots, a Volta build path and measured V100 runs.

## Setting it up (Strata, CUDA 12)

The DeepSeek engine has no prebuilt V100 package (the packages are CUDA 13, which cannot target Volta), so setup
compiles it from a source checkout with a CUDA 12.x toolkit. The `Strata-v100-wave2` checkout on this machine already
carries the V100 tuning rounds.

```sh
# on the V100 box, from a Strata source checkout (CUDA 12.x toolkit, CMake, Ninja, a C++ compiler)
python setup.py --family deepseek41 --model ISTA-DAS-Coder --build      # code and agents
python setup.py --family deepseek41 --model IST-DAS-2.00bpw --build     # general use, five cards
```

Then start it with all cards, the 32 GB card as Main (Strata picks the card with the most memory for the output head):

```sh
strata launch --family deepseek41 --model ista-das-coder --full-quality
strata launch --family deepseek41 --model ist-das-2.00bpw --full-quality --gpu 0,1,2,3,4
```

`strata launch --plan` prints what it will put where before anything loads; check it says all experts in VRAM for the
Coder. `strata launch --tune quick` then tries DSpark on/off, a shorter draft block and thread counts (5-10 minutes).
Apply the 150 W cap yourself (`sudo nvidia-smi -pl 150`); decode here is bound by memory and host RAM, so the cap
costs little.

Disk: Coder 191 GB, 2.00 bpw 257 GB (both include the 111 GB Engram and the 8 GB drafter).

## Running in this engine (`--profile deepseek41`)

For the 2.00 bpw pack with RAM offload, Strata's hot-expert placement still wins over static layer-prefix `--n-cpu-moe`.
For the **ISTA-DAS-Coder** pack (every expert fits in VRAM on 4× V100) or testing DeepSeek-V4.1 directly in `engine-qwen4`,
this branch now includes:

- **Planner & launcher**: `python3 scripts/gpu_plan.py --model deepseek-v4.1-flash --gpus auto` and
  `scripts/serve.sh --profile deepseek41 --model-path <first.gguf> [--draft-path <dspark.gguf>] --plan --opt-all`
  (keeps Engram lazy-mmap'd on NVMe, defaults to lossless 256K `f16` KV, wires `--draft-path` to `--spec-type draft-dspark`
  with `--spec-draft-n-max 5` or `ngram-mod,draft-dspark` with `--lookup`, and enables `LLAMA_SM70_SKINNY_N5120_2CTA=1` for
  `hidden_size = 5120`).
- **Opt-in Volta kernels** (gated in `scripts/verify.sh --profile qwen4`, enabled together by `--opt-all`):
  - `LLAMA_SM70_MOE_DEDUP_EXT=1` / `LLAMA_SM70_MOE_HMMA_EXT=1`: 64-slot Volta decode dedup (`nt <= 6` for DSpark 5-token verify windows!) covering `IQ2_XXS`/`IQ2_XS`/`Q2_K`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q4_K` (fused gate+up+SwiGLU + down), plus `HMMA.884` prefill (`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q4_K`).
  - `LLAMA_SM70_FAST_TOPK_384=1`: 1-warp & single-kernel fused `[K, 384]` router GEMV + `sqrt_softplus`/`sigmoid` + bias + `norm_bias` top-6 for `nt = 1..6` (covers full DSpark verify batches with zero extra warps).
  - `LLAMA_SM70_INDEXER_MULTIHEAD_HMMA=1`: Volta `HMMA.884` multi-head (`n_head = 16/32/64`) Lightning Indexer — 1-token decode + 4-token `BQ=4` prefill (4× less K bandwidth at 256K–1M; replaces the scalar FP32 fallback on `sm_70`).
  - `LLAMA_SM70_DSV41_FAST_CAND_MASK=1`: pads level-2 indexer scores by `<= 63` `-inf` columns instead of allocating full `[bs*n_blk, nt]` `repeat+cont` masks on 63/64 steps (saves 1–2 GiB VRAM & 2 full HBM passes at 256K–1M).
  - `LLAMA_SM70_HC_VEC4=1` (default on): `float4` coalesced non-gated `DSV4_HC_PRE` (with `f16_act_buf` fusion) and 4×4 Sinkhorn `comb` `DSV4_HC_POST` (4× fewer residual HBM reads across all 160 HC ops/step).
  - `LLAMA_SM70_ENGRAM_HOST=1`: zero-split host Engram gather (`n_tokens <= 16`) when `per_layer_token_embd` is CPU-resident.

Remaining gap vs Strata for the 1.75/2.00 bpw packs: `IQ1_M` expert GEMV kernels and per-expert hotness placement (vs llama.cpp's static layer-prefix `--n-cpu-moe`).
