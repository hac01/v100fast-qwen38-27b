# Several V100s: Qwen4-35B-A3B, Qwen3.8-Flash-Next and what comes next

Branch `multi-gpu-v100`. Target rig: one V100-32GB and three V100-16GB (a fourth 16 GB card planned: 96 GB total),
every card capped at **150 W**, on PCIe Gen3 **x16 and x8**, no NVLink. Nothing on this page was measured on that rig yet: the code was written and tested off the GPUs
(unit tests, a fake `nvidia-smi`, a fake llama-server). Numbers marked *planning* come from `scripts/gpu_plan.py`,
calibrated on the single-V100 Qwen4 measurements in the README. Check them with the bring-up list at the end.

## The short answer

| Model | Best layout on 32 + 3×16 GB | Why |
| --- | --- | --- |
| **Qwen4-35B-A3B**, up to 448K | **The 32 GB card alone** | It fits (448K q8_0 measured at 32,068 of 32,494 MiB). For lossless f16 KV: one card to 256K, then 2-4 cards up to 1M (next section). |
| Qwen4-35B-A3B at Q6/Q8 | Layer split, 32 GB card last | Q8_0 is ~40 GiB: room, not speed. |
| **Qwen3.8-Flash-Next IQ3_S / IQ3_XXS** | **Layer split over all four**, 32 GB card last | ~51 GiB of weights: every expert in VRAM, 72-85% fill per card at 128K-448K. |
| Flash-Next UD-IQ4_XS | Layer split + 2 layers' experts in RAM (128K) | ~67 GiB of weights; the 2 RAM layers cost ~5 ms/step on the CPU. IQ3_S is likely faster overall. |
| Flash-Next Q8_0 | Does not fit usefully | 25 layers' experts in RAM: decode becomes CPU-bound (~127 ms/step planning). |
| Qwen4-Flash-Next (not released) | Re-plan from its GGUF | The planner assumes the Flash-Next shape until then. |

**With a fifth card (32 + 4×16 = 96 GB):**

| Setup | Layout (planning) |
| --- | --- |
| Flash-Next **UD-IQ4_XS** at 256K | Layer split over all five, **every expert in VRAM**, 86-87% per card: no CPU experts any more |
| Flash-Next IQ3_S at 448K | Layer split over all five with lots of headroom; room for `--parallel 2` |
| **Two models at once** | Qwen4-35B-A3B on the 32 GB card (port 8080) **and** Flash-Next on the four 16 GB cards (port 8081): IQ3_S at 128K needs one layer's experts in RAM and runs at 94-98%; IQ2_XS fits comfortably. Host RAM for both ~53 GiB |

```sh
python3 scripts/gpu_plan.py --model qwen4-35b-a3b --second qwen38-flash-next:IQ3_S --gpus auto
```

On four cards the same pairing works with Flash-Next IQ2_XS on the three 16 GB cards at 64K.

**Host RAM: 64 GB DDR4 ECC.** What uses it (planning, `--ram-gib 64`):

| Setup | Host RAM | Notes |
| --- | ---: | --- |
| Qwen4-35B-A3B alone, up to 448K | ~22 GiB | 11.5 GiB PLE table preloaded + prompt cache + OS |
| Flash-Next alone, any quant that fits the cards | ~37-41 GiB | the ~27 GiB n-gram table preloaded, plus any experts kept in RAM |
| Qwen4 + Flash-Next IQ3_S, five cards | ~53 GiB | both tables in RAM, one Flash-Next layer's experts in RAM |
| Qwen4 + Flash-Next IQ2_XS, four cards | ~52 GiB | |
| Qwen4 + Flash-Next IQ3_S, four cards | ~39 GiB | only with the n-gram table on NVMe and 14 layers' experts on the CPU: too slow, use IQ2_XS |

When two models share the box, the planner gives the second only the RAM the first leaves. If that is short, it moves
Flash-Next's n-gram table to NVMe (`--table-on nvme`, ~1 ms a step) rather than drop below the cards' needs. Neon's
preload checks `MemAvailable` itself and skips the preload (falling back to on-demand reads) when it would not fit with
2 GiB to spare, so starting both models in the wrong order costs speed, not a crash: start Qwen4 first.

```sh
python3 scripts/gpu_plan.py --model qwen38-flash-next --quant IQ3_S --gpus auto --ctx 262144
scripts/serve.sh --profile flashnext --model-path models/<Flash-Next>-00001-of-0000N.gguf --plan
```

`--plan` asks the planner about the cards in this box and passes its flags first; any flag you give yourself wins.
To start the second model of a pair, run its `serve.sh` line from the planner (it carries `--port 8081`) with `--background`.
The control panel has the same thing as **Plan for this box** in the config editor.

## Lossless speed at 256K and beyond

"Lossless" here means the same output as the model at its quant on one card: exact kernels, **f16 KV** (q8_0 KV
rounds the cache a little), and speculative drafting only where the target model checks every token. The planner
finds the longest context that fits that way: `gpu_plan.py --kv-type f16 --ctx max`.

**Qwen4-35B-A3B (native 1M context), f16 KV:**

| Context | Cards (fewest that fit, 32 GB card last) | Added decode cost per step (planning) |
| --- | --- | --- |
| 256K | 32 GB card alone (94%) | none |
| 384K-512K | 32 GB + one 16 GB | one hand-off (~0.03 ms) + indexer/top-k growth 0.4-0.9 ms |
| 768K | 3 cards | ~1.7 ms |
| **1M** | 4 cards (~72% each) | ~2.6 ms, i.e. roughly 140 tok/s instead of ~155 |

The growth figure scales Neon's measurement (250K → 400K added under 0.5 ms a step): only the indexer and top-k see
the context; the GDN layers and the 2,048-token sparse attention do not. With five cards the fifth stays free.

**Qwen3.8-Flash-Next, f16 KV, every expert in VRAM:**

| Quant | 4 cards (32 + 3×16) | 5 cards (32 + 4×16) |
| --- | --- | --- |
| IQ3_S | up to ~384K | up to ~832K |
| UD-IQ4_XS | needs CPU experts (slow): use q8_0 KV or IQ3_S | up to ~384K |

Beyond 256K, Flash-Next runs on its extended-context setting (its card lists 262K native, 1M extended); that is the
model's own quality trade-off, not this engine's.

**What makes it faster without changing the output, in order of expected gain:**

1. **Every expert on the GPUs.** Experts kept in RAM run at host memory speed (~2.7 ms per Flash-Next IQ4 layer per
   step). The planner never counts a CPU-expert layout as "fits" for `--ctx max`; the fifth card is what makes
   Flash-Next UD-IQ4_XS fully resident.
2. **Fewest cards.** The planner now uses only as many cards as the model needs with headroom (`--all-cards` to override):
   fewer hand-offs and fewer k-pool copies per step.
3. **Per-card k-pool copies** (done, on by default): no per-step cross-card copy of the pool, which grows with context.
4. **Prompt lookup before MTP** (`serve.sh --lookup`): when the answer repeats 24+ tokens of the context (code edits,
   refactors, quoting a long file), it drafts up to 64 tokens from the prompt, otherwise MTP drafts 2. The target
   checks every drafted token. Measure on your own work: `bench.py` now has a `code_edit` workload; compare `tg` and
   `acc` with and without `--lookup`, and run `parity.py compare` on the same setup. Verifying 64 tokens at once uses the
   prefill kernels instead of the 1-query decode kernel, so a near-tie can resolve differently in floating point, the
   same as any batch-size change in llama.cpp; parity.py's thresholds tell that apart from a real fault.
5. **The opt-in Flash-Next / DeepSeek-V4.1 kernels** once `verify.sh --profile qwen4` passes (`serve.sh --opt-all` turns them all on together):
   - `LLAMA_SM70_QSA_FA_ANY_GQA`: Neon's sparse QSA FlashAttention for any GQA ratio (Flash-Next `gqa=12`, with `split_k` raised to `64` for full 240-CTA single-query wave fill on 80 SMs).
   - `LLAMA_SM70_MOE_DEDUP_EXT`: 64-slot warp-ballot MoE decode deduplication (`10 × 4 = 40` slots), fused gate+up+SwiGLU at `m=1..4`, and `rpb=4` `ffn_down_exps` for `IQ3_S`, `IQ3_XXS`, `IQ2_XS`, `IQ4_XS`, and `Q4_K`.
   - `LLAMA_SM70_MOE_HMMA_EXT`: Volta `HMMA.884` grouped MoE prefill (standalone + fused gate+up+SwiGLU) for `IQ3_S`, `IQ3_XXS`, and gated `Q4_K` in `< 48 KB` SMEM (2 CTAs/SM).
   - `LLAMA_SM70_FUSED_ROUTER_TOPK_512` & `LLAMA_SM70_FAST_TOPK_512`: single-kernel fused `[K, 512]` router GEMV + 1-warp softmax top-10 (eliminates a kernel launch + global logits round-trip per layer).
   - `LLAMA_SM70_FAST_TOPK_384`: 1-warp and single-kernel fused `[K, 384]` router GEMV + `sqrt_softplus`/`sigmoid` + bias + `norm_bias` top-6 for DeepSeek-V4.1.
   - `LLAMA_SM70_MOE_REDUCE_ANYK`: float4 MoE weighted reduction for 4/6/10/12/16 experts.
   - `LLAMA_SM70_INDEXER_MULTIHEAD_HMMA` & `LLAMA_SM70_ENGRAM_HOST`: Volta `HMMA.884` multi-head (`16/32/64`) Lightning Indexer (1-token decode + 4-token `BQ=4` prefill for 4× less K bandwidth at 256K–1M) and zero-split host Engram gather for DeepSeek-V4.1.
   - `LLAMA_SM70_QSA_CHUNK_PREFILL` & `LLAMA_SM70_DSV41_FAST_CAND_MASK`: caps QSA prefill scratch (`score` + `sel`) at `<= 256 MiB` per card at 256K–1M context while keeping all GDN & MoE layers at full `-ub 2048` speed (bit-exact), and eliminates 1–2 GiB of candidate-block mask `repeat+cont` waste on 63/64 steps in DeepSeek-V4.1.
   - Automatic (existing flags): `q4k-skinny` wavefix extended to `n <= 2560` (fixes Flash-Next `n=2560` from 40 CTAs = 50% idle SMs to 80 CTAs = 100% SM saturation) and `N12288` to `10240..16384`; `hc_up_pre` generalized to `Q6_K/Q5_K/Q4_K/IQ4_XS` and `hc_low_rank` = 256/512; `dsv4-hc` `float4` coalesced non-gated `DSV4_HC_PRE` (+ `f16_act_buf`) and 4×4 `comb` `DSV4_HC_POST`; `q8-small` widened to `n <= 128` (covers 48-head GDN `n=96`); `LLAMA_SM70_GDN_H48=1` & `GDN_REPLAY=1` enabled for `flashnext`; 256K–1M decode `top_k` exact 80-SM wave sizing (`160/80/53/40` blocks); `s9_async` pinned staging made multi-GPU safe (`ggml_cuda_set_device` + `cudaHostAllocPortable`).
6. **Power where the work is.** Up to 256K, Qwen4 runs on the 32 GB card alone; if your PSU and cooling allow, a higher
   cap on that one card (`sudo nvidia-smi -i 0 -pl 200`) helps prefill most, at no quality cost. Decode is
   memory-bound and barely moves.

What does **not** qualify: q8_0/q4_0 KV (small rounding), a smaller weight quant, or MTP `n_max >= 3` (Neon measured
acceptance falling from 0.67 to 0.44 with Qwen4's single MTP head: slower, though still lossless).

## How Neon keeps decode near 150 tok/s at 400K, and what must survive a split

Qwen4 (and Flash-Next) attend in only 10 of 40 (12 of 48) layers, and those read a fixed **2,048** chosen tokens. Only
three things grow with context: scoring every key (lightning indexer), picking the top 2,048 (top-k), and the k-pool
bookkeeping. Neon's Waves 6-7 made each of them cheap:

| Long-context cost | What Neon did | Effect (single V100) |
| --- | --- | --- |
| Lightning indexer, decode | Persistent 4-warp Volta `HMMA.884` kernel, `LDG.E.64` Q8_0 keys (`LLAMA_SM70_INDEXER_DECODE_HMMA`) | 81.5 → 27.8 µs per call; it was FP32 shuffle-bound, not memory-bound |
| Top-k over all keys | 13-bit (8192-bin) radix top-k for decode, 11-bit single-CTA for prefill | finalize 41.8 → 7.7 µs |
| Dense `[n_kv]` masks | Top-k indices go straight into a sparse QSA FlashAttention (`fattn-sm70-qsa.cu`), no `top_k_mask` / `compact_mask` | the O(n_kv) mask work is gone |
| Sparse attention itself | 1-query `8×32` decode kernel, 240-CTA exact-wave split-K | 54.5 → 35.5 µs |
| k-pool inputs | Persistent GPU mirror with delta uploads; incrementally kept pool arrays on the host (no per-step O(n_ctx) alloc/mmap churn) | 480 → 21 MB H2D per step; GPU busy 78.8 → 89.3% |
| Memory at 448K | Native Q8_0 KV in the sparse FA; MTP draft micro-batch 128 | ~3.4 GiB freed so 448K fits one card |
| Per-layer embedding table | Preloaded into RAM at start, GPU shards dropped from page cache | no SSD page faults during decode |

Result: going from 250K to 400K adds under ~0.5 ms to a ~14 ms step, which is dominated by streaming 3.74 GB of weights.

**What a multi-GPU setup has to keep:**

1. **Every card's KV stays on that card.** The planner charges each attention layer's KV to the card that runs it.
2. **The k-pool mirror reaches every card cheaply.** Neon's mirror lives on the card with the first attention layer.
   Under a layer split, the scheduler used to copy it to every other card with attention layers each step: ~3.2 MiB at
   448K, ≈ 1.1 ms per extra card through host RAM (planning), ~3.4-4.5 ms on 4-5 cards. **Done on this branch:**
   each such card now holds its own copy (`LLAMA_SM70_KPOOL_PEERS=1`, default). Every write into the mirror already
   went through one function, so the same host bytes are uploaded to each copy on that card's own stream, and each
   QSA layer reads its own card's copy. Neon's sync logic is untouched; the copies stay byte-identical.
3. **The host table stays in RAM** (Qwen4's PLE is read once per layer per token, ~48 rows a step).
4. **Uploads use the right card's stream.** Fixed on this branch: the k-pool uploads now find the backend that owns each
   tensor instead of assuming the first GPU (which forced synchronous copies on every other card).

## RAM and NVMe offload

Everything below exists in the pinned engine; `serve.sh` and the planner wire it up.

| What | How | Decode cost (planning) | Use it when |
| --- | --- | --- | --- |
| Experts of the first N layers in RAM | `--n-cpu-moe N` (`-ncmoe`), or `-ot 'blk\.(0\|1)\.ffn_.*_exps=CPU'` | touched expert bytes ÷ host memory speed, plus 2 hand-offs per layer: ~2.7 ms per Flash-Next IQ4 layer at 40 GB/s | a few layers short of fitting; prefill still streams them to the GPU (`--op-offload`, on by default) |
| n-gram / PLE table in RAM | default (`--table-on ram`): lazy mmap + preload (`LLAMA_SM70_PLE_PRELOAD=1`) | none | RAM allows (Qwen4 11.5 GiB, Flash-Next ~27 GiB) |
| n-gram / PLE table on NVMe | `--table-on nvme`: lazy mmap, no preload | one 4 KiB random read per row that misses the page cache: Flash-Next ~9 a step ≈ 0.9 ms; Qwen4 ~48 a step ≈ 4.8 ms | RAM is short. Good for Flash-Next (one lookup layer); a last resort for Qwen4 |
| Experts on NVMe | not supported for decode | each step touches ~29 experts × 48 layers: tens of ms from disk | never; use a smaller quant |
| KV cache in RAM | `-nkvo` | attention on the CPU or a copy per step | not on these cards |
| Prompt cache in RAM | `--cache-ram MB` (already on) | none during decode | always |

Fixed on this branch: the PLE preload used to drop **every** other model file from the page cache. With experts or
`token_embd` kept in RAM and mapped from those files, the first decode steps would read them back from disk. It now
keeps any file that still backs a host-resident tensor.

## Choosing a split on PCIe at 150 W

- **Layer split (`-sm layer`)** runs the cards one after another: it adds memory, not single-stream speed. Each step
  crosses each card boundary once with a few KB of hidden state (4 hyper-connection streams), so **x8 vs x16 hardly
  matters for decode**; a 2048-token prefill batch moves ~67-84 MB per boundary (~11-14 ms on x8, against ~600 ms of
  compute). Put the **32 GB card last**: it holds the output head and the MTP drafter (`--draft-device`), and the
  planner gives it the most layers.
- **Tensor split (`-sm tensor`)** runs every layer on every card and needs two all-reduces per layer (80 per Qwen4 step).
  On PCIe without peer access each is a host round trip (~40 µs planning): ~3.2 ms per step. It also splits evenly, so
  the 16 GB cards bound it, and Flash-Next does not fit that way. **Lesson from the single-card work:** a Qwen4 step is
  ~14 ms for 3.74 GB that HBM could stream in ~4.7 ms; most of the step is per-kernel latency, which tensor
  parallelism does not shrink (every card still launches every kernel). Expect a gain far below 4×, if any.
  `serve.sh` turns the v100fast graph fusions off in this mode until `scripts/parity.py` passes on the split.
- **Peer access**: `nvidia-smi topo -m`. `PIX`/`PXB` pairs (same PCIe switch) can copy card to card; `PHB`/`NODE`/`SYS` go
  through host RAM, which the planner assumes by default (`--link p2p` if all pairs are switch-local).
- **150 W cap**: V100 HBM2 clocks do not change with the power cap, so memory-bound decode loses little; the SM clock
  drops under heavy load, so prefill loses more. Measure both; 220 W was ~95% of peak on the single card.
- **Expert count matters for Neon's kernels.** The fused router + top-k, the fast MoE top-k and the 8-expert float4
  reduction check for Qwen4's shape (256 experts, top-8, hidden 2048) and fall back to stock kernels otherwise. Flash-Next
  (512 experts, top-10, hidden 2560) therefore runs those parts on stock llama.cpp kernels: correct, not yet tuned.
  This branch adds the reduction for other expert counts (opt-in `LLAMA_SM70_MOE_REDUCE_ANYK=1`).

## What changed on this branch

| Change | Where | Tested here |
| --- | --- | --- |
| Per-GPU shared-memory attribute flags in 5 FlashAttention launchers (each card after the first used to launch with the 48 KB default and fail) | `overlay/.../fattn-sm70-q8-96.cu`, `fattn-sm70-prefill-96.cu` | review only (needs nvcc) |
| k-pool uploads pick the GPU that owns the tensor | `patches/v100fast-qwen4.patch` (`llama-memory-hybrid-idx`, `llama-context`) | clang syntax check; patch applies to `7258196` |
| PLE preload keeps shards that back host-resident tensors | patch (`llama-model.cpp`) | clang syntax check |
| float4 MoE weighted reduction for 4/6/10/12/16 experts, opt-in | patch (`moe-weighted-reduction.cu`) | review only (needs nvcc) |
| Placement planner: GGUF header reader, layer split with even fill, tensor-split check, RAM/NVMe offload, per-step PCIe and long-context costs | `scripts/gpu_plan.py` | 12 unit tests + a real GGUF |
| `--gpus`, `--split-mode`, `--tensor-split`, `--draft-device`, `--n-cpu-moe`, `--table-on`, `--plan`, per-card power cap, `flashnext` profile, safe tensor-mode defaults | `scripts/serve.sh` | fake engine + fake `nvidia-smi` |
| Per-card k-pool copies; each QSA layer reads its own card's copy (`LLAMA_SM70_KPOOL_PEERS`, on) | patch (`llama-memory-hybrid-idx`, `models/qwen4exp.cpp`) | clang syntax check |
| 1-warp fast MoE top-k for 512 experts / top-10, opt-in (`LLAMA_SM70_FAST_TOPK_512`); Neon's 256 kernel unchanged; Flash-Next cases added to `test-backend-ops` TOPK_MOE | patch (`topk-moe.cu`, `tests/test-backend-ops.cpp`) | review only (needs nvcc) |
| **Neon's sparse QSA FlashAttention for any GQA ratio**, opt-in (`LLAMA_SM70_QSA_FA_ANY_GQA`). It only took GQA 8; Flash-Next is 24 q / 2 kv = **12**, so its decode and prefill attention fell back to stock llama.cpp with dense masks, the very cost Neon removed for flat 400K decode. Each block now takes one KV head and a chunk of up to 8 query heads (the HMMA tile height); the last chunk pads with zero rows that are never stored. At GQA 8 every index is the original one | patch (`fattn-sm70-qsa.cu`) | review; the test graph runs on CPU |
| `QSA_SPARSE_FA` test: score → top-k → `TOP_K_MASK` → FlashAttention, which the CUDA backend fuses into the sm70 kernel; GQA 8/12/16, f16/q8_0, 1/3/8 queries, plus perf cases at 64K and 256K | patch (`tests/test-backend-ops.cpp`) | built and run on CPU (perf mode) |
| `verify.sh --profile qwen4` also gates all opt-in Flash-Next & DeepSeek-V4.1 kernels (TOPK_MOE 512/384, ROUTER_TOPK 256/512/384, QSA_SPARSE_FA, MUL_MAT_ID & MUL_MAT_FUSION on IQ3_S/IQ3_XXS/IQ2_XS/IQ4_XS/Q4_K, LIGHTNING_INDEXER multi-head) | `scripts/verify.sh` | `bash -n`; CPU `test-backend-ops` built & run |
| Multi-GPU `s9_async` device guards (`ggml_cuda_set_device` + `cudaHostAllocPortable`), `fattn-sm70-qsa` 1q `split_k` cap 40→64, `q4k-skinny` wavefix `n<=2560` + generalized `hc_up_pre` (`Q6_K/Q5_K/Q4_K/IQ4_XS`, `k_lo=256/512`), `q8-small` `n<=128` | patch (`ggml-cuda.cu`, `fattn-sm70-qsa.cu`, `fusion.cu`) + `overlay/` (`q4k-skinny.cu`, `q8-small.cu`) | static review (needs nvcc) |
| 64-slot warp-ballot MoE dedup + `rpb=4` down + fused gate+up+SwiGLU for `IQ3_S`/`IQ3_XXS`/`IQ2_XS`/`IQ4_XS`/`Q4_K` (`LLAMA_SM70_MOE_DEDUP_EXT`), plus `HMMA.884` prefill for `IQ3_S`/`IQ3_XXS`/gated `Q4_K` (`LLAMA_SM70_MOE_HMMA_EXT`) | patch (`mmvq.cu`) + `overlay/moe-hmma-sm70.cu` | static review (needs nvcc) |
| Single-kernel fused `[K, 512]` & `[K, 384]` (`sqrt_softplus`/`sigmoid` + bias) router GEMV + top-k (`LLAMA_SM70_FUSED_ROUTER_TOPK_512`, `LLAMA_SM70_FAST_TOPK_384`), Volta `HMMA.884` multi-head (`16/32/64`) Lightning Indexer (`LLAMA_SM70_INDEXER_MULTIHEAD_HMMA`), and host Engram gather (`LLAMA_SM70_ENGRAM_HOST`) | patch (`topk-moe.{cu,cuh}`, `fusion.cu`, `lightning-indexer.cu`, `models/deepseek41.cpp`, `tests/test-backend-ops.cpp`) | host C++ built & `ROUTER_TOPK` run on CPU; CUDA needs nvcc |
| `deepseek-v4.1-flash` preset & `--profile deepseek41` / `--opt-all` convenience toggle | `scripts/gpu_plan.py`, `scripts/serve.sh` | 24 unit tests + fake-server smoke tests |
| Two models at once (`--second`), five cards | `scripts/gpu_plan.py` | 2 more unit tests |
| Greedy parity between two setups | `scripts/parity.py` | 4 tests against a fake server |
| Control panel: every card in the readouts and charts, per-card table, multi-GPU config fields, **Plan for this box** | `panel/` | fake 4-card rig in a browser |

## Bring-up when the cards are back

1. `scripts/build.sh --profile qwen4` (the patch now carries the multi-GPU fixes).
2. Per card: `CUDA_VISIBLE_DEVICES=N scripts/verify.sh --profile qwen4` on **each** GPU (16 GB cards included).
3. Single-card baseline on the 32 GB card at 150 W: `python3 scripts/bench.py --long-ctx 12000 100000`, and record parity:
   `python3 scripts/parity.py record --out base.json --long 8000`.
4. Layer split of Qwen4 over all four (to test the split, not because it is faster):
   `scripts/serve.sh --profile qwen4 --gpus 3,2,1,0 --split-mode layer --tensor-split 8,8,8,17 --draft-device CUDA3`,
   then `parity.py compare --base base.json` (expect identical or late divergence) and `bench.py`.
5. Flash-Next IQ3_S with `--plan`; `nsys` one decode window and look for the k-pool copies and any synchronous H2D.
6. Optional: tensor split with fusions off, then `LLAMA_SM70_TP_SAFE=0` with `parity.py` to see which fusions hold.

## Roadmap, in order

1. **Verify what is written**: `verify.sh --profile qwen4` (the extra gates turn on `LLAMA_SM70_FAST_TOPK_512` and
   `LLAMA_SM70_MOE_REDUCE_ANYK`), then `nsys` one Flash-Next decode window on the split: there should be no
   per-step k-pool copies between cards, only small deltas per card.
2. **Rest of the Flash-Next kernel shapes**: the single-kernel fused router GEMV + top-k (2560 × 512 instead of
   2048 × 256), the IQ4_XS MoE dedup GEMV at 512 experts, and the HC up/down kernels at hidden 2560, with the same
   lossless test gates. Done: the fast top-k, the any-K reduction, and the any-GQA sparse attention (the one that
   decides whether Flash-Next keeps Neon's flat long-context decode). Flash-Next's indexer (4 query heads × 128,
   one shared key head) already matches Neon's tensor-core indexer.
   Benchmark the attention with `test-backend-ops perf -o QSA_SPARSE_FA -b CUDA0`, with and without
   `LLAMA_SM70_QSA_FA_ANY_GQA=1`.
3. **Overlap across cards**: start card k+1's graph before card k finishes its last kernel (Strata's
   `STRATA_SPLIT_OVERLAP`), and try two verify windows in flight (`--pipeline-windows 2`, +36% decode on 2× MI50 in
   Strata, never measured on V100).
4. **Expert-parallel MoE**: route each card's experts locally and add the 2560-wide partial sums (one small reduce per
   layer instead of tensor split's two big ones); the case where all four cards work on one token.
5. **More slots instead of more speed**: with 80 GB, `--parallel 2-4` on Flash-Next or Qwen4 serves several agents at
   nearly the single-stream rate each, since decode is latency-bound.

## Reference points (Strata's own engine, not this one)

From Strata's community results: Flash-Next Q2_0 decodes at 76.4 tok/s on one V100-SXM2-32GB (UD-IQ4_XS: 26.3, experts
streamed from RAM); IQ3_XXS on a V100-32GB with a P100-16GB expert helper over PCIe x8: ~73 tok/s, ~1,440 tok/s prompt.
They show how much depends on keeping every expert in VRAM, which the 80 GB here allows.
