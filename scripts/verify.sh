#!/usr/bin/env bash
# Run full Volta (sm_70) CUDA kernel verification suite (test-backend-ops).
# Usage:
#   scripts/verify.sh                         # qwen38 (14 gates)
#   scripts/verify.sh --profile qwen4         # qwen4  (19 gates incl. sparse QSA, GDN H=32, HC vec4, MoE HMMA, IM2COL)
#   scripts/verify.sh --profile nemochonk     # nemochonk (18 gates for Nano-95B & Flash-422B: MXFP4/Unsloth/AtomicChat MoE, clamped ReLU^2, dual wide-res, Mamba2 gnorm, GDP gate clamp, 512E router, 4H/8H FP8 indexer, GQA=16/32 FA, 2x half-V GDP decode+HMMA+spec, wide ssm_conv_state, BF16 vec8 GEMV, skinny Q4K/Q8, float4 ARGMAX)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PROFILE="${V100FAST_PROFILE:-qwen38}"
BIN_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--profile qwen38|qwen4|nemochonk] [BIN_DIR]"
      exit 0 ;;
    *)
      if [ -z "$BIN_DIR" ]; then
        BIN_DIR="$1"; shift
      else
        echo "Unknown argument: $1" >&2; exit 1
      fi ;;
  esac
done

if [ -z "$BIN_DIR" ]; then
  case "$PROFILE" in
    qwen4) BIN_DIR="$REPO_DIR/engine-qwen4/build/bin" ;;
    nemochonk|nemochonk-nano|nemochonk-flash) BIN_DIR="$REPO_DIR/engine-nemochonk/build/bin" ;;
    *) BIN_DIR="$REPO_DIR/engine/build/bin" ;;
  esac
fi

TBO="$BIN_DIR/test-backend-ops"
[ -x "$TBO" ] || { echo "Missing $TBO — run scripts/build.sh --profile $PROFILE first." >&2; exit 1; }

if [ "$PROFILE" = "nemochonk" ] || [ "$PROFILE" = "nemochonk-nano" ] || [ "$PROFILE" = "nemochonk-flash" ]; then
  echo "=== 1/18 NEMOCHONK_RELU_SQR_CLAMP (5-op dense + 6-op MXFP4/Q4_K/Q3_K/IQ2_XXS/IQ2_S MoE HMMA LOWM + dedup) ==="
  LLAMA_SM70_RELU_SQR_CLAMP=1 LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_LOWM=1 LLAMA_SM70_MOE_HMMA_MXFP4=1 LLAMA_SM70_MOE_HMMA_EXT=1 \
    LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_EXT=1 LLAMA_SM70_PF_ACT_CACHE=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_RELU_SQR_CLAMP | tail -n 6

  echo "=== 2/18 NEMOCHONK_WIDE_RES & NEMOCHONK_DUAL_WIDE_RES (3-stream Read/DualRead/Write, D=3072 & D=5632) ==="
  LLAMA_SM70_WIDE_RES=1 LLAMA_SM70_PF_ACT_CACHE=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_WIDE_RES | tail -n 6
  LLAMA_SM70_WIDE_RES=1 LLAMA_SM70_PF_ACT_CACHE=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_DUAL_WIDE_RES | tail -n 6

  echo "=== 3/18 NEMOCHONK_MAMBA2_GNORM (Mamba2 gated D=64 RMSNorm, Nano H=24 & Flash H=40) ==="
  LLAMA_SM70_MAMBA2_GNORM=1 LLAMA_SM70_PF_ACT_CACHE=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_MAMBA2_GNORM | tail -n 6

  echo "=== 4/18 NEMOCHONK_GDP_GATE_CLAMP (4-op ADD -> SOFTPLUS -> MUL -> CLAMP, H=24 & H=40) ==="
  LLAMA_SM70_GDP_GATE_CLAMP=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_GDP_GATE_CLAMP | tail -n 6

  echo "=== 5/18 NEMOCHONK_ROUTER_TOPK (512E single-kernel GEMV+TopK, Nano score-bias & Flash logit-bias) ==="
  LLAMA_SM70_FUSED_ROUTER_TOPK_512=1 LLAMA_SM70_FAST_TOPK_512=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_ROUTER_TOPK | tail -n 6

  echo "=== 6/18 TOPK_MOE (512E 1-warp radix Top-K + full upstream suite) ==="
  LLAMA_SM70_FAST_TOPK_512=1 "$TBO" test -b CUDA0 -o TOPK_MOE | tail -n 6

  echo "=== 7/18 NEMOCHONK_DIRECT_TOPK_FA (direct cell-level TOP_K_MASK -> FA bypass, GQA=16/32, F16 & Q8_0 KV) ==="
  LLAMA_SM70_QSA_FA=1 LLAMA_SM70_QSA_FA_ANY_GQA=1 LLAMA_SM70_QSA_FA_1Q=1 LLAMA_SM70_FUSED_TOPK_SPARSE_FA=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_DIRECT_TOPK_FA | tail -n 6

  echo "=== 8/18 LIGHTNING_INDEXER (4H Nano + 8H Flash + 16/32/64H Volta HMMA, incl. FP8 F8_E4M3 / Q8_0 / F16) ==="
  LLAMA_SM70_INDEXER_HMMA=1 LLAMA_SM70_INDEXER_DECODE_HMMA=1 LLAMA_SM70_INDEXER_MULTIHEAD_HMMA=1 \
    "$TBO" test -b CUDA0 -o LIGHTNING_INDEXER | tail -n 6

  echo "=== 9/18 TOP_K & TOP_K_MASK (11-bit 1-CTA prefill + 13-bit decode radix Top-K) ==="
  LLAMA_SM70_FAST_TOPK_1CTA=1 LLAMA_SM70_FAST_TOPK_DECODE=1 "$TBO" test -b CUDA0 -o TOP_K | tail -n 5
  "$TBO" test -b CUDA0 -o TOP_K_MASK | tail -n 5

  echo "=== 10/18 FLASH_ATTN_EXT hsk=256 (Volta QSA HMMA GQA=16 Nano & GQA=32 Flash + vec8/split-K compactor) ==="
  LLAMA_SM70_QSA_FA=1 LLAMA_SM70_QSA_FA_ANY_GQA=1 LLAMA_SM70_FAST_SPARSE_COMPACT=1 \
    "$TBO" test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256" | tail -n 6

  echo "=== 11/18 GATED_DELTA_NET (Volta HMMA.884 chunked prefill + GDN_CHUNK_SPEC rs_replay keep=true: H=24 & H=40) ==="
  LLAMA_SM70_GDN_CHUNK=1 LLAMA_SM70_GDN_CHUNK_SPEC=1 LLAMA_SM70_GDN_H24=1 LLAMA_SM70_GDN_H40=1 LLAMA_SM70_GDN_ZERO_TAIL=1 \
    "$TBO" test -b CUDA0 -o GATED_DELTA_NET | tail -n 6

  echo "=== 12/18 NEMOCHONK_GDP_HALF_V (2x half-V decode q==0 skip + Half-V HMMA.884 chunked prefill/verify T=3..192) ==="
  LLAMA_SM70_GDN_HALF_V=1 LLAMA_SM70_GDN_CHUNK=1 LLAMA_SM70_GDN_H24=1 LLAMA_SM70_GDN_H40=1 \
    "$TBO" test -b CUDA0 -o NEMOCHONK_GDP_HALF_V | tail -n 6

  echo "=== 13/18 SSM_CONV_STATE (wide fused conv-state + conv1d + SiLU up to n_t=256 for c63/c127) ==="
  LLAMA_SM70_DIRECT_SSM_CONV_WIDE=1 "$TBO" test -b CUDA0 -o SSM_CONV_STATE | tail -n 6

  echo "=== 14/18 MUL_MAT_ID (Unsloth MXFP4/Q4_K + AtomicChat IQ1_S/IQ2_S/IQ2_XXS/Q3_K/Q4_K/Q6_K/Q8_0 MoE HMMA LOWM + dedup) ==="
  LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_LOWM=1 LLAMA_SM70_MOE_HMMA_MXFP4=1 LLAMA_SM70_MOE_HMMA_EXT=1 \
    LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_EXT=1 LLAMA_SM70_MOE_REDUCE_ANYK=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT_ID -p "type_a=(mxfp4|iq4_xs|q4_K|q3_K|q5_K|q6_K|iq3_s|iq2_xs|iq2_xxs|iq2_s|iq1_s|q8_0)" | tail -n 6

  echo "=== 15/18 MUL_MAT (q8_0 skinny+262K LM head + bf16/f16 vec8 GEMV + Volta FP16 TC prefill) ==="
  LLAMA_SM70_MMVF_VEC4=1 LLAMA_SM70_MMVF_VEC4_F16=1 LLAMA_SM70_Q8_LM_HEAD=1 \
    LLAMA_SM70_FAST_Q8_LMHEAD=1 LLAMA_SM70_FAST_Q8_LMHEAD_EXT=1 LLAMA_SM70_BF16_AS_F16=1 LLAMA_SM70_ASYNC_SET=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=(q8_0|bf16|f16)," | tail -n 6

  echo "=== 16/18 MUL_MAT (q4_K|q5_K|q6_K|q3_K|iq4_xs|iq4_nl|f32 Volta QPN8 skinny GEMM + multi-weight + vec4 GEMV) ==="
  LLAMA_SM70_SKINNY_3CTA=1 LLAMA_SM70_SKINNY_GNT_3CTA=1 LLAMA_SM70_SKINNY_WAVEFIX=1 LLAMA_SM70_SKINNY_80SM=1 LLAMA_SM70_MMVF_VEC4=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K|q3_K|iq4_xs|iq4_nl|f32)," | tail -n 6

  echo "=== 17/18 ARGMAX (80-CTA 2-stage float4 + multi-row float4 argmax for 262K vocab c63/c127 & -np 128..256) ==="
  "$TBO" test -b CUDA0 -o ARGMAX | tail -n 5

  echo "=== 18/18 GATED_DELTA_NET_PROLOGUE & GATED_DELTA_NET_CACHE_FUSION ==="
  LLAMA_SM70_GDN_CHUNK=1 LLAMA_SM70_GDN_CHUNK_SPEC=1 "$TBO" test -b CUDA0 -o GATED_DELTA_NET_CACHE_FUSION | tail -n 6

  echo ""
  echo "ALL NEMOCHONK (NANO-95B & FLASH-422B) VOLTA (sm_70) KERNEL VERIFICATION GATES PASSED!"
  exit 0
fi

if [ "$PROFILE" = "qwen4" ]; then
  echo "=== 1/19 MUL_MAT (q4_K|q5_K|q6_K|iq4_xs|iq4_nl|f32, Volta skinny + N12288 + dequant-sm70 + mmvf-vec4) ==="
  LLAMA_SM70_SKINNY_3CTA=1 LLAMA_SM70_SKINNY_GNT_3CTA=1 LLAMA_SM70_SKINNY_WAVEFIX=1 LLAMA_SM70_SKINNY_N12288=1 LLAMA_SM70_DEQUANT_FAST=1 LLAMA_SM70_MMVF_VEC4=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K|iq4_xs|iq4_nl|f32)" | tail -n 6

  echo "=== 2/19 MUL_MAT (q8_0, q8-small + q8-skinny + LM_HEAD + SMALL_N64 + SPLITK_CTA) ==="
  LLAMA_SM70_Q8_LM_HEAD=1 LLAMA_SM70_Q8_SMALL_N64=1 LLAMA_SM70_Q8_SPLITK_CTA=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=q8_0," | tail -n 6

  echo "=== 3/19 MUL_MAT (bf16 -> Volta FP16 TC + BF16_CACHE + ASYNC_SET) ==="
  LLAMA_SM70_BF16_CACHE=1 LLAMA_SM70_ASYNC_SET=1 "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=bf16," | tail -n 6

  echo "=== 4/19 MUL_MAT_ID (MoE routed experts + Volta MOE_DEDUP + MOE_HMMA + LOWM + NVFP4) ==="
  LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_NVFP4=1 LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_LOWM=1 LLAMA_SM70_MOE_HMMA_NVFP4=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT_ID -p "type_a=(nvfp4|iq4_xs|q4_K|q8_0)" | tail -n 6
  LLAMA_SM70_NVFP4_TC=1 "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=nvfp4," | tail -n 5
  LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_NVFP4=1 LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_LOWM=1 LLAMA_SM70_MOE_HMMA_NVFP4=1 \
    "$TBO" test -b CUDA0 -o MUL_MAT_FUSION -p "type=nvfp4,.*use_id=1" | tail -n 5

  echo "=== 5/19 DSV4_HC_PRE (Qwen4 HC vec4 + HC_UP_HMMA + SKINNY_80SM + f16_act_buf) ==="
  LLAMA_SM70_HC_VEC4=1 LLAMA_SM70_HC_UP_HMMA=1 LLAMA_SM70_SKINNY_80SM=1 LLAMA_SM70_PF_ACT_CACHE=1 "$TBO" test -b CUDA0 -o DSV4_HC_PRE | tail -n 6

  echo "=== 6/19 DSV4_HC_POST (Qwen4 HC vec4) ==="
  LLAMA_SM70_HC_VEC4=1 "$TBO" test -b CUDA0 -o DSV4_HC_POST | tail -n 6

  echo "=== 7/19 LIGHTNING_INDEXER, TOP_K & TOP_K_MASK (Qwen4 QSA indexer + Volta HMMA + 11/13-bit radix/mask) ==="
  LLAMA_SM70_INDEXER_HMMA=1 LLAMA_SM70_INDEXER_DECODE_HMMA=1 "$TBO" test -b CUDA0 -o LIGHTNING_INDEXER | tail -n 5
  LLAMA_SM70_FAST_TOPK_1CTA=1 LLAMA_SM70_FAST_TOPK_DECODE=1 "$TBO" test -b CUDA0 -o TOP_K | tail -n 5
  "$TBO" test -b CUDA0 -o TOP_K_MASK | tail -n 5

  echo "=== 8/19 FLASH_ATTN_EXT hsk=256 (Volta Sparse QSA HMMA F16+Q8_0 LDG.E.128 + fast compact) ==="
  LLAMA_SM70_QSA_FA=1 LLAMA_SM70_SPARSE_FA=1 LLAMA_SM70_SPARSE_FA_MIN_KV=4096 LLAMA_SM70_SPARSE_FA_NCOLS1=4 LLAMA_SM70_FA_Q8_NATIVE=1 LLAMA_SM70_FAST_SPARSE_COMPACT=1 LLAMA_SM70_D256=0 \
    "$TBO" test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256" | tail -n 6

  echo "=== 9/19 FLASH_ATTN_EXT hsk=256 (dense causal FA96=1 + CAUSAL=1) ==="
  LLAMA_SM70_SPARSE_FA=1 LLAMA_SM70_FA96=1 LLAMA_SM70_FA96_LDG=1 TEST_FA_CAUSAL=1 \
    "$TBO" test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256" | tail -n 6

  echo "=== 10/19 GATED_DELTA_NET (Volta chunked H=32, Hk=16 + ZERO_TAIL + CHUNK_SPEC rs_replay) ==="
  LLAMA_SM70_GDN_CHUNK=1 LLAMA_SM70_GDN_H32=1 LLAMA_SM70_GDN_ZERO_TAIL=1 LLAMA_SM70_GDN_CHUNK_SPEC=1 \
    "$TBO" test -b CUDA0 -o GATED_DELTA_NET -p "v_repeat=2" | tail -n 6

  echo "=== 11/19 GATED_DELTA_NET (float4 recurrent + replay, CHUNK=0) ==="
  LLAMA_SM70_GDN_CHUNK=0 "$TBO" test -b CUDA0 -o GATED_DELTA_NET | tail -n 6

  echo "=== 12/19 RMS_NORM (fused ADD+RMS_NORM+MUL) ==="
  LLAMA_SM70_FUSED_ADD_RMS=1 "$TBO" test -b CUDA0 -o RMS_NORM | tail -n 6

  echo "=== 13/19 ADD ==="
  "$TBO" test -b CUDA0 -o ADD | tail -n 5

  echo "=== 14/19 GET_ROWS ==="
  "$TBO" test -b CUDA0 -o GET_ROWS | tail -n 5

  echo "=== 15/19 ARGMAX ==="
  "$TBO" test -b CUDA0 -o ARGMAX | tail -n 5

  echo "=== 16/19 SET_ROWS & CONCAT ==="
  "$TBO" test -b CUDA0 -o SET_ROWS | tail -n 5
  "$TBO" test -b CUDA0 -o CONCAT | tail -n 5

  echo "=== 17/19 SWIGLU (SWIGLU_VEC4 + PF_ACT_CACHE) ==="
  LLAMA_SM70_SWIGLU_VEC4=1 LLAMA_SM70_PF_ACT_CACHE=1 "$TBO" test -b CUDA0 -o SWIGLU | tail -n 5

  echo "=== 18/19 SSM_CONV (DIRECT_SSM_CONV + DIRECT_SSM_PREFILL) ==="
  LLAMA_SM70_DIRECT_SSM_CONV=1 LLAMA_SM70_DIRECT_SSM_PREFILL=1 "$TBO" test -b CUDA0 -o SSM_CONV | tail -n 5

  echo "=== 19/19 IM2COL (Volta coalesced 1D/small-ch fast path) ==="
  LLAMA_SM70_FAST_IM2COL=1 "$TBO" test -b CUDA0 -o IM2COL | tail -n 5

  echo ""
  echo "ALL QWEN4 VOLTA (sm_70) KERNEL VERIFICATION GATES PASSED!"

  # Opt-in kernels for Flash-Next & DeepSeek-V4.1 shapes (multi-GPU branch). Not part of the 19 verified
  # Qwen4 gates; pass --opt-all to serve.sh only after these gates pass on your V100s.
  if [ "${VERIFY_FLASHNEXT:-1}" != "0" ]; then
    echo ""
    echo "=== extra 1/7: TOPK_MOE incl. 512E/top-10 & 384E/top-6 (FAST_TOPK_512 + FAST_TOPK_384) ==="
    LLAMA_SM70_FAST_TOPK=1 LLAMA_SM70_FAST_TOPK_512=1 LLAMA_SM70_FAST_TOPK_384=1 \
      "$TBO" test -b CUDA0 -o TOPK_MOE | tail -n 5
    echo "=== extra 2/7: ROUTER_TOPK fused GEMV+top-k 256/512/384 (FUSED_ROUTER_TOPK_512 + FAST_TOPK_384) ==="
    LLAMA_SM70_FUSED_ROUTER_TOPK=1 LLAMA_SM70_FUSED_ROUTER_TOPK_512=1 LLAMA_SM70_FAST_TOPK_384=1 \
      "$TBO" test -b CUDA0 -o ROUTER_TOPK | tail -n 5
    echo "=== extra 3/7: QSA sparse attention, fused, gqa 8/12/16 (QSA_FA_ANY_GQA) ==="
    LLAMA_SM70_QSA_FA=1 LLAMA_SM70_QSA_FA_1Q=1 LLAMA_SM70_FUSED_TOPK_SPARSE_FA=1 LLAMA_SM70_QSA_FA_ANY_GQA=1 \
      "$TBO" test -b CUDA0 -o QSA_SPARSE_FA | tail -n 5
    echo "=== extra 4/7: MUL_MAT_ID IQ3_S/IQ3_XXS/IQ2_XS/IQ2_XXS/Q2_K/IQ4_NL/Q4_0/Q5_0/IQ4_XS/Q4_K (MOE_DEDUP_EXT + MOE_HMMA_EXT + MOE_REDUCE_ANYK) ==="
    LLAMA_SM70_MOE_REDUCE_ANYK=1 LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_EXT=1 LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_EXT=1 \
      "$TBO" test -b CUDA0 -o MUL_MAT_ID -p "type_a=(iq3_s|iq3_xxs|iq2_xs|iq2_xxs|q2_K|iq4_nl|q4_0|q5_0|iq4_xs|q4_K|q8_0)" | tail -n 5
    echo "=== extra 5/7: MUL_MAT_FUSION MoE gated SwiGLU (MOE_DEDUP_EXT + MOE_HMMA_EXT) ==="
    LLAMA_SM70_MOE_DEDUP=1 LLAMA_SM70_MOE_DEDUP_EXT=1 LLAMA_SM70_MOE_HMMA=1 LLAMA_SM70_MOE_HMMA_EXT=1 \
      "$TBO" test -b CUDA0 -o MUL_MAT_FUSION -p "type=(iq3_s|iq3_xxs|iq2_xs|iq2_xxs|q2_K|iq4_xs|q4_K),.*use_id=1" | tail -n 5
    echo "=== extra 6/7: LIGHTNING_INDEXER multi-head 16/32/64 HMMA (INDEXER_MULTIHEAD_HMMA) ==="
    LLAMA_SM70_INDEXER_HMMA=1 LLAMA_SM70_INDEXER_DECODE_HMMA=1 LLAMA_SM70_INDEXER_MULTIHEAD_HMMA=1 \
      "$TBO" test -b CUDA0 -o LIGHTNING_INDEXER | tail -n 5
    echo "=== extra 7/7: MUL_MAT F16/BF16 (MMVF_VEC4_F16) + dual norm+scale (DUAL_NORM_SCALE) + GDN zero-tail (GDN_ZERO_TAIL) ==="
    LLAMA_SM70_MMVF_VEC4_F16=1 "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=(f16|bf16),type_b=f32" | tail -n 5
    LLAMA_SM70_DUAL_NORM_SCALE=1 "$TBO" test -b CUDA0 -o RMS_NORM | tail -n 5
    LLAMA_SM70_GDN_CHUNK=1 LLAMA_SM70_GDN_H48=1 LLAMA_SM70_GDN_ZERO_TAIL=1 "$TBO" test -b CUDA0 -o GATED_DELTA_NET | tail -n 5
  fi
  exit 0
fi

# Default: qwen38 Stage 9.1 verification suite
echo "=== 1/14 MUL_MAT (q4_K|q5_K|q6_K|iq4_xs|iq4_nl, Stage 9 3CTA+GNT_3CTA+WAVEFIX+N5120_2CTA) ==="
LLAMA_SM70_SKINNY_3CTA=1 LLAMA_SM70_SKINNY_GNT_3CTA=1 LLAMA_SM70_SKINNY_WAVEFIX=1 LLAMA_SM70_SKINNY_N5120_2CTA=1 \
  "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K|iq4_xs|iq4_nl)" | tail -n 6

echo "=== 2/14 MUL_MAT (q8_0, Stage 7E-v2/8E-2 q8-small) ==="
"$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=q8_0," | tail -n 6

echo "=== 3/14 MUL_MAT (bf16 -> Volta FP16 TC + Stage 9 BF16_CACHE + ASYNC_SET) ==="
LLAMA_SM70_BF16_CACHE=1 LLAMA_SM70_ASYNC_SET=1 "$TBO" test -b CUDA0 -o MUL_MAT -p "type_a=bf16," | tail -n 6

echo "=== 4/14 RMS_NORM (Stage 8D fused ADD+RMS_NORM+MUL) ==="
"$TBO" test -b CUDA0 -o RMS_NORM | tail -n 6

echo "=== 5/14 ADD (Stage 8D) ==="
"$TBO" test -b CUDA0 -o ADD | tail -n 6

echo "=== 6/14 GET_ROWS ==="
"$TBO" test -b CUDA0 -o GET_ROWS | tail -n 6

echo "=== 7/14 FLASH_ATTN_EXT hsk=256 (FA96=1 + FA96_LDG=1, CAUSAL=1) ==="
LLAMA_SM70_FA96=1 LLAMA_SM70_FA96_LDG=1 TEST_FA_CAUSAL=1 "$TBO" test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256" | tail -n 6

echo "=== 8/14 FLASH_ATTN_EXT hsk=256 (FA96=1 + FA96_LDG=1, CAUSAL=2) ==="
LLAMA_SM70_FA96=1 LLAMA_SM70_FA96_LDG=1 TEST_FA_CAUSAL=2 "$TBO" test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256" | tail -n 6

echo "=== 9/14 GATED_DELTA_NET (REPLAY=1, CHUNK=0) ==="
LLAMA_SM70_GDN_REPLAY=1 LLAMA_SM70_GDN_CHUNK=0 "$TBO" test -b CUDA0 -o GATED_DELTA_NET | tail -n 6

echo "=== 10/14 ARGMAX ==="
"$TBO" test -b CUDA0 -o ARGMAX | tail -n 5

echo "=== 11/14 SET_ROWS ==="
"$TBO" test -b CUDA0 -o SET_ROWS | tail -n 5

echo "=== 12/14 CONCAT ==="
"$TBO" test -b CUDA0 -o CONCAT | tail -n 5

echo "=== 13/14 GLU (Stage 9.1 SWIGLU_VEC4 + PF_ACT_CACHE) ==="
LLAMA_SM70_SWIGLU_VEC4=1 LLAMA_SM70_PF_ACT_CACHE=1 "$TBO" test -b CUDA0 -o GLU | tail -n 5

echo "=== 14/14 SSM_CONV (Stage 9.1 DIRECT_SSM_PREFILL) ==="
LLAMA_SM70_DIRECT_SSM_PREFILL=1 "$TBO" test -b CUDA0 -o SSM_CONV | tail -n 5

echo ""
echo "ALL STAGE 9.1 KERNEL VERIFICATION GATES PASSED!"
