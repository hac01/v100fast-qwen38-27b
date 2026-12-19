#!/usr/bin/env bash
# Launch Qwen3.8-27B (+ DSpine), Qwen4-35B-A3B (+ MTP) or Qwen3.8/Qwen4-Flash-Next on one or more
# Tesla V100s with all verified Volta sm_70 optimizations.
#
# Several cards:  --gpus 3,2,1,0 --split-mode layer --tensor-split 8,8,8,17   (biggest card last)
#                 --plan            fill those in from scripts/gpu_plan.py for the cards in this box
set -euo pipefail
ORIG_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$REPO_DIR/.v100fast.env" ]; then
  # shellcheck disable=SC1091
  source "$REPO_DIR/.v100fast.env"
fi

PROFILE="${PROFILE:-qwen38}"
STOCK=0
BIN_OVERRIDE=""
KV_TYPE="${KV_TYPE:-}"
MODEL_FILE="${MODEL_FILE:-}"
DRAFT_FILE="${DRAFT_FILE:-}"
CTX="${CTX:-}"
BATCH="${BATCH:-}"
UB="${UB:-2048}"
DRAFT_UB="${DRAFT_UB:-}"
BALANCE="${BALANCE:-}"
CRAM="${CRAM:-}"
CKPT="${CKPT:-8}"
NP="${NP:-1}"
NP_SET=0
HIGH_CONCURRENCY=0
NMAX="${NMAX:-}"
NMAX_SET=0
NGRAM_MAX="${NGRAM_MAX:-}"
NGRAM_MATCH="${NGRAM_MATCH:-}"
SPEC_TYPE_ARG="${SPEC_TYPE_ARG:-}"
MTP_MODE="${MTP_MODE:-auto}"
PL="${PL:-220}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
ALIAS="${ALIAS:-}"
API_KEY_FILE="${API_KEY_FILE:-}"
BACKGROUND=0
GPUS="${GPUS:-}"
SPLIT_MODE="${SPLIT_MODE:-}"
TENSOR_SPLIT="${TENSOR_SPLIT:-}"
DRAFT_DEVICE="${DRAFT_DEVICE:-}"
N_CPU_MOE="${N_CPU_MOE:-}"
TABLE_ON="${TABLE_ON:-}"
LOOKUP="${LOOKUP:-0}"
OPT_ALL="${V100FAST_OPT_ALL:-0}"
PLAN=0
LOG_FILE="${LOG_FILE:-$REPO_DIR/v100fast-server.log}"

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)       PROFILE="$2"; shift 2 ;;
    --stock)         STOCK=1; shift ;;
    --bin)           BIN_OVERRIDE="$2"; shift 2 ;;
    --kv-type)       KV_TYPE="$2"; shift 2 ;;
    --background|-d) BACKGROUND=1; shift ;;
    --model-path)    MODEL_FILE="$2"; shift 2 ;;
    --draft-path|--mtp-model) DRAFT_FILE="$2"; shift 2 ;;
    --ctx)           CTX="$2"; shift 2 ;;
    --batch|-b)      BATCH="$2"; shift 2 ;;
    --ub)            UB="$2"; shift 2 ;;
    --draft-ub)      DRAFT_UB="$2"; shift 2 ;;
    --balance)       BALANCE="$2"; shift 2 ;;
    --n-max)         NMAX="$2"; NMAX_SET=1; shift 2 ;;
    --spec-type)     SPEC_TYPE_ARG="$2"; shift 2 ;;
    --cache-ram)     CRAM="$2"; shift 2 ;;
    --ctx-checkpoints) CKPT="$2"; shift 2 ;;
    --np)            NP="$2"; NP_SET=1; shift 2 ;;
    --high-concurrency) HIGH_CONCURRENCY=1; shift ;;
    --host)          HOST="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --alias)         ALIAS="$2"; shift 2 ;;
    --api-key-file)  API_KEY_FILE="$2"; shift 2 ;;
    --power-limit)   PL="$2"; shift 2 ;;
    --gpus)          GPUS="$2"; shift 2 ;;
    --split-mode)    SPLIT_MODE="$2"; shift 2 ;;
    --tensor-split)  TENSOR_SPLIT="$2"; shift 2 ;;
    --draft-device)  DRAFT_DEVICE="$2"; shift 2 ;;
    --plan)          PLAN=1; shift ;;
    --n-cpu-moe)     N_CPU_MOE="$2"; shift 2 ;;
    --table-on)      TABLE_ON="$2"; shift 2 ;;
    --lookup)        LOOKUP=1; shift ;;
    --lookup-wide)   LOOKUP=1; NGRAM_MAX="${NGRAM_MAX:-127}"; NGRAM_MATCH="${NGRAM_MATCH:-16}"; shift ;;
    --ngram-max)     NGRAM_MAX="$2"; shift 2 ;;
    --ngram-match)   NGRAM_MATCH="$2"; shift 2 ;;
    --mtp)           MTP_MODE="on"; shift ;;
    --no-mtp)        MTP_MODE="off"; shift ;;
    --opt-all)       OPT_ALL=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--profile qwen38|qwen4|flashnext|deepseek41|nemochonk|nemochonk-nano|nemochonk-flash] [--stock] [--opt-all] [--background] [--host 127.0.0.1] [--port 8080] [--ctx N] [--batch N] [--ub N] [--draft-ub N] [--np N] [--high-concurrency] [--kv-type f16|q8_0] [--model-path FILE] [--draft-path FILE|none] [--cache-ram MB] [--ctx-checkpoints N] [--power-limit W]"
      echo "       multi-GPU: [--gpus 3,2,1,0] [--split-mode layer|tensor] [--tensor-split 8,8,8,17] [--draft-device CUDA3] [--plan] [--balance vram|prefill]"
      echo "       offload:   [--n-cpu-moe N] (experts of the first N layers in RAM) [--table-on ram|nvme] (n-gram / PLE / Engram table)"
      echo "       drafting:  [--spec-type draft-mtp|draft-dflash2|draft-dflash|draft-dspark] [--mtp-model FILE] [--mtp|--no-mtp] [--lookup] [--lookup-wide] [--ngram-max 127] [--ngram-match 16]"
      echo "       kernels:   [--opt-all] enable all opt-in Flash-Next / DeepSeek-V4.1 Volta kernels (run scripts/verify.sh --profile qwen4 first)"
      exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [ "$PLAN" -eq 1 ]; then
  PLAN_ARGS=(--format flags --gpus auto --power-limit "${PL:-0}")
  [ -n "$CTX" ] && PLAN_ARGS+=(--ctx "$CTX")
  [ -n "$KV_TYPE" ] && PLAN_ARGS+=(--kv-type "$KV_TYPE")
  [ -n "$BALANCE" ] && PLAN_ARGS+=(--balance "$BALANCE")
  if [ -n "$MODEL_FILE" ]; then
    MP="$MODEL_FILE"; [ -f "$MP" ] || MP="$REPO_DIR/models/$MODEL_FILE"
    PLAN_ARGS+=(--gguf "$MP")
  else
    case "$PROFILE" in
      qwen4)           PLAN_ARGS+=(--model qwen4-35b-a3b) ;;
      qwen38)          PLAN_ARGS+=(--model qwen38-27b) ;;
      deepseek41)      PLAN_ARGS+=(--model deepseek-v4.1-flash) ;;
      nemochonk-nano)  PLAN_ARGS+=(--model nemochonk-nano-95b) ;;
      nemochonk-flash) PLAN_ARGS+=(--model nemochonk-flash-422b) ;;
      *) echo "--plan with --profile $PROFILE needs --model-path" >&2; exit 1 ;;
    esac
  fi
  PLANNED=$(python3 "$SCRIPT_DIR/gpu_plan.py" "${PLAN_ARGS[@]}") || exit 1
  REST=()
  for a in "${ORIG_ARGS[@]}"; do [ "$a" = "--plan" ] || REST+=("$a"); done
  echo "[plan] $PLANNED"
  # shellcheck disable=SC2086
  exec "$0" $PLANNED "${REST[@]}"
fi

case "$PROFILE" in
  qwen38)
    MODEL_FILE="${MODEL_FILE:-Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf}"
    DRAFT_FILE="${DRAFT_FILE:-Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf}"
    CTX="${CTX:-229376}"
    CRAM="${CRAM:-15360}"
    NMAX="${NMAX:-15}"
    ALIAS="${ALIAS:-qwen3.8-27b}"
    KV_TYPE="${KV_TYPE:-q8_0}"
    ENGINE_SUBDIR=$([ "$STOCK" -eq 1 ] && echo "engine-stock" || echo "engine")
    ;;
  qwen4)
    MODEL_FILE="${MODEL_FILE:-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
    DRAFT_FILE="${DRAFT_FILE:-mtp-Qwen4-35B-A3B-Q8_0.gguf}"
    CTX="${CTX:-131072}"
    CRAM="${CRAM:-4096}"
    NMAX="${NMAX:-2}"
    ALIAS="${ALIAS:-qwen4-35b-a3b}"
    KV_TYPE="${KV_TYPE:-f16}"
    ENGINE_SUBDIR=$([ "$STOCK" -eq 1 ] && echo "engine-qwen4-stock" || echo "engine-qwen4")
    ;;
  flashnext)
    # Qwen3.8-Flash-Next (and Qwen4-Flash-Next if it keeps the same qwen4exp architecture): 125B-A6B,
    # 48 layers, 512 experts (10 + 1 shared), a ~29 GB n-gram table kept in host RAM. Default 256K f16 KV
    # (strictly lossless); plan it with scripts/gpu_plan.py and pass --opt-all after verify.sh passes.
    [ -n "$MODEL_FILE" ] || { echo "--profile flashnext needs --model-path (first .gguf shard)" >&2; exit 1; }
    DRAFT_FILE="${DRAFT_FILE:-none}"
    CTX="${CTX:-262144}"
    CRAM="${CRAM:-4096}"
    NMAX="${NMAX:-3}"
    ALIAS="${ALIAS:-qwen3.8-flash-next}"
    KV_TYPE="${KV_TYPE:-f16}"
    TABLE_ON="${TABLE_ON:-ram}"
if [ "$HIGH_CONCURRENCY" -eq 1 ]; then
  [ "$NP_SET" -eq 0 ] && NP=128
  CRAM=0
  CKPT=0
fi
    ENGINE_SUBDIR=$([ "$STOCK" -eq 1 ] && echo "engine-qwen4-stock" || echo "engine-qwen4")
    ;;
  deepseek41)
    # DeepSeek-V4.1-Flash-1214 (Dec 14 2026): 40 layers, hidden=5120, 384 experts (6 + 1 shared), 32-head
    # Lightning Indexer, DSpark block_size=5 drafter, 110.6 GB Engram table streamed from NVMe.
    # Default 256K f16 KV (strictly lossless); pass --opt-all after verify.sh passes.
    [ -n "$MODEL_FILE" ] || { echo "--profile deepseek41 needs --model-path (first .gguf shard)" >&2; exit 1; }
    DRAFT_FILE="${DRAFT_FILE:-none}"
    CTX="${CTX:-262144}"
    CRAM="${CRAM:-4096}"
    NMAX="${NMAX:-5}"
    ALIAS="${ALIAS:-deepseek-v4.1-flash}"
    KV_TYPE="${KV_TYPE:-f16}"
    TABLE_ON="${TABLE_ON:-nvme}"
    ENGINE_SUBDIR=$([ "$STOCK" -eq 1 ] && echo "engine-qwen4-stock" || echo "engine-qwen4")
    ;;
  nemochonk|nemochonk-nano|nemochonk-flash)
    # Mistral 5 NemoChonk (Nano-95B-A7B & Flash-422B-A24B): MXFP4 512E top-10 MoE, clamped ReLU^2,
    # 3-stream wide residual, 3-Householder GDP (H=24 Nano / H=40 Flash), sparse MQA (D=256, GQA=16/32)
    # with 4H/8H FP8 Lightning Indexer, built-in 3-token MTP, 1M native context (f16 KV = 12 KB/tok!).
    [ -n "$MODEL_FILE" ] || { echo "--profile $PROFILE needs --model-path (first .gguf shard)" >&2; exit 1; }
    DRAFT_FILE="${DRAFT_FILE:-none}"
    CTX="${CTX:-262144}"
    CRAM="${CRAM:-4096}"
    NMAX="${NMAX:-3}"
    if [ "$PROFILE" = "nemochonk-flash" ]; then
      ALIAS="${ALIAS:-nemochonk-flash-422b}"
    elif [ "$PROFILE" = "nemochonk-nano" ]; then
      ALIAS="${ALIAS:-nemochonk-nano-95b}"
    else
      ALIAS="${ALIAS:-nemochonk}"
    fi
    KV_TYPE="${KV_TYPE:-f16}"
    ENGINE_SUBDIR=$([ "$STOCK" -eq 1 ] && echo "engine-nemochonk-stock" || echo "engine-nemochonk")
    ;;
  *)
    echo "Unknown --profile '$PROFILE' (expected: qwen38, qwen4, flashnext, deepseek41, nemochonk, nemochonk-nano, nemochonk-flash)" >&2
    exit 1
    ;;
esac
TABLE_ON="${TABLE_ON:-ram}"
if [ "$HIGH_CONCURRENCY" -eq 1 ]; then
  [ "$NP_SET" -eq 0 ] && NP=128
  CRAM=0
  CKPT=0
fi

BIN="${BIN_OVERRIDE:-$REPO_DIR/$ENGINE_SUBDIR/build/bin/llama-server}"
[ -x "$BIN" ] || { echo "Missing $BIN — run scripts/build.sh --profile $PROFILE first." >&2; exit 1; }

MODEL_PATH="$MODEL_FILE"
[ -f "$MODEL_PATH" ] || MODEL_PATH="$REPO_DIR/models/$MODEL_FILE"
[ -f "$MODEL_PATH" ] || { echo "Target model not found: $MODEL_PATH" >&2; exit 1; }

DRAFT_ARGS=()
# Auto-discover Unsloth sidecar MTP file (e.g. mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) next to or one dir above MODEL_PATH.
if [ -z "$DRAFT_FILE" ] && [ "$MTP_MODE" != "off" ] && \
   { [ "$PROFILE" = "nemochonk" ] || [ "$PROFILE" = "nemochonk-nano" ] || [ "$PROFILE" = "nemochonk-flash" ]; }; then
  MODEL_DIR="$(dirname "$MODEL_PATH")"
  PARENT_DIR="$(dirname "$MODEL_DIR")"
  for cand in \
      "$MODEL_DIR"/mtp-*NemoChonk*Q8_0.gguf \
      "$PARENT_DIR"/mtp-*NemoChonk*Q8_0.gguf \
      "$MODEL_DIR"/mtp-*nemochonk*.gguf \
      "$PARENT_DIR"/mtp-*nemochonk*.gguf \
      "$MODEL_DIR"/mtp/mtp-*NemoChonk*.gguf \
      "$PARENT_DIR"/mtp/mtp-*NemoChonk*.gguf; do
    if [ -f "$cand" ]; then
      DRAFT_FILE="$cand"
      echo "[nemochonk] auto-detected sidecar MTP drafter: $DRAFT_FILE" >&2
      break
    fi
  done
fi
if [ -n "$DRAFT_FILE" ] && [ "$DRAFT_FILE" != "none" ]; then
  DRAFT_PATH="$DRAFT_FILE"
  [ -f "$DRAFT_PATH" ] || DRAFT_PATH="$REPO_DIR/models/$DRAFT_FILE"
  if [ -f "$DRAFT_PATH" ]; then
    if [ "$PROFILE" = "qwen4" ] || [ "$PROFILE" = "flashnext" ] || [ "$PROFILE" = "nemochonk" ] || [ "$PROFILE" = "nemochonk-nano" ] || [ "$PROFILE" = "nemochonk-flash" ]; then
      if [ -n "$SPEC_TYPE_ARG" ]; then
        BASE_SPEC_TYPE="$SPEC_TYPE_ARG"
      elif [[ "$(basename "$DRAFT_PATH" | tr '[:upper:]' '[:lower:]')" == *dflash2* ]]; then
        BASE_SPEC_TYPE="draft-dflash2"
      elif [[ "$(basename "$DRAFT_PATH" | tr '[:upper:]' '[:lower:]')" == *dflash* ]]; then
        BASE_SPEC_TYPE="draft-dflash"
      else
        BASE_SPEC_TYPE="draft-mtp"
      fi
      SPEC_TYPE="$BASE_SPEC_TYPE"
      # --lookup: try a prompt n-gram match first (long verbatim continuations: code edits, quoting the context),
      # fall back to the drafter. Every drafted token is checked by the target, so the output is unchanged.
      [ "$LOOKUP" -eq 1 ] && SPEC_TYPE="ngram-mod,$BASE_SPEC_TYPE"
      if [ "$BASE_SPEC_TYPE" = "draft-dflash2" ] || [ "$BASE_SPEC_TYPE" = "draft-dflash" ]; then
        DRAFT_ARGS=(
          -md "$DRAFT_PATH"
          --spec-type "$SPEC_TYPE"
          --spec-draft-ngl 999
          --spec-draft-type-k f16
          --spec-draft-type-v f16
          --spec-draft-sampling probabilistic
        )
        # Let DFlash2 default to its GGUF block_size - 1 unless --n-max was passed explicitly.
        if [ "$NMAX_SET" -eq 1 ] && [ -n "$NMAX" ]; then
          DRAFT_ARGS+=(--spec-draft-n-max "$NMAX")
        fi
      else
        if [ -z "$DRAFT_UB" ] && [ "${CTX:-0}" -ge 262144 ]; then
          DRAFT_UB=128
        fi
        DRAFT_ARGS=(
          -md "$DRAFT_PATH"
          --spec-type "$SPEC_TYPE"
          --spec-draft-n-max "$NMAX"
          --spec-draft-ngl 999
          --spec-draft-type-k "$KV_TYPE"
          --spec-draft-type-v "$KV_TYPE"
        )
        if [ -n "$DRAFT_UB" ]; then
          DRAFT_ARGS+=(--spec-draft-n-ubatch "$DRAFT_UB")
        fi
      fi
    elif [ "$PROFILE" = "deepseek41" ]; then
      # DeepSeek-V4.1-Flash-1214 native DSpark drafter (dspark_block_size=5, Markov head).
      SPEC_TYPE="draft-dspark"
      [ "$LOOKUP" -eq 1 ] && SPEC_TYPE="ngram-mod,draft-dspark"
      DRAFT_ARGS=(
        -md "$DRAFT_PATH"
        --spec-type "$SPEC_TYPE"
        --spec-draft-n-max "$NMAX"
        --spec-draft-ngl 999
        --spec-draft-type-k "$KV_TYPE"
        --spec-draft-type-v "$KV_TYPE"
        --spec-draft-sampling probabilistic
      )
      if [ -n "$DRAFT_UB" ]; then
        DRAFT_ARGS+=(--spec-draft-n-ubatch "$DRAFT_UB")
      fi
    else
      DRAFT_ARGS=(
        -md "$DRAFT_PATH"
        --spec-type draft-dflash
        --spec-draft-n-max "$NMAX"
        --spec-draft-ngl 999
        --spec-draft-type-k f16
        --spec-draft-type-v f16
        --spec-draft-sampling probabilistic
      )
    fi
  else
    echo "[warn] Drafter not found at $DRAFT_PATH; launching without speculative drafting." >&2
  fi
fi
# No drafter model (Flash-Next without an MTP file, NemoChonk built-in MTP, or --draft-path none):
if [ "${#DRAFT_ARGS[@]}" -eq 0 ] && [ "$PROFILE" != "qwen38" ]; then
  if [ -n "$SPEC_TYPE_ARG" ]; then
    DRAFT_ARGS=(--spec-type "$SPEC_TYPE_ARG")
    [ -n "$NMAX" ] && DRAFT_ARGS+=(--spec-draft-n-max "$NMAX")
  elif [ "$PROFILE" = "nemochonk" ] || [ "$PROFILE" = "nemochonk-nano" ] || [ "$PROFILE" = "nemochonk-flash" ]; then
    USE_BUILTIN_MTP=0
    if [ "$MTP_MODE" = "on" ]; then
      USE_BUILTIN_MTP=1
    elif [ "$MTP_MODE" = "auto" ] && command -v python3 >/dev/null 2>&1; then
      if python3 -c "
import sys, struct
with open(sys.argv[1], 'rb') as f:
    if f.read(4) != b'GGUF': sys.exit(1)
    ver = struct.unpack('<I', f.read(4))[0]
    nt, nkv = struct.unpack('<QQ', f.read(16))
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def skip_val(t):
        if t in sizes: f.seek(sizes[t], 1)
        elif t == 8: f.seek(struct.unpack('<Q', f.read(8))[0], 1)
        elif t == 9:
            et, ln = struct.unpack('<IQ', f.read(12))
            if et in sizes: f.seek(sizes[et]*ln, 1)
            else:
                for _ in range(ln): skip_val(et)
        else: sys.exit(1)
    for _ in range(nkv):
        kl = struct.unpack('<Q', f.read(8))[0]
        k = f.read(kl).decode('utf-8', 'ignore')
        vt = struct.unpack('<I', f.read(4))[0]
        if k.endswith('.nextn_predict_layers') and vt in (4,5):
            v = struct.unpack('<I' if vt==4 else '<i', f.read(4))[0]
            sys.exit(0 if v > 0 else 1)
        skip_val(vt)
sys.exit(1)
" "$MODEL_PATH" 2>/dev/null; then
        USE_BUILTIN_MTP=1
      fi
    fi
    if [ "$USE_BUILTIN_MTP" -eq 1 ]; then
      SPEC_TYPE="draft-mtp"
      [ "$LOOKUP" -eq 1 ] && SPEC_TYPE="ngram-mod,draft-mtp"
      DRAFT_ARGS=(--spec-type "$SPEC_TYPE" --spec-draft-n-max "${NMAX:-3}")
    elif [ "$LOOKUP" -eq 1 ]; then
      DRAFT_ARGS=(--spec-type ngram-mod)
    fi
  elif [ "$LOOKUP" -eq 1 ]; then
    DRAFT_ARGS=(--spec-type ngram-mod)
  fi
fi
if [ "$LOOKUP" -eq 1 ] && [ "${#DRAFT_ARGS[@]}" -gt 0 ]; then
  [ -n "$NGRAM_MAX" ]   && DRAFT_ARGS+=(--spec-ngram-mod-n-max "$NGRAM_MAX")
  [ -n "$NGRAM_MATCH" ] && DRAFT_ARGS+=(--spec-ngram-mod-n-match "$NGRAM_MATCH")
fi

# Several cards: number them the way nvidia-smi does, in the order given (llama.cpp puts the
# output head on the last one, so list the biggest card last).
[[ "$TABLE_ON" =~ ^(ram|nvme)$ ]] || { echo "--table-on: ram or nvme" >&2; exit 1; }
if [ -n "$GPUS" ]; then
  [[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "--gpus takes nvidia-smi indices, e.g. 3,2,1,0" >&2; exit 1; }
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# Apply optional V100 power cap (recommended 220 W on PCIe passively cooled cards; 150 W rigs work,
# prefill loses more than decode). Only the selected cards are touched.
if [ "${PL:-0}" -gt 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  if sudo -n nvidia-smi -pm 1 >/dev/null 2>&1; then
    if [ -n "$GPUS" ]; then
      IFS=',' read -r -a PL_IDS <<< "$GPUS"
      for i in "${PL_IDS[@]}"; do sudo -n nvidia-smi -i "$i" -pl "$PL" >/dev/null 2>&1 || true; done
    else
      sudo -n nvidia-smi -pl "$PL" >/dev/null 2>&1 || true
    fi
  fi
fi

# Tensor parallelism (-sm tensor) runs every layer on every card through llama.cpp's meta backend.
# The v100fast graph fusions were verified on whole layers on one card; until a parity run
# (scripts/parity.py) passes on the split, start with them off. LLAMA_SM70_TP_SAFE=0 keeps them on;
# any flag you set yourself wins.
if [ "$SPLIT_MODE" = "tensor" ] && [ "${LLAMA_SM70_TP_SAFE:-1}" != "0" ]; then
  if [ "$OPT_ALL" -eq 1 ]; then
    # Keep 100% single-device local QSA/norm/HC/router/delta-kpool fusions ON so 256K-500K TP decode avoids
    # dense mask scans, F32 indexer gathers, and 7 MB/step PCIe k-pool copies; only guard act-cache / f16-out / 384-topk.
    for v in LLAMA_SM70_FUSED_ROUTER_TOPK LLAMA_SM70_FAST_TOPK_384 \
             LLAMA_SM70_PF_ACT_CACHE LLAMA_SM70_GATED_F16_OUT; do
      export "$v=${!v:-0}"
    done
    echo "[tensor split + opt-all] local QSA/norm/HC/router-512/delta-kpool fusions ON for 256K-500K decode (LLAMA_SM70_TP_SAFE=0 for all)" >&2
  else
    for v in LLAMA_SM70_FUSED_TOPK_SPARSE_FA LLAMA_SM70_FUSED_INDEXER_GATHER LLAMA_SM70_FUSED_ROUTER_TOPK \
             LLAMA_SM70_FUSED_ROUTER_TOPK_512 LLAMA_SM70_FAST_TOPK_384 \
             LLAMA_SM70_WIDE_RES LLAMA_SM70_MAMBA2_GNORM LLAMA_SM70_RELU_SQR_CLAMP LLAMA_SM70_GDN_HALF_V LLAMA_SM70_GDP_GATE_CLAMP \
             LLAMA_SM70_FUSED_ADD_RMS LLAMA_SM70_DUAL_NORM_SCALE LLAMA_SM70_HC_VEC4 LLAMA_SM70_HC_UP_HMMA LLAMA_SM70_HC_UP_EXT LLAMA_SM70_GDN_PREP \
             LLAMA_SM70_PF_ACT_CACHE LLAMA_SM70_GATED_F16_OUT LLAMA_SM70_GPU_KPOOL; do
      export "$v=${!v:-0}"
    done
    echo "[tensor split] v100fast graph fusions off until parity is checked (LLAMA_SM70_TP_SAFE=0 to keep them)" >&2
  fi
fi

if [ "$STOCK" -eq 0 ]; then
  if [ "$PROFILE" = "nemochonk" ] || [ "$PROFILE" = "nemochonk-nano" ] || [ "$PROFILE" = "nemochonk-flash" ]; then
    # NemoChonk (Nano-95B & Flash-422B) Volta sm_70 optimization flags (all strictly lossless; override any to 0 to disable)
    export LLAMA_SM70_MOE_HMMA="${LLAMA_SM70_MOE_HMMA:-1}"
    export LLAMA_SM70_MOE_HMMA_LOWM="${LLAMA_SM70_MOE_HMMA_LOWM:-1}"
    export LLAMA_SM70_MOE_HMMA_MXFP4="${LLAMA_SM70_MOE_HMMA_MXFP4:-1}"
    export LLAMA_SM70_MOE_HMMA_EXT="${LLAMA_SM70_MOE_HMMA_EXT:-1}"
    export LLAMA_SM70_MOE_DEDUP="${LLAMA_SM70_MOE_DEDUP:-1}"
    export LLAMA_SM70_MOE_DEDUP_EXT="${LLAMA_SM70_MOE_DEDUP_EXT:-1}"
    export LLAMA_SM70_MOE_REDUCE_ANYK="${LLAMA_SM70_MOE_REDUCE_ANYK:-1}"
    export LLAMA_SM70_RELU_SQR_CLAMP="${LLAMA_SM70_RELU_SQR_CLAMP:-1}"
    export LLAMA_SM70_WIDE_RES="${LLAMA_SM70_WIDE_RES:-1}"
    export LLAMA_SM70_MAMBA2_GNORM="${LLAMA_SM70_MAMBA2_GNORM:-1}"
    export LLAMA_SM70_GDP_GATE_CLAMP="${LLAMA_SM70_GDP_GATE_CLAMP:-1}"
    export LLAMA_SM70_DIRECT_SSM_CONV_WIDE="${LLAMA_SM70_DIRECT_SSM_CONV_WIDE:-1}"
    export LLAMA_SM70_FAST_TOPK_512="${LLAMA_SM70_FAST_TOPK_512:-1}"
    export LLAMA_SM70_FUSED_ROUTER_TOPK_512="${LLAMA_SM70_FUSED_ROUTER_TOPK_512:-1}"
    export LLAMA_SM70_INDEXER_HMMA="${LLAMA_SM70_INDEXER_HMMA:-1}"
    export LLAMA_SM70_INDEXER_DECODE_HMMA="${LLAMA_SM70_INDEXER_DECODE_HMMA:-1}"
    export LLAMA_SM70_INDEXER_MULTIHEAD_HMMA="${LLAMA_SM70_INDEXER_MULTIHEAD_HMMA:-1}"
    export LLAMA_SM70_FAST_TOPK_1CTA="${LLAMA_SM70_FAST_TOPK_1CTA:-1}"
    export LLAMA_SM70_FAST_TOPK_DECODE="${LLAMA_SM70_FAST_TOPK_DECODE:-1}"
    export LLAMA_SM70_QSA_FA="${LLAMA_SM70_QSA_FA:-1}"
    export LLAMA_SM70_QSA_FA_ANY_GQA="${LLAMA_SM70_QSA_FA_ANY_GQA:-1}"
    export LLAMA_SM70_QSA_FA_1Q="${LLAMA_SM70_QSA_FA_1Q:-1}"
    export LLAMA_SM70_FUSED_TOPK_SPARSE_FA="${LLAMA_SM70_FUSED_TOPK_SPARSE_FA:-1}"
    export LLAMA_SM70_FAST_SPARSE_COMPACT="${LLAMA_SM70_FAST_SPARSE_COMPACT:-1}"
    export LLAMA_SM70_GDN_CHUNK="${LLAMA_SM70_GDN_CHUNK:-1}"
    export LLAMA_SM70_GDN_CHUNK_SPEC="${LLAMA_SM70_GDN_CHUNK_SPEC:-1}"
    export LLAMA_SM70_GDN_H24="${LLAMA_SM70_GDN_H24:-1}"
    export LLAMA_SM70_GDN_H40="${LLAMA_SM70_GDN_H40:-1}"
    export LLAMA_SM70_GDN_ZERO_TAIL="${LLAMA_SM70_GDN_ZERO_TAIL:-1}"
    export LLAMA_SM70_GDN_HALF_V="${LLAMA_SM70_GDN_HALF_V:-1}"
    export LLAMA_SM70_MMVF_VEC4="${LLAMA_SM70_MMVF_VEC4:-1}"
    export LLAMA_SM70_MMVF_VEC4_F16="${LLAMA_SM70_MMVF_VEC4_F16:-1}"
    export LLAMA_SM70_SKINNY_3CTA="${LLAMA_SM70_SKINNY_3CTA:-1}"
    export LLAMA_SM70_SKINNY_GNT_3CTA="${LLAMA_SM70_SKINNY_GNT_3CTA:-1}"
    export LLAMA_SM70_SKINNY_WAVEFIX="${LLAMA_SM70_SKINNY_WAVEFIX:-1}"
    export LLAMA_SM70_SKINNY_80SM="${LLAMA_SM70_SKINNY_80SM:-1}"
    export LLAMA_SM70_SKINNY_N12288="${LLAMA_SM70_SKINNY_N12288:-1}"
    export LLAMA_SM70_Q8_LM_HEAD="${LLAMA_SM70_Q8_LM_HEAD:-1}"
    export LLAMA_SM70_Q8_SMALL_N64="${LLAMA_SM70_Q8_SMALL_N64:-1}"
    export LLAMA_SM70_Q8_SPLITK_CTA="${LLAMA_SM70_Q8_SPLITK_CTA:-1}"
    export LLAMA_SM70_FAST_Q8_LMHEAD="${LLAMA_SM70_FAST_Q8_LMHEAD:-1}"
    export LLAMA_SM70_FAST_Q8_LMHEAD_EXT="${LLAMA_SM70_FAST_Q8_LMHEAD_EXT:-1}"
    export LLAMA_SM70_BF16_AS_F16="${LLAMA_SM70_BF16_AS_F16:-1}"
    export LLAMA_SM70_MULTI_GRAPH="${LLAMA_SM70_MULTI_GRAPH:-1}"
    export LLAMA_SM70_AR_NGPU="${LLAMA_SM70_AR_NGPU:-1}"
    export LLAMA_SM70_AR_P2P="${LLAMA_SM70_AR_P2P:-1}"
    export LLAMA_SM70_TP_FFN_FINE="${LLAMA_SM70_TP_FFN_FINE:-1}"
    export LLAMA_SM70_PF_ACT_CACHE="${LLAMA_SM70_PF_ACT_CACHE:-1}"
    export LLAMA_SM70_ASYNC_SET="${LLAMA_SM70_ASYNC_SET:-1}"
    export LLAMA_SM70_FAST_D2H="${LLAMA_SM70_FAST_D2H:-1}"
  elif [ "$PROFILE" = "qwen4" ] || [ "$PROFILE" = "flashnext" ] || [ "$PROFILE" = "deepseek41" ]; then
    # Qwen4-family Volta sm_70 optimization flags (all strictly lossless; override any to 0 to disable)
    export LLAMA_SM70_SPARSE_FA="${LLAMA_SM70_SPARSE_FA:-1}"
    export LLAMA_SM70_SPARSE_FA_MIN_KV="${LLAMA_SM70_SPARSE_FA_MIN_KV:-4096}"
    export LLAMA_SM70_SPARSE_FA_NCOLS1="${LLAMA_SM70_SPARSE_FA_NCOLS1:-4}"
    export LLAMA_SM70_FA_Q8_NATIVE="${LLAMA_SM70_FA_Q8_NATIVE:-1}"
    export LLAMA_SM70_FAST_SPARSE_COMPACT="${LLAMA_SM70_FAST_SPARSE_COMPACT:-1}"
    export LLAMA_SM70_INDEXER_HMMA="${LLAMA_SM70_INDEXER_HMMA:-1}"
    export LLAMA_SM70_FAST_IM2COL="${LLAMA_SM70_FAST_IM2COL:-1}"
    export LLAMA_SM70_MOE_HMMA="${LLAMA_SM70_MOE_HMMA:-1}"
    export LLAMA_SM70_MOE_HMMA_LOWM="${LLAMA_SM70_MOE_HMMA_LOWM:-1}"
    export LLAMA_SM70_MOE_HMMA_NVFP4="${LLAMA_SM70_MOE_HMMA_NVFP4:-1}"
    export LLAMA_SM70_MOE_DEDUP_NVFP4="${LLAMA_SM70_MOE_DEDUP_NVFP4:-1}"
    export LLAMA_SM70_NVFP4_TC="${LLAMA_SM70_NVFP4_TC:-1}"
    export LLAMA_SM70_HC_VEC4="${LLAMA_SM70_HC_VEC4:-1}"
    export LLAMA_SM70_GDN_CHUNK="${LLAMA_SM70_GDN_CHUNK:-1}"
    export LLAMA_SM70_GDN_CHUNK_SPEC="${LLAMA_SM70_GDN_CHUNK_SPEC:-1}"
    export LLAMA_SM70_GDN_H32="${LLAMA_SM70_GDN_H32:-1}"
    export LLAMA_SM70_GDN_H48="${LLAMA_SM70_GDN_H48:-1}"
    export LLAMA_SM70_GDN_REPLAY="${LLAMA_SM70_GDN_REPLAY:-1}"
    export LLAMA_SM70_GDN_ZERO_TAIL="${LLAMA_SM70_GDN_ZERO_TAIL:-1}"
    export LLAMA_SM70_DIRECT_SSM_CONV="${LLAMA_SM70_DIRECT_SSM_CONV:-1}"
    export LLAMA_SM70_DIRECT_SSM_PREFILL="${LLAMA_SM70_DIRECT_SSM_PREFILL:-1}"
    export LLAMA_SM70_FUSED_ADD_RMS="${LLAMA_SM70_FUSED_ADD_RMS:-1}"
    export LLAMA_SM70_PF_ACT_CACHE="${LLAMA_SM70_PF_ACT_CACHE:-1}"
    export LLAMA_SM70_SWIGLU_VEC4="${LLAMA_SM70_SWIGLU_VEC4:-1}"
    export LLAMA_SM70_BF16_AS_F16="${LLAMA_SM70_BF16_AS_F16:-1}"
    export LLAMA_SM70_BF16_CACHE="${LLAMA_SM70_BF16_CACHE:-1}"
    export LLAMA_SM70_ASYNC_SET="${LLAMA_SM70_ASYNC_SET:-1}"
    export LLAMA_SM70_FAST_D2H="${LLAMA_SM70_FAST_D2H:-1}"
    export LLAMA_SM70_MULTI_GRAPH="${LLAMA_SM70_MULTI_GRAPH:-1}"
    export LLAMA_SM70_LAZY_BS="${LLAMA_SM70_LAZY_BS:-1}"
    export LLAMA_SM70_DEQUANT_FAST="${LLAMA_SM70_DEQUANT_FAST:-1}"
    export LLAMA_SM70_SKINNY_3CTA="${LLAMA_SM70_SKINNY_3CTA:-1}"
    export LLAMA_SM70_SKINNY_GNT_3CTA="${LLAMA_SM70_SKINNY_GNT_3CTA:-1}"
    export LLAMA_SM70_SKINNY_WAVEFIX="${LLAMA_SM70_SKINNY_WAVEFIX:-1}"
    export LLAMA_SM70_SKINNY_N12288="${LLAMA_SM70_SKINNY_N12288:-1}"
    if [ "$PROFILE" = "deepseek41" ]; then
      # DeepSeek-V4.1-Flash-1214 hidden_size=5120 benefits from the 2-CTA N=5120 skinny GEMV path.
      export LLAMA_SM70_SKINNY_N5120_2CTA="${LLAMA_SM70_SKINNY_N5120_2CTA:-1}"
    fi
    export LLAMA_SM70_Q8_LM_HEAD="${LLAMA_SM70_Q8_LM_HEAD:-1}"
    export LLAMA_SM70_Q8_SMALL_N64="${LLAMA_SM70_Q8_SMALL_N64:-1}"
    export LLAMA_SM70_Q8_SPLITK_CTA="${LLAMA_SM70_Q8_SPLITK_CTA:-1}"
    export LLAMA_SM70_HC_UP_HMMA="${LLAMA_SM70_HC_UP_HMMA:-1}"
    export LLAMA_SM70_MOE_DEDUP="${LLAMA_SM70_MOE_DEDUP:-1}"
    export LLAMA_SM70_MMVF_VEC4="${LLAMA_SM70_MMVF_VEC4:-1}"
    export LLAMA_SM70_FAST_TOPK="${LLAMA_SM70_FAST_TOPK:-1}"
    export LLAMA_SM70_GDN_PREP="${LLAMA_SM70_GDN_PREP:-1}"
    export LLAMA_SM70_PLE_HOST="${LLAMA_SM70_PLE_HOST:-1}"
    # Wave 6 + Wave 7 Volta sm_70 long-context & decode optimizations (all strictly lossless)
    export LLAMA_SM70_FUSED_INDEXER_GATHER="${LLAMA_SM70_FUSED_INDEXER_GATHER:-1}"
    export LLAMA_SM70_QSA_FA="${LLAMA_SM70_QSA_FA:-1}"
    export LLAMA_SM70_FUSED_TOPK_SPARSE_FA="${LLAMA_SM70_FUSED_TOPK_SPARSE_FA:-1}"
    export LLAMA_SM70_QSA_FA_1Q="${LLAMA_SM70_QSA_FA_1Q:-1}"
    export LLAMA_SM70_FAST_TOPK_1CTA="${LLAMA_SM70_FAST_TOPK_1CTA:-1}"
    export LLAMA_SM70_FAST_Q8_LMHEAD="${LLAMA_SM70_FAST_Q8_LMHEAD:-1}"
    export LLAMA_SM70_FAST_TOPK_DECODE="${LLAMA_SM70_FAST_TOPK_DECODE:-1}"
    export LLAMA_SM70_INDEXER_DECODE_HMMA="${LLAMA_SM70_INDEXER_DECODE_HMMA:-1}"
    # --table-on nvme: leave the n-gram / PLE table on disk and read rows on demand (lazy mode) instead of
    # preloading it into RAM. Fine for Flash-Next's single n-gram lookup; per-layer PLE costs ~48 faults/step.
    if [ "$TABLE_ON" = "nvme" ]; then
      export LLAMA_SM70_PLE_PRELOAD="${LLAMA_SM70_PLE_PRELOAD:-0}"
    else
      export LLAMA_SM70_PLE_PRELOAD="${LLAMA_SM70_PLE_PRELOAD:-1}"
    fi
    export LLAMA_SM70_GPU_KPOOL="${LLAMA_SM70_GPU_KPOOL:-1}"
    export LLAMA_SM70_SKINNY_80SM="${LLAMA_SM70_SKINNY_80SM:-1}"
    export LLAMA_SM70_FUSED_ROUTER_TOPK="${LLAMA_SM70_FUSED_ROUTER_TOPK:-1}"
    # Opt-in Volta sm_70 kernels for Flash-Next (512E/top-10, GQA=12, IQ3_S/IQ3_XXS/IQ2_XS) and
    # DeepSeek-V4.1 (384E/top-6, multi-head Lightning Indexer, host Engram gather). Pass --opt-all
    # (or export individual vars=1) after scripts/verify.sh --profile qwen4 passes on your V100s.
    OPT_DEF=$([ "$OPT_ALL" -eq 1 ] && echo "1" || echo "0")
    export LLAMA_SM70_MOE_REDUCE_ANYK="${LLAMA_SM70_MOE_REDUCE_ANYK:-$OPT_DEF}"
    export LLAMA_SM70_FAST_TOPK_512="${LLAMA_SM70_FAST_TOPK_512:-$OPT_DEF}"
    export LLAMA_SM70_FUSED_ROUTER_TOPK_512="${LLAMA_SM70_FUSED_ROUTER_TOPK_512:-$OPT_DEF}"
    export LLAMA_SM70_FAST_TOPK_384="${LLAMA_SM70_FAST_TOPK_384:-$OPT_DEF}"
    export LLAMA_SM70_QSA_FA_ANY_GQA="${LLAMA_SM70_QSA_FA_ANY_GQA:-$OPT_DEF}"
    export LLAMA_SM70_MOE_DEDUP_EXT="${LLAMA_SM70_MOE_DEDUP_EXT:-$OPT_DEF}"
    export LLAMA_SM70_MOE_HMMA_EXT="${LLAMA_SM70_MOE_HMMA_EXT:-$OPT_DEF}"
    export LLAMA_SM70_HC_UP_EXT="${LLAMA_SM70_HC_UP_EXT:-$OPT_DEF}"
    export LLAMA_SM70_DUAL_NORM_SCALE="${LLAMA_SM70_DUAL_NORM_SCALE:-$OPT_DEF}"
    export LLAMA_SM70_MMVF_VEC4_F16="${LLAMA_SM70_MMVF_VEC4_F16:-$OPT_DEF}"
    export LLAMA_SM70_NO_GATE_CONT="${LLAMA_SM70_NO_GATE_CONT:-$OPT_DEF}"
    export LLAMA_SM70_PIPELINE_PREFILL="${LLAMA_SM70_PIPELINE_PREFILL:-$OPT_DEF}"
    export LLAMA_SM70_AR_NGPU="${LLAMA_SM70_AR_NGPU:-$OPT_DEF}"
    export LLAMA_SM70_AR_P2P="${LLAMA_SM70_AR_P2P:-$OPT_DEF}"
    export LLAMA_SM70_TP_FFN_FINE="${LLAMA_SM70_TP_FFN_FINE:-$OPT_DEF}"
    export LLAMA_SM70_FAST_Q8_LMHEAD_EXT="${LLAMA_SM70_FAST_Q8_LMHEAD_EXT:-$OPT_DEF}"
    export LLAMA_SM70_INDEXER_MULTIHEAD_HMMA="${LLAMA_SM70_INDEXER_MULTIHEAD_HMMA:-$OPT_DEF}"
    export LLAMA_SM70_ENGRAM_HOST="${LLAMA_SM70_ENGRAM_HOST:-$OPT_DEF}"
    export LLAMA_SM70_QSA_CHUNK_PREFILL="${LLAMA_SM70_QSA_CHUNK_PREFILL:-$OPT_DEF}"
    export LLAMA_SM70_DSV41_FAST_CAND_MASK="${LLAMA_SM70_DSV41_FAST_CAND_MASK:-$OPT_DEF}"
    # one k-pool copy per card with QSA layers on a layer split (no effect on one card)
    export LLAMA_SM70_KPOOL_PEERS="${LLAMA_SM70_KPOOL_PEERS:-1}"
  else
    # Stage 9.1 Volta sm_70 flags for Qwen3.8-27B + DSpine
    export LLAMA_SM70_FA96="${LLAMA_SM70_FA96:-1}"
    export LLAMA_SM70_FA96_LDG="${LLAMA_SM70_FA96_LDG:-1}"
    export LLAMA_SM70_GDN_CHUNK="${LLAMA_SM70_GDN_CHUNK:-1}"
    export LLAMA_SM70_GDN_REPLAY="${LLAMA_SM70_GDN_REPLAY:-1}"
    export LLAMA_SM70_BF16_CACHE="${LLAMA_SM70_BF16_CACHE:-1}"
    export LLAMA_SM70_ASYNC_SET="${LLAMA_SM70_ASYNC_SET:-1}"
    export LLAMA_SM70_SKINNY_3CTA="${LLAMA_SM70_SKINNY_3CTA:-1}"
    export LLAMA_SM70_SKINNY_GNT_3CTA="${LLAMA_SM70_SKINNY_GNT_3CTA:-1}"
    export LLAMA_SM70_SKINNY_WAVEFIX="${LLAMA_SM70_SKINNY_WAVEFIX:-1}"
    export LLAMA_SM70_SKINNY_N5120_2CTA="${LLAMA_SM70_SKINNY_N5120_2CTA:-1}"
    export LLAMA_SM70_DYN_BLOCK="${LLAMA_SM70_DYN_BLOCK:-1}"
    export LLAMA_SM70_PREFILL_BC128="${LLAMA_SM70_PREFILL_BC128:-2}"
    export LLAMA_SM70_GDN_H48="${LLAMA_SM70_GDN_H48:-1}"
    export LLAMA_SM70_DIRECT_SSM_PREFILL="${LLAMA_SM70_DIRECT_SSM_PREFILL:-1}"
    export LLAMA_SM70_PF_ACT_CACHE="${LLAMA_SM70_PF_ACT_CACHE:-1}"
    export LLAMA_SM70_SWIGLU_VEC4="${LLAMA_SM70_SWIGLU_VEC4:-1}"
    export LLAMA_SM70_FAST_D2H="${LLAMA_SM70_FAST_D2H:-1}"
  fi
fi

EXTRA_ARGS=()
if [ "$PROFILE" = "qwen4" ] || [ "$PROFILE" = "flashnext" ] || [ "$PROFILE" = "deepseek41" ]; then
  # Keep the n-gram / PLE / Engram token table lazy-mmap'd on CPU (zero VRAM cost, a few rows per token).
  # Use more batch threads (-tb) during prefill for faster CPU embedding/n-gram gather while keeping -t low for decode.
  TB_VAL="${THREADS_BATCH:-8}"
  EXTRA_ARGS+=(--load-mode mmap --lazy-mode on -ot "per_layer_token_embd|ngram|engram=CPU" -t "${THREADS:-4}" -tb "$TB_VAL")
fi
if [ -n "$SPLIT_MODE" ]; then
  [[ "$SPLIT_MODE" =~ ^(none|layer|row|tensor)$ ]] || { echo "--split-mode: none, layer, row or tensor" >&2; exit 1; }
  EXTRA_ARGS+=(-sm "$SPLIT_MODE")
fi
if [ -n "$N_CPU_MOE" ]; then
  [[ "$N_CPU_MOE" =~ ^[0-9]+$ ]] || { echo "--n-cpu-moe takes a layer count" >&2; exit 1; }
  EXTRA_ARGS+=(-ncmoe "$N_CPU_MOE")
fi
if [ -n "$TENSOR_SPLIT" ]; then
  EXTRA_ARGS+=(-ts "$TENSOR_SPLIT")
fi
if [ -n "$DRAFT_DEVICE" ] && [ "${#DRAFT_ARGS[@]}" -gt 0 ]; then
  DRAFT_ARGS+=(-devd "$DRAFT_DEVICE")
fi
if [ -n "$API_KEY_FILE" ]; then
  EXTRA_ARGS+=(--api-key-file "$API_KEY_FILE")
fi

# Multi-GPU layer split: default logical batch (-b) to 8x ubatch (8192..16384) so multiple ubatches
# flow through the pipeline per llama_decode() instead of draining the pipeline every 2048 tokens.
if [ -z "$BATCH" ]; then
  if [ "$SPLIT_MODE" = "layer" ] && [[ "$GPUS" == *,* ]] && [ -z "$N_CPU_MOE" ]; then
    BATCH=$(( UB * 8 ))
    [ "$BATCH" -lt 8192 ] && BATCH=8192
    [ "$BATCH" -gt 16384 ] && BATCH=16384
  else
    BATCH=2048
  fi
fi
[ "$BATCH" -lt "$UB" ] && BATCH="$UB"

CMD=(
  "$BIN"
  -m "$MODEL_PATH"
  -ngl 999 -c "$CTX" -np "$NP" -fa on
  -ctk "$KV_TYPE" -ctv "$KV_TYPE"
  -b "$BATCH" -ub "$UB"
  --jinja --metrics --fit off
  --host "$HOST" --port "$PORT"
  --alias "$ALIAS"
  --backend-sampling
  --cache-ram "$CRAM" --ctx-checkpoints "$CKPT"
  "${DRAFT_ARGS[@]}"
  "${EXTRA_ARGS[@]}"
)

if [ "$BACKGROUND" -eq 1 ]; then
  nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
  PID=$!
  echo "Started llama-server ($PROFILE, PID=$PID, log=$LOG_FILE)"
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q ok; then
      echo "Server healthy on http://${HOST}:${PORT}/v1 (model: $ALIAS)"
      exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "Server exited unexpectedly. Last 30 lines of $LOG_FILE:" >&2
      tail -n 30 "$LOG_FILE" >&2
      exit 1
    fi
    sleep 2
  done
  echo "Timed out waiting for /health on port $PORT." >&2
  exit 1
else
  exec "${CMD[@]}"
fi
