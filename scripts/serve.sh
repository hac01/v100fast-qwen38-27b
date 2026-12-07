#!/usr/bin/env bash
# Launch Qwen3.8-27B (+ DSpine) or Qwen4-35B-A3B (+ MTP) on Tesla V100-PCIE-32GB
# with all verified Volta sm_70 optimizations.
set -euo pipefail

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
UB="${UB:-2048}"
DRAFT_UB="${DRAFT_UB:-}"
CRAM="${CRAM:-}"
CKPT="${CKPT:-8}"
NMAX="${NMAX:-}"
PL="${PL:-220}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
ALIAS="${ALIAS:-}"
API_KEY_FILE="${API_KEY_FILE:-}"
BACKGROUND=0
LOG_FILE="${LOG_FILE:-$REPO_DIR/v100fast-server.log}"

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)       PROFILE="$2"; shift 2 ;;
    --stock)         STOCK=1; shift ;;
    --bin)           BIN_OVERRIDE="$2"; shift 2 ;;
    --kv-type)       KV_TYPE="$2"; shift 2 ;;
    --background|-d) BACKGROUND=1; shift ;;
    --model-path)    MODEL_FILE="$2"; shift 2 ;;
    --draft-path)    DRAFT_FILE="$2"; shift 2 ;;
    --ctx)           CTX="$2"; shift 2 ;;
    --ub)            UB="$2"; shift 2 ;;
    --draft-ub)      DRAFT_UB="$2"; shift 2 ;;
    --n-max)         NMAX="$2"; shift 2 ;;
    --cache-ram)     CRAM="$2"; shift 2 ;;
    --host)          HOST="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --alias)         ALIAS="$2"; shift 2 ;;
    --api-key-file)  API_KEY_FILE="$2"; shift 2 ;;
    --power-limit)   PL="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--profile qwen38|qwen4] [--stock] [--background] [--host 127.0.0.1] [--port 8080] [--ctx N] [--ub N] [--draft-ub N] [--kv-type f16|q8_0] [--model-path FILE] [--draft-path FILE|none] [--cache-ram MB]"
      exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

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
  *)
    echo "Unknown --profile '$PROFILE' (expected: qwen38, qwen4)" >&2
    exit 1
    ;;
esac

BIN="${BIN_OVERRIDE:-$REPO_DIR/$ENGINE_SUBDIR/build/bin/llama-server}"
[ -x "$BIN" ] || { echo "Missing $BIN — run scripts/build.sh --profile $PROFILE first." >&2; exit 1; }

MODEL_PATH="$MODEL_FILE"
[ -f "$MODEL_PATH" ] || MODEL_PATH="$REPO_DIR/models/$MODEL_FILE"
[ -f "$MODEL_PATH" ] || { echo "Target model not found: $MODEL_PATH" >&2; exit 1; }

DRAFT_ARGS=()
if [ -n "$DRAFT_FILE" ] && [ "$DRAFT_FILE" != "none" ]; then
  DRAFT_PATH="$DRAFT_FILE"
  [ -f "$DRAFT_PATH" ] || DRAFT_PATH="$REPO_DIR/models/$DRAFT_FILE"
  if [ -f "$DRAFT_PATH" ]; then
    if [ "$PROFILE" = "qwen4" ]; then
      if [ -z "$DRAFT_UB" ] && [ "${CTX:-0}" -ge 262144 ]; then
        DRAFT_UB=128
      fi
      DRAFT_ARGS=(
        -md "$DRAFT_PATH"
        --spec-type draft-mtp
        --spec-draft-n-max "$NMAX"
        --spec-draft-ngl 999
        --spec-draft-type-k "$KV_TYPE"
        --spec-draft-type-v "$KV_TYPE"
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

# Apply optional V100 power cap (recommended 220 W on PCIe passively cooled cards)
if [ "${PL:-0}" -gt 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  if sudo -n nvidia-smi -pm 1 >/dev/null 2>&1; then
    sudo -n nvidia-smi -pl "$PL" >/dev/null 2>&1 || true
  fi
fi

if [ "$STOCK" -eq 0 ]; then
  if [ "$PROFILE" = "qwen4" ]; then
    # Qwen4 Volta sm_70 optimization flags (all strictly lossless; override any to 0 to disable)
    export LLAMA_SM70_SPARSE_FA="${LLAMA_SM70_SPARSE_FA:-1}"
    export LLAMA_SM70_SPARSE_FA_MIN_KV="${LLAMA_SM70_SPARSE_FA_MIN_KV:-4096}"
    export LLAMA_SM70_SPARSE_FA_NCOLS1="${LLAMA_SM70_SPARSE_FA_NCOLS1:-4}"
    export LLAMA_SM70_FA_Q8_NATIVE="${LLAMA_SM70_FA_Q8_NATIVE:-1}"
    export LLAMA_SM70_FAST_SPARSE_COMPACT="${LLAMA_SM70_FAST_SPARSE_COMPACT:-1}"
    export LLAMA_SM70_INDEXER_HMMA="${LLAMA_SM70_INDEXER_HMMA:-1}"
    export LLAMA_SM70_FAST_IM2COL="${LLAMA_SM70_FAST_IM2COL:-1}"
    export LLAMA_SM70_MOE_HMMA="${LLAMA_SM70_MOE_HMMA:-1}"
    export LLAMA_SM70_HC_VEC4="${LLAMA_SM70_HC_VEC4:-1}"
    export LLAMA_SM70_GDN_CHUNK="${LLAMA_SM70_GDN_CHUNK:-1}"
    export LLAMA_SM70_GDN_H32="${LLAMA_SM70_GDN_H32:-1}"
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
    export LLAMA_SM70_PLE_PRELOAD="${LLAMA_SM70_PLE_PRELOAD:-1}"
    export LLAMA_SM70_GPU_KPOOL="${LLAMA_SM70_GPU_KPOOL:-1}"
    export LLAMA_SM70_SKINNY_80SM="${LLAMA_SM70_SKINNY_80SM:-1}"
    export LLAMA_SM70_FUSED_ROUTER_TOPK="${LLAMA_SM70_FUSED_ROUTER_TOPK:-1}"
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
if [ "$PROFILE" = "qwen4" ]; then
  # Keep the 11.52 GB per-layer token engram table lazy-mmap'd on CPU RAM (zero VRAM cost, 1 row/tok lookup)
  EXTRA_ARGS+=(--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -t "${THREADS:-4}")
fi
if [ -n "$API_KEY_FILE" ]; then
  EXTRA_ARGS+=(--api-key-file "$API_KEY_FILE")
fi

CMD=(
  "$BIN"
  -m "$MODEL_PATH"
  -ngl 999 -c "$CTX" -np 1 -fa on
  -ctk "$KV_TYPE" -ctv "$KV_TYPE"
  -b 2048 -ub "$UB"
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
