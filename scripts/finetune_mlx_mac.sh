#!/usr/bin/env bash
# CWD-independent M4 MacBook Air (16GB) MLX LoRA SFT + Fuse runner for Qwen3.5-4B
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="mlx-community/Qwen3.5-4B-MLX-4bit"
DATA_DIR="$REPO_ROOT/data/posttrain"
DATA_DIR_SET=0
ITERS=200
BATCH_SIZE=1
NUM_LAYERS=8
ADAPTER_PATH="$REPO_ROOT/runs/mlx_adapters"
FUSED_PATH="$REPO_ROOT/runs/MiniBrain-Qwen3.5-4B-MLX"
VAULT_DIRS=()
MAX_EXAMPLES=500
SYSTEM_PROMPT=""
INSTALL_QWEN_APP=0
FORCE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --data-dir) DATA_DIR="${2:-}"; DATA_DIR_SET=1; shift 2 ;;
    --vault) VAULT_DIRS+=("${2:-}"); shift 2 ;;
    --max-examples) MAX_EXAMPLES="${2:-}"; shift 2 ;;
    --system-prompt) SYSTEM_PROMPT="${2:-}"; shift 2 ;;
    --iters) ITERS="${2:-}"; shift 2 ;;
    --batch-size) BATCH_SIZE="${2:-}"; shift 2 ;;
    --num-layers) NUM_LAYERS="${2:-}"; shift 2 ;;
    --adapter-path) ADAPTER_PATH="${2:-}"; shift 2 ;;
    --fused-path) FUSED_PATH="${2:-}"; shift 2 ;;
    --install-qwen-app) INSTALL_QWEN_APP=1; shift 1 ;;
    --force) FORCE=1; shift 1 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    -h|--help)
      echo "Usage: $0 [--model ID] [--vault DIR ...] [--data-dir DIR] [--max-examples 500] [--iters 200] [--install-qwen-app] [--force] [--dry-run]"
      exit 0
      ;;
    *) echo "[오류] 알 수 없는 옵션: $1" >&2; exit 1 ;;
  esac
done

if [ "${#VAULT_DIRS[@]}" -gt 0 ] && [ "$DATA_DIR_SET" -eq 0 ]; then
  DATA_DIR="$REPO_ROOT/data/my_vault_sft"
fi

PY_BIN="python3"
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python"
fi
if [ -n "${MINIBRAIN_PY_BIN:-}" ]; then
  PY_BIN="$MINIBRAIN_PY_BIN"
fi

case "$DATA_DIR" in
  /*) ABS_DATA_DIR="$DATA_DIR" ;;
  *) ABS_DATA_DIR="$REPO_ROOT/$DATA_DIR" ;;
esac
case "$ADAPTER_PATH" in
  /*) ABS_ADAPTER_PATH="$ADAPTER_PATH" ;;
  *) ABS_ADAPTER_PATH="$REPO_ROOT/$ADAPTER_PATH" ;;
esac
case "$FUSED_PATH" in
  /*) ABS_FUSED_PATH="$FUSED_PATH" ;;
  *) ABS_FUSED_PATH="$REPO_ROOT/$FUSED_PATH" ;;
esac

PREP_ARGS=(-m minibrain.posttrain_data)
if [ "${#VAULT_DIRS[@]}" -gt 0 ]; then
  PREP_ARGS+=(--mode local-md --max-examples "$MAX_EXAMPLES")
  if [ -n "$SYSTEM_PROMPT" ]; then
    PREP_ARGS+=(--system-prompt "$SYSTEM_PROMPT")
  else
    PREP_ARGS+=(--system-prompt compact)
  fi
  for vdir in "${VAULT_DIRS[@]}"; do
    PREP_ARGS+=(--source-dir "$vdir")
  done
  PREP_ARGS+=(--out "$ABS_DATA_DIR")
else
  PREP_ARGS+=(--mode reasoning --out "$ABS_DATA_DIR")
  if [ -n "$SYSTEM_PROMPT" ]; then
    PREP_ARGS+=(--system-prompt "$SYSTEM_PROMPT")
  fi
fi

PREP_CMD="\"$PY_BIN\""
for arg in "${PREP_ARGS[@]}"; do
  PREP_CMD="$PREP_CMD \"$arg\""
done
LORA_CMD="\"$PY_BIN\" -m mlx_lm lora --model \"$MODEL\" --train --data \"$ABS_DATA_DIR\" --iters \"$ITERS\" --batch-size \"$BATCH_SIZE\" --num-layers \"$NUM_LAYERS\" --grad-checkpoint --adapter-path \"$ABS_ADAPTER_PATH\""
FUSE_CMD="\"$PY_BIN\" -m mlx_lm fuse --model \"$MODEL\" --adapter-path \"$ABS_ADAPTER_PATH\" --save-path \"$ABS_FUSED_PATH\""

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN_OK=1"
  echo "MODEL=$MODEL"
  echo "DATA_DIR=$ABS_DATA_DIR"
  echo "PREP_CMD=$PREP_CMD"
  echo "LORA_CMD=$LORA_CMD"
  echo "FUSE_CMD=$FUSE_CMD"
  if [ "$INSTALL_QWEN_APP" -eq 1 ]; then
    echo "INSTALL_DEST=$HOME/qwen4-local-ko/models/mlx-minibrain-qwen3.5-4b"
  fi
  exit 0
fi

if ! "$PY_BIN" -c "import mlx_lm" >/dev/null 2>&1; then
  echo "[오류] mlx-lm이 설치되어 있지 않습니다. M4 맥북에서 아래 명령으로 설치한 뒤 다시 실행하세요:" >&2
  echo "  $PY_BIN -m pip install -U mlx-lm" >&2
  exit 2
fi

HAS_TRAIN=0; HAS_VALID=0
[ -f "$ABS_DATA_DIR/train.jsonl" ] && HAS_TRAIN=1
[ -f "$ABS_DATA_DIR/valid.jsonl" ] && HAS_VALID=1
if [ "$HAS_TRAIN" -ne "$HAS_VALID" ]; then
  echo "[오류] $ABS_DATA_DIR 에 train.jsonl/valid.jsonl 중 하나만 있습니다. 기존 파일을 덮어쓰지 않기 위해 중단합니다. 둘 다 두거나 둘 다 지워 주세요." >&2
  exit 4
fi
if [ "$HAS_TRAIN" -eq 0 ] || { [ "${#VAULT_DIRS[@]}" -gt 0 ] && [ "$FORCE" -eq 1 ]; }; then
  "$PY_BIN" "${PREP_ARGS[@]}"
fi

mkdir -p "$ABS_ADAPTER_PATH"
"$PY_BIN" -m mlx_lm lora \
  --model "$MODEL" \
  --train \
  --data "$ABS_DATA_DIR" \
  --iters "$ITERS" \
  --batch-size "$BATCH_SIZE" \
  --num-layers "$NUM_LAYERS" \
  --grad-checkpoint \
  --adapter-path "$ABS_ADAPTER_PATH"

"$PY_BIN" -m mlx_lm fuse \
  --model "$MODEL" \
  --adapter-path "$ABS_ADAPTER_PATH" \
  --save-path "$ABS_FUSED_PATH"

if [ "$INSTALL_QWEN_APP" -eq 1 ]; then
  DEST_DIR="$HOME/qwen4-local-ko/models/mlx-minibrain-qwen3.5-4b"
  if [ -e "$DEST_DIR" ] && [ "$FORCE" -ne 1 ]; then
    echo "[오류] 대상 모델 폴더가 이미 존재합니다: $DEST_DIR (--force 로 덮어쓰기 가능)" >&2
    exit 3
  fi
  mkdir -p "$(dirname "$DEST_DIR")"
  rm -rf "$DEST_DIR"
  cp -a "$ABS_FUSED_PATH" "$DEST_DIR"
  echo "QWEN_APP_INSTALLED=$DEST_DIR"
fi

echo "MLX_FUSED_READY=$ABS_FUSED_PATH"
echo "SERVE_NEXT=bash \"$REPO_ROOT/scripts/serve_mlx_peer.sh\" --model \"$ABS_FUSED_PATH\""
