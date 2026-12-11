#!/usr/bin/env bash
# CWD-independent Step 3 autoresearch baseline initializer. It needs an external, locked grader script
# (experiment_loop.py) that is NOT shipped here: pass --experiment-loop PATH or set MINIBRAIN_EXPERIMENT_LOOP.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

BACKEND="torch"
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  BACKEND="mlx"
fi
PRESET="nano"
TIME_BUDGET="30"
DATA_DIR="data/starter"
VOCAB_SIZE="1024"
EXP_LOOP="${MINIBRAIN_EXPERIMENT_LOOP:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:-}"; shift 2 ;;
    --preset) PRESET="${2:-}"; shift 2 ;;
    --time-budget) TIME_BUDGET="${2:-}"; shift 2 ;;
    --data-dir) DATA_DIR="${2:-}"; shift 2 ;;
    --vocab-size) VOCAB_SIZE="${2:-}"; shift 2 ;;
    --experiment-loop)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then echo "[오류] --experiment-loop 에는 experiment_loop.py 경로가 필요합니다." >&2; exit 1; fi
      EXP_LOOP="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--backend mlx|torch] [--preset micro|nano|small] [--time-budget 30] [--data-dir data/starter] [--vocab-size 1024] [--experiment-loop PATH]"
      exit 0
      ;;
    *) echo "[오류] 알 수 없는 옵션: $1" >&2; exit 1 ;;
  esac
done

BRANCH="$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" = "main" ] || [ "$BRANCH" = "master" ]; then
  echo "[오류] main/master에서는 실험 루프를 시작하지 않습니다. 먼저 실험 브랜치로 이동하세요:" >&2
  echo "  git -C \"$REPO_DIR\" checkout -b exp/tune-model" >&2
  exit 2
fi

if [ -z "$EXP_LOOP" ]; then
  for cand in \
    "$REPO_DIR/tools/experiment_loop.py"; do
    if [ -f "$cand" ]; then
      EXP_LOOP="$cand"
      break
    fi
  done
fi
if [ -z "$EXP_LOOP" ] || [ ! -f "$EXP_LOOP" ]; then
  echo "[오류] experiment_loop.py를 찾을 수 없습니다. --experiment-loop PATH 또는 환경변수 MINIBRAIN_EXPERIMENT_LOOP로 지정하세요." >&2
  exit 2
fi

PY_BIN="python3"
if [ -x "$REPO_DIR/.venv/bin/python" ]; then
  PY_BIN="$REPO_DIR/.venv/bin/python"
fi

case "$DATA_DIR" in
  /*) ABS_DATA_DIR="$DATA_DIR" ;;
  *) ABS_DATA_DIR="$REPO_DIR/$DATA_DIR" ;;
esac

if [ ! -f "$ABS_DATA_DIR/train.bin" ] || [ ! -f "$ABS_DATA_DIR/val.bin" ]; then
  echo "[준비] 바이너리 토큰 캐시 생성 중: $ABS_DATA_DIR"
  "$PY_BIN" -m minibrain.data_prep --dataset starter --out "$ABS_DATA_DIR" --vocab-size "$VOCAB_SIZE"
fi

if [ "$BACKEND" = "mlx" ]; then
  TARGET_FILE="src/minibrain/model_mlx.py"
  TRAIN_MOD="minibrain.train_mlx"
elif [ "$BACKEND" = "torch" ]; then
  TARGET_FILE="src/minibrain/model_torch.py"
  TRAIN_MOD="minibrain.train_torch"
else
  echo "[오류] 지원하지 않는 백엔드입니다: $BACKEND (mlx 또는 torch)" >&2
  exit 2
fi

CMD="$PY_BIN -m $TRAIN_MOD --data-dir $DATA_DIR --preset $PRESET --time-budget $TIME_BUDGET --samples 0 --seed 42"
GATE_CMD="$PY_BIN -m pytest -q"

"$PY_BIN" "$EXP_LOOP" baseline \
  --repo "$REPO_DIR" \
  --target "$TARGET_FILE" \
  --lock tests/ \
  --lock src/minibrain/bpe.py \
  --lock src/minibrain/data_prep.py \
  --gate-cmd "$GATE_CMD" \
  --cmd "$CMD" \
  --metric-regex "VAL_BPB=([0-9.]+)" \
  --direction lower
