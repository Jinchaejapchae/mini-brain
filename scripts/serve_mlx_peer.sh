#!/usr/bin/env bash
# CWD-independent loopback OpenAI-compatible MLX peer server for MiniBrain (@my-mlx).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="$REPO_ROOT/runs/MiniBrain-Qwen3.5-4B-MLX"
HOST="127.0.0.1"
PORT="${MINIBRAIN_MLX_PORT:-11435}"
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --host) HOST="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    -h|--help)
      echo "Usage: $0 [--model PATH_OR_HF_ID] [--host 127.0.0.1] [--port 11435] [--dry-run]"
      exit 0
      ;;
    *) echo "[오류] 알 수 없는 옵션: $1" >&2; exit 1 ;;
  esac
done

PY_BIN="python3"
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python"
fi
if [ -n "${MINIBRAIN_PY_BIN:-}" ]; then
  PY_BIN="$MINIBRAIN_PY_BIN"
fi

# Resolve relative local model paths against REPO_ROOT if they look like local paths
case "$MODEL" in
  /*|./*|../*)
    if [[ "$MODEL" != /* ]]; then
      MODEL="$REPO_ROOT/$MODEL"
    fi
    ;;
  *)
    if [ -e "$REPO_ROOT/$MODEL" ]; then
      MODEL="$REPO_ROOT/$MODEL"
    fi
    ;;
esac

SERVE_CMD="\"$PY_BIN\" -m mlx_lm.server --model \"$MODEL\" --host \"$HOST\" --port \"$PORT\""

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN_OK=1"
  echo "MODEL=$MODEL"
  echo "URL=http://$HOST:$PORT/v1/chat/completions"
  echo "SERVE_CMD=$SERVE_CMD"
  exit 0
fi

if ! "$PY_BIN" -c "import mlx_lm" >/dev/null 2>&1; then
  echo "[오류] mlx-lm이 설치되어 있지 않습니다. 아래 명령으로 설치한 뒤 다시 실행하세요:" >&2
  echo "  $PY_BIN -m pip install -U mlx-lm" >&2
  exit 2
fi

if [[ "$MODEL" == /* ]] && [ ! -d "$MODEL" ]; then
  echo "[오류] 파인튜닝된 MLX 모델 폴더를 찾을 수 없습니다: $MODEL" >&2
  echo "먼저 아래 명령으로 볼트 파인튜닝을 실행하세요:" >&2
  echo "  bash \"$REPO_ROOT/scripts/finetune_mlx_mac.sh\" --vault ~/vault" >&2
  exit 3
fi

echo "[MiniBrain MLX Peer] Serving $MODEL on http://$HOST:$PORT/v1/chat/completions"
echo "[MiniBrain MLX Peer] After startup, run in another terminal to auto-register @my-mlx:"
echo "  \"$REPO_ROOT/rust/target/release/minibrain-rs\" peers init --out \"$REPO_ROOT/minibrain.peers.json\" --force"

exec "$PY_BIN" -m mlx_lm.server --model "$MODEL" --host "$HOST" --port "$PORT"
