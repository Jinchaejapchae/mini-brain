#!/usr/bin/env bash
# CWD-independent one-click launcher for MiniBrain Rust Local Chat (web UI + OpenAI API).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUST_BIN="${REPO_DIR}/rust/target/release/minibrain-rs"
PORT="${MINIBRAIN_PORT:-8787}"
MODEL="${1:-}"

if [[ ! -x "${RUST_BIN}" ]]; then
  echo "[MiniBrain] Building release Rust runtime (first run only)..."
  bash "${REPO_DIR}/scripts/build_rust.sh" release
fi

if [[ -z "${MODEL}" ]]; then
  if compgen -G "${REPO_DIR}/runs/*.gguf" >/dev/null; then
    MODEL="$(ls -t "${REPO_DIR}"/runs/*.gguf | head -n 1)"
  fi
fi

if [[ -z "${MODEL}" || ! -f "${MODEL}" ]]; then
  echo "[MiniBrain] No .gguf model found in ${REPO_DIR}/runs/."
  echo "Create one with:"
  echo "  python -m minibrain.data_prep --dataset starter --out data/starter_gpt2 --vocab-size 1024 --pretok gpt2"
  echo "  python -m minibrain.train_torch --tier low --data-dir data/starter_gpt2 --steps 100 --save runs/low_gpt2.pt"
  echo "  python -m minibrain.gguf_export --load runs/low_gpt2.pt --out runs/low_gpt2_q4.gguf --quant q4_0 --force"
  echo "Or pass a GGUF path directly: bash scripts/launch_minibrain_chat.sh /path/to/model.gguf"
  exit 1
fi

URL="http://127.0.0.1:${PORT}/"
echo "[MiniBrain] Starting server on ${URL} with model: ${MODEL}"
echo "[MiniBrain] Press Ctrl+C to stop."

(
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      if command -v open >/dev/null 2>&1; then
        open "${URL}" >/dev/null 2>&1 || true
      elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "${URL}" >/dev/null 2>&1 || true
      fi
      break
    fi
    sleep 0.2
  done
) &

exec "${RUST_BIN}" serve --model "${MODEL}" --host 127.0.0.1 --port "${PORT}"
