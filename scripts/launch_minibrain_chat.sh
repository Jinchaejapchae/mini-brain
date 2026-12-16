#!/usr/bin/env bash
# CWD-independent one-click launcher for MiniBrain Rust Local Chat + Zero-API-Key Peer Hub.
set -euo pipefail

# Hydrate PATH for macOS Finder double-click launches (which do not source ~/.zshrc).
for extra_dir in \
  "${HOME}/.cargo/bin" \
  "${HOME}/.local/bin" \
  "${HOME}/.antigravity/bin" \
  "/opt/homebrew/bin" \
  "/opt/homebrew/sbin" \
  "/usr/local/bin"; do
  if [[ -d "${extra_dir}" && ":${PATH}:" != *":${extra_dir}:"* ]]; then
    export PATH="${extra_dir}:${PATH}"
  fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export MINIBRAIN_REPO_DIR="${REPO_DIR}"
RUST_BIN="${REPO_DIR}/rust/target/release/minibrain-rs"
PORT="${MINIBRAIN_PORT:-8787}"
PEERS_JSON="${MINIBRAIN_PEERS:-${REPO_DIR}/minibrain.peers.json}"
MODEL="${1:-}"
URL="http://127.0.0.1:${PORT}/"

open_browser() {
  if command -v open >/dev/null 2>&1; then
    open "${URL}" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${URL}" >/dev/null 2>&1 || true
  fi
}

# If MiniBrain is already running on this port, simply open the browser tab cleanly.
if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[MiniBrain] Server already running at ${URL} — opening browser."
  open_browser
  exit 0
fi

if [[ ! -x "${RUST_BIN}" ]]; then
  echo "[MiniBrain] Building release Rust runtime (first run only)..."
  bash "${REPO_DIR}/scripts/build_rust.sh" release
fi

if [[ -z "${MODEL}" ]]; then
  for preferred in \
    "${REPO_DIR}/runs/mid_ko_chat_q8.gguf" \
    "${REPO_DIR}/runs/mid_ko_chat_q4.gguf" \
    "${REPO_DIR}/runs/mid_ko/minibrain-mid-ko-q8_0.gguf" \
    "${REPO_DIR}/runs/mid_ko/minibrain-mid-ko-q4_0.gguf" \
    "${REPO_DIR}/runs/low_ko_chat_q4.gguf" \
    "${REPO_DIR}/runs/low_ko_sft_q4.gguf"; do
    if [[ -f "${preferred}" ]]; then
      MODEL="${preferred}"
      break
    fi
  done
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

if [[ ! -f "${PEERS_JSON}" ]]; then
  echo "[MiniBrain] Detecting local agent peers -> ${PEERS_JSON}"
  "${RUST_BIN}" peers init --out "${PEERS_JSON}" >/dev/null
fi

VAULT_DIR="${MINIBRAIN_VAULT:-}"
if [[ -z "${VAULT_DIR}" ]]; then
  for candidate in "${REPO_DIR}/vault" "${HOME}/vault"; do
    if [[ -d "${candidate}" ]]; then
      VAULT_DIR="${candidate}"
      break
    fi
  done
fi
VAULT_ARGS=()
if [[ -n "${VAULT_DIR}" && -d "${VAULT_DIR}" ]]; then
  VAULT_ARGS=(--vault "${VAULT_DIR}")
fi

BOARD_FILE="${MINIBRAIN_BOARD-${REPO_DIR}/minibrain.board.json}"
BOARD_ARGS=()
if [[ -n "${BOARD_FILE}" ]]; then
  BOARD_ARGS=(--board "${BOARD_FILE}")
fi

echo "[MiniBrain] Starting hub on ${URL}"
echo "[MiniBrain] Model: ${MODEL}"
echo "[MiniBrain] Peers: ${PEERS_JSON}"
if [[ ${#VAULT_ARGS[@]} -gt 0 ]]; then
  echo "[MiniBrain] Vault: ${VAULT_DIR}"
fi
if [[ ${#BOARD_ARGS[@]} -gt 0 ]]; then
  echo "[MiniBrain] Board: ${BOARD_FILE}"
fi
echo "[MiniBrain] Press Ctrl+C to stop."

(
  for _ in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      open_browser
      break
    fi
    sleep 0.2
  done
) &

DISTILL_FILE="${MINIBRAIN_DISTILL:-${REPO_DIR}/data/distill/collected.jsonl}"
DISTILL_ARGS=(--distill "${DISTILL_FILE}")

SHUTDOWN_ARGS=()
if [[ "${MINIBRAIN_AUTO_SHUTDOWN:-1}" != "0" ]]; then
  SHUTDOWN_ARGS=(--auto-shutdown)
fi

exec "${RUST_BIN}" serve --model "${MODEL}" --peers "${PEERS_JSON}" "${VAULT_ARGS[@]}" "${BOARD_ARGS[@]}" "${DISTILL_ARGS[@]}" "${SHUTDOWN_ARGS[@]}" --host 127.0.0.1 --port "${PORT}"
