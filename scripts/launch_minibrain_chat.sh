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

SERVE_STAMP="${REPO_DIR}/rust/target/.minibrain-serve-${PORT}.stamp"

# True when the release binary is missing or any Rust source/manifest is newer than it,
# e.g. right after `git pull` brought in a server fix.
rust_bin_is_stale() {
  [[ ! -x "${RUST_BIN}" ]] && return 0
  local newer
  newer="$(find "${REPO_DIR}/rust/src" "${REPO_DIR}/rust/Cargo.toml" "${REPO_DIR}/rust/Cargo.lock" \
    -newer "${RUST_BIN}" -print 2>/dev/null | head -n 1 || true)"
  [[ -n "${newer}" ]]
}

if rust_bin_is_stale; then
  if [[ ! -x "${RUST_BIN}" ]]; then
    echo "[MiniBrain] Building release Rust runtime (first run)..."
    bash "${REPO_DIR}/scripts/build_rust.sh" release
  else
    echo "[MiniBrain] Rust sources changed since the last build — rebuilding release runtime..."
    if ! bash "${REPO_DIR}/scripts/build_rust.sh" release; then
      echo "[MiniBrain] WARNING: rebuild failed; continuing with the previous binary (fixes in the new code are NOT active)." >&2
    fi
  fi
fi

server_is_up() {
  curl -fsS --connect-timeout 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1
}

# A running server must be replaced when the binary was rebuilt after it started
# (stamp written just before `serve`), or, when no stamp exists, when it predates the
# per-launch UI token that blocks cross-site agent runs and vault reads.
running_server_is_outdated() {
  if [[ -f "${SERVE_STAMP}" ]]; then
    [[ "${RUST_BIN}" -nt "${SERVE_STAMP}" ]]
    return
  fi
  local page
  page="$(curl -fsS --connect-timeout 1 --max-time 5 "http://127.0.0.1:${PORT}/" 2>/dev/null || true)"
  # Unknown state (page not readable): leave the server alone.
  [[ -n "${page}" && "${page}" != *'name="minibrain-token"'* ]]
}

if server_is_up; then
  if running_server_is_outdated; then
    echo "[MiniBrain] The running server on port ${PORT} is from an older build — restarting it."
    curl -fsS --connect-timeout 1 -X POST "http://127.0.0.1:${PORT}/v1/shutdown?grace=0" >/dev/null 2>&1 || true
    for _ in $(seq 1 50); do
      server_is_up || break
      sleep 0.2
    done
    if server_is_up; then
      echo "[MiniBrain] WARNING: could not stop the old server (started without --auto-shutdown?)." >&2
      echo "[MiniBrain] Stop it yourself (Ctrl+C in its terminal) and run this launcher again so the new build is used." >&2
      exit 1
    fi
  else
    echo "[MiniBrain] Server already running at ${URL} — opening browser."
    open_browser
    exit 0
  fi
fi

if [[ -z "${MODEL}" ]]; then
  for preferred in \
    "${REPO_DIR}/runs/mid_ko_chat_personal_q8.gguf" \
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

MLX_PORT="${MINIBRAIN_MLX_PORT:-11435}"
if [[ "${MINIBRAIN_AUTO_MLX:-0}" == "1" ]] \
  && [[ -d "${REPO_DIR}/runs/MiniBrain-Qwen3.5-4B-MLX" ]] \
  && ! curl -fsS --connect-timeout 1 "http://127.0.0.1:${MLX_PORT}/v1/models" >/dev/null 2>&1; then
  MLX_LOG="${TMPDIR:-/tmp}/minibrain-mlx.log"
  echo "[MiniBrain] Starting MLX peer on port ${MLX_PORT} (log: ${MLX_LOG})"
  nohup bash "${REPO_DIR}/scripts/serve_mlx_peer.sh" --port "${MLX_PORT}" >"${MLX_LOG}" 2>&1 &
fi

if [[ "${MINIBRAIN_WARMUP:-1}" != "0" ]] && command -v python3 >/dev/null 2>&1 && [[ -f "${PEERS_JSON}" ]]; then
  KEEP_ALIVE="${MINIBRAIN_OLLAMA_KEEP_ALIVE:-30m}"
  (
    eval "$(
      PEERS_JSON="${PEERS_JSON}" KEEP_ALIVE="${KEEP_ALIVE}" python3 - << 'PY' 2>/dev/null || true
import json, os, shlex
with open(os.environ["PEERS_JSON"], encoding="utf-8") as f:
    peers = json.load(f).get("peers", [])
by = {p.get("name"): p for p in peers if p.get("enabled")}
ol = by.get("ollama", {}).get("model", "").strip()
mx = by.get("my-mlx", {}).get("model", "").strip()
if ol:
    print("WARM_OLLAMA=" + shlex.quote(json.dumps({"model": ol, "prompt": "", "keep_alive": os.environ["KEEP_ALIVE"], "stream": False})))
if mx:
    print("WARM_MLX=" + shlex.quote(json.dumps({"model": mx, "messages": [{"role": "user", "content": "."}], "max_tokens": 1, "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}})))
PY
    )"
    if [[ -n "${WARM_OLLAMA:-}" ]] && curl -fsS --connect-timeout 1 "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
      curl -fsS --connect-timeout 1 --max-time 60 -H "Content-Type: application/json" -d "${WARM_OLLAMA}" "http://127.0.0.1:11434/api/generate" >/dev/null 2>&1 &
    fi
    if [[ -n "${WARM_MLX:-}" ]] && curl -fsS --connect-timeout 1 "http://127.0.0.1:${MLX_PORT}/v1/models" >/dev/null 2>&1; then
      curl -fsS --connect-timeout 1 --max-time 60 -H "Content-Type: application/json" -d "${WARM_MLX}" "http://127.0.0.1:${MLX_PORT}/v1/chat/completions" >/dev/null 2>&1 &
    fi
    wait
  ) >/dev/null 2>&1 &
fi

DISTILL_FILE="${MINIBRAIN_DISTILL:-${REPO_DIR}/data/distill/collected.jsonl}"
DISTILL_ARGS=(--distill "${DISTILL_FILE}")

SHUTDOWN_ARGS=()
if [[ "${MINIBRAIN_AUTO_SHUTDOWN:-1}" != "0" ]]; then
  SHUTDOWN_ARGS=(--auto-shutdown)
fi

mkdir -p "$(dirname "${SERVE_STAMP}")"
touch "${SERVE_STAMP}"
exec "${RUST_BIN}" serve --model "${MODEL}" --peers "${PEERS_JSON}" \
  ${VAULT_ARGS[@]+"${VAULT_ARGS[@]}"} \
  ${BOARD_ARGS[@]+"${BOARD_ARGS[@]}"} \
  ${DISTILL_ARGS[@]+"${DISTILL_ARGS[@]}"} \
  ${SHUTDOWN_ARGS[@]+"${SHUTDOWN_ARGS[@]}"} \
  --host 127.0.0.1 --port "${PORT}"
