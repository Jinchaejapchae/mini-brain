#!/usr/bin/env bash
# 1-step macOS Desktop launcher installer for MiniBrain Rust Local Chat.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${HOME}/Desktop/MiniBrain Chat.command"

if [[ "${1:-}" == "--dest" && -n "${2:-}" ]]; then
  DEST="$2"
fi

mkdir -p "$(dirname "${DEST}")"
cat > "${DEST}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec bash "${REPO_DIR}/scripts/launch_minibrain_chat.sh" "\$@"
EOF
chmod +x "${DEST}"
chmod +x "${REPO_DIR}/scripts/launch_minibrain_chat.sh"
echo "INSTALLED_LAUNCHER=${DEST}"
