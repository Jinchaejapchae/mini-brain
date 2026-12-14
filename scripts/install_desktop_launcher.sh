#!/usr/bin/env bash
# 1-step Desktop launcher installer for MiniBrain Rust Local Chat.
# On macOS, installs a native zero-terminal "MiniBrain Chat.app" bundle by default.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" == "Darwin" ]]; then
  DEST="${HOME}/Desktop/MiniBrain Chat.app"
else
  DEST="${HOME}/Desktop/MiniBrain Chat.command"
fi
VAULT_DIR="${MINIBRAIN_VAULT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)
      DEST="${2:-}"
      shift 2
      ;;
    --vault)
      VAULT_DIR="${2:-}"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

VAULT_EXPORT=""
if [[ -n "${VAULT_DIR}" ]]; then
  VAULT_EXPORT="export MINIBRAIN_VAULT=\"${VAULT_DIR}\""
fi

chmod +x "${REPO_DIR}/scripts/launch_minibrain_chat.sh"
mkdir -p "$(dirname "${DEST}")"

if [[ "${DEST}" == *.app ]]; then
  APP_MACOS="${DEST}/Contents/MacOS"
  mkdir -p "${APP_MACOS}"
  cat > "${DEST}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>MiniBrainChat</string>
  <key>CFBundleIdentifier</key>
  <string>dev.minibrain.chat</string>
  <key>CFBundleName</key>
  <string>MiniBrain Chat</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>LSUIElement</key>
  <true/>
</dict>
</plist>
PLIST
  cat > "${APP_MACOS}/MiniBrainChat" <<EOF
#!/usr/bin/env bash
set -euo pipefail
${VAULT_EXPORT}
exec bash "${REPO_DIR}/scripts/launch_minibrain_chat.sh" >/tmp/minibrain-chat.log 2>&1
EOF
  chmod +x "${APP_MACOS}/MiniBrainChat"
else
  cat > "${DEST}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
${VAULT_EXPORT}
exec bash "${REPO_DIR}/scripts/launch_minibrain_chat.sh" "\$@"
EOF
  chmod +x "${DEST}"
fi

echo "INSTALLED_LAUNCHER=${DEST}"
