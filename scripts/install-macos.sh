#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
CONFIG_DIR="${HOME}/.config/cursor2api"
LOG_DIR="${HOME}/Library/Logs/cursor2api"
PLIST_PATH="${HOME}/Library/LaunchAgents/io.github.joey-tools.cursor2api.plist"
ADDR="${CURSOR2API_ADDR:-127.0.0.1:8788}"
DEFAULT_MODEL="${CURSOR2API_DEFAULT_MODEL:-gemini-4-neon-high}"
INSTALL_LAUNCHD=1

for arg in "$@"; do
  case "$arg" in
    --binary-only) INSTALL_LAUNCHD=0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

mkdir -p "$BIN_DIR" "$CONFIG_DIR" "$LOG_DIR"
chmod 700 "$CONFIG_DIR"

echo "Building cursor2api..."
(cd "$REPO_ROOT" && go build -o "${BIN_DIR}/cursor2api" ./cmd/cursor2api)
chmod 755 "${BIN_DIR}/cursor2api"
echo "Installed binary: ${BIN_DIR}/cursor2api"

TOKEN_FILE="${CONFIG_DIR}/token"
if [[ ! -f "$TOKEN_FILE" ]]; then
  openssl rand -hex 24 > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  echo "Generated local bearer token at: ${TOKEN_FILE}"
fi
TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"

if [[ "$INSTALL_LAUNCHD" -eq 0 ]]; then
  echo "Skipping launchd installation (--binary-only)."
  exit 0
fi

mkdir -p "${HOME}/Library/LaunchAgents"
cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>io.github.joey-tools.cursor2api</string>
  <key>ProgramArguments</key>
  <array>
    <string>${BIN_DIR}/cursor2api</string>
    <string>serve</string>
    <string>--addr</string>
    <string>${ADDR}</string>
    <string>--default-model</string>
    <string>${DEFAULT_MODEL}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>CURSOR2API_TOKEN</key>
    <string>${TOKEN}</string>
    <key>CURSOR2API_CAPABILITIES_FILE</key>
    <string>${CONFIG_DIR}/capabilities.json</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${LOG_DIR}/stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/stderr.log</string>
</dict>
</plist>
EOF
chmod 600 "$PLIST_PATH"

UID_NUM="$(id -u)"
launchctl bootout "gui/${UID_NUM}" "$PLIST_PATH" 2>/dev/null || true
launchctl bootstrap "gui/${UID_NUM}" "$PLIST_PATH"
launchctl kickstart -k "gui/${UID_NUM}/io.github.joey-tools.cursor2api"

sleep 1
curl -fsS "http://${ADDR}/healthz" >/dev/null
echo "cursor2api launchd service is running at http://${ADDR}"
echo "Token file: ${TOKEN_FILE}"
echo "Logs: ${LOG_DIR}/stderr.log"
