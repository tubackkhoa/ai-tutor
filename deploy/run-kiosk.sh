#!/usr/bin/env bash
set -euo pipefail

url="${DORA_URL:-http://127.0.0.1:8000}"

exec chromium \
  --kiosk \
  --app="${url}" \
  --noerrdialogs \
  --disable-infobars \
  --autoplay-policy=no-user-gesture-required \
  --enable-features=WebRTCPipeWireCapturer \
  --disable-session-crashed-bubble \
  --window-size=1024,600
