#!/usr/bin/env bash
# Hält den OvisOCR3 (TensorFold BF16 Lossless + TC-Vision) Container an und entfernt ihn. Modell, Abbild und Cache bleiben erhalten.
set -euo pipefail
KENNUNG=chat-ovis-ocr-3
NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }

command -v docker >/dev/null || { echo "[$KENNUNG] FEHLER: docker fehlt" >&2; exit 1; }
if docker inspect "$NAME" >/dev/null 2>&1; then
  docker stop -t 30 "$NAME" >/dev/null 2>&1 || true
  docker rm -f "$NAME" >/dev/null
  log "$NAME angehalten"
else
  log "$NAME läuft nicht"
fi
if [[ "${1:-}" == --netz ]] && docker network inspect "$NETZ" >/dev/null 2>&1; then
  docker network rm "$NETZ" >/dev/null
  log "Netz $NETZ entfernt"
fi
