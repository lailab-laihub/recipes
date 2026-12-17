#!/usr/bin/env bash
# Hält den Qwen-Image-2.1-TensorFold-Container an und entfernt ihn. Modelle, Abbild und Cache bleiben erhalten.
#   ./stop.sh            anhalten
#   ./stop.sh --netz     zusätzlich das interne Docker-Netz entfernen
set -euo pipefail
KENNUNG=bild-qwen-image-21-offen-tensorfold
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
