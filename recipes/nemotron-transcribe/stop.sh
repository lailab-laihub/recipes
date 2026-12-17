#!/usr/bin/env bash
# Hält das Rezept diktat-nemotron-transcribe an.
set -euo pipefail
KENNUNG=diktat-nemotron-transcribe
NAME="lab-$KENNUNG"
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "[$KENNUNG] gestoppt"
