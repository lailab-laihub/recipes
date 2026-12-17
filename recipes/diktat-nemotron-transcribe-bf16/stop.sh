#!/usr/bin/env bash
# Hält das Rezept diktat-nemotron-transcribe-bf16 an.
set -euo pipefail
KENNUNG=diktat-nemotron-transcribe-bf16
NAME="lab-$KENNUNG"
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "[$KENNUNG] gestoppt"
