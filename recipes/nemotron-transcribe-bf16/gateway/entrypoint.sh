#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/m}"
MODEL_NAME="${MODEL_NAME:-transkription}"
CONTEXT="${CONTEXT:-65536}"
PARALLEL="${PARALLEL:-4}"
RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-4}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-2}"

TF_ARGS=(
  serve "$MODEL_DIR"
  --host 127.0.0.1
  --port 8199
  --name "$MODEL_NAME"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --prompt-cache-gib "$PROMPT_CACHE_GIB"
)

if [[ -n "${KEEP_WARM:-}" ]]; then
  TF_ARGS+=(--keep-warm "$KEEP_WARM")
fi

export TENSORFOLD_MEMORY_RESERVE_GIB="$RESERVE_GIB"

tensorfold-native "${TF_ARGS[@]}" &
TF_PID=$!

cleanup() {
  if kill -0 "$TF_PID" 2>/dev/null; then
    kill -TERM "$TF_PID" 2>/dev/null || true
    wait "$TF_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 900); do
  if ! kill -0 "$TF_PID" 2>/dev/null; then
    echo "[entrypoint] tensorfold-native exited unexpectedly" >&2
    exit 1
  fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8199/health', timeout=2).read()" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

exec python3 /app/gateway.py
