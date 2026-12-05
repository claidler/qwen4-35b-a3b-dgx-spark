#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${CONTAINER:-qwen4-vllm}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"

pkill -f "[m]emguard.sh" 2>/dev/null || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 && echo "✓ head $CONTAINER stopped" || echo "· head $CONTAINER not running"

if [ -n "$WORKER_HOST" ]; then
    ssh -o BatchMode=yes "$WORKER_TARGET" "pkill -f '[m]emguard.sh' 2>/dev/null || true; docker rm -f '$CONTAINER' >/dev/null 2>&1" \
        && echo "✓ worker $CONTAINER stopped ($WORKER_HOST)" || echo "· worker $CONTAINER not running ($WORKER_HOST)"
fi
