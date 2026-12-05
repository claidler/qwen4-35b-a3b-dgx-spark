#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${CONTAINER:-qwen4-vllm}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"

pkill -f "[m]emguard.sh" 2>/dev/null || true
if docker ps -aq --filter "name=^${CONTAINER}$" | grep -q .; then
    docker stop -t 30 "$CONTAINER" >/dev/null 2>&1 || true
    docker rm -f "$CONTAINER" >/dev/null 2>&1 && echo "✓ head $CONTAINER stopped"
else
    echo "· head $CONTAINER not running"
fi

if [ -n "$WORKER_HOST" ]; then
    ssh -o BatchMode=yes "$WORKER_TARGET" "pkill -f '[m]emguard.sh' 2>/dev/null || true; if docker ps -aq --filter 'name=^${CONTAINER}$' | grep -q .; then docker stop -t 30 '$CONTAINER' >/dev/null 2>&1 || true; docker rm -f '$CONTAINER' >/dev/null 2>&1; else exit 1; fi" \
        && echo "✓ worker $CONTAINER stopped ($WORKER_HOST)" || echo "· worker $CONTAINER not running ($WORKER_HOST)"
fi
