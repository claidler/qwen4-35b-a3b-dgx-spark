#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
CONTAINER="${CONTAINER:-qwen4-vllm}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"

echo "=== Containers ($(hostname)) ==="
docker ps --filter "name=${CONTAINER}" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"

if [ -n "$WORKER_HOST" ]; then
    echo "=== Containers ($WORKER_HOST) ==="
    ssh -o BatchMode=yes "$WORKER_TARGET" \
        "docker ps --filter 'name=${CONTAINER}' --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'"
fi

echo "=== Health ==="
if resp=$(curl -sf --max-time 3 "http://127.0.0.1:${PORT}/v1/models"); then
    echo "✓ http://127.0.0.1:${PORT}/v1/models -> $resp"
else
    echo "✗ http://127.0.0.1:${PORT}/v1/models not ready"
fi

echo "=== Memory ==="
echo -n "head:   "; free -h | awk '/^Mem:/{print "used="$3" free="$4" avail="$7}'
if [ -n "$WORKER_HOST" ]; then
    echo -n "worker: "; ssh -o BatchMode=yes "$WORKER_TARGET" "free -h | awk '/^Mem:/{print \"used=\"\$3\" free=\"\$4\" avail=\"\$7}'"
fi
