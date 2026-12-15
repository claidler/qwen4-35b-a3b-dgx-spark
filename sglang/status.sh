#!/usr/bin/env bash
set -euo pipefail
CONTAINER="${CONTAINER:-qwen4-sglang}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"

echo "=== Containers ($(hostname)) ==="
docker ps --filter "name=^${CONTAINER}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
if [ -n "$WORKER_HOST" ]; then
    echo "=== Containers ($WORKER_TARGET) ==="
    ssh -o BatchMode=yes "$WORKER_TARGET" "docker ps --filter 'name=^${CONTAINER}$' --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'"
fi
echo "=== Health ==="
AUTH_HDR=()
[ -n "$API_KEY" ] && AUTH_HDR=(-H "Authorization: Bearer $API_KEY")
if curl -sf --max-time 3 "${AUTH_HDR[@]}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "✓ http://127.0.0.1:${PORT}/v1/models ready"
else
    echo "✗ http://127.0.0.1:${PORT}/v1/models not ready"
fi
echo "=== Memory ==="
free -h | awk '/^Mem:/{printf "head:   used=%s free=%s avail=%s\n", $3, $4, $7}'
if [ -n "$WORKER_HOST" ]; then
    ssh -o BatchMode=yes "$WORKER_TARGET" "free -h | awk '/^Mem:/{printf \"worker: used=%s free=%s avail=%s\n\", \$3, \$4, \$7}'"
fi
