#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
CONTAINER="${CONTAINER:-qwen4-vllm}"
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"
IFACE="${IFACE:-enp1s0f0np0}"
HCA="${HCA:-rocep1s0f0}"
CHECK_RDMA=0
for arg in "$@"; do
    [ "$arg" = "--rdma" ] && CHECK_RDMA=1
done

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

if [ "$CHECK_RDMA" = "1" ]; then
    echo "=== RDMA Transport (3s sample) ==="
    PRIMARY_HCA="${HCA%%,*}"
    C="/sys/class/infiniband/${PRIMARY_HCA}/ports/1/counters/port_xmit_data"
    T="/sys/class/net/${IFACE}/statistics/tx_bytes"
    if [ -r "$C" ] && [ -r "$T" ]; then
        a=$(cat "$C"); t=$(cat "$T"); sleep 3; b=$(cat "$C"); u=$(cat "$T")
        rdma_mb=$(( (b - a) * 4 / 1048576 ))
        tcp_mb=$(( (u - t) / 1048576 ))
        echo "head ($PRIMARY_HCA / $IFACE): RDMA=${rdma_mb}MB TCP=${tcp_mb}MB"
    else
        echo "RDMA counters unavailable ($C)"
    fi
fi
