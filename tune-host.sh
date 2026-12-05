#!/usr/bin/env bash
# tune-host.sh — disable proactive Linux page compaction on DGX Spark (GB10 UMA).
#
#   vm.compaction_proactiveness = 0  (persisted in /etc/sysctl.d/99-dgx-spark-compaction.conf)
#
# WHY: On a DGX Spark the GPU's memory is ordinary system pages. The kernel's
# background page compactor (kcompactd) migrates pages to form contiguous blocks,
# unmapping them from the GPU first — which causes multi-second stalls every ~37 s
# under sustained serving load. Direct compaction on real allocation pressure still
# works; only the proactive background pass is disabled.
#
# Usage:
#   ./tune-host.sh                         # apply on local Spark
#   WORKER_HOST=<worker-ip> ./tune-host.sh # apply on local + worker Spark
#
# Reversible:
#   sudo sysctl -w vm.compaction_proactiveness=20 && sudo rm -f /etc/sysctl.d/99-dgx-spark-compaction.conf
set -euo pipefail

WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"

APPLY_CMD='printf "vm.compaction_proactiveness = 0\n" > /etc/sysctl.d/99-dgx-spark-compaction.conf && sysctl -q vm.compaction_proactiveness=0 && echo "  ✓ $(hostname): vm.compaction_proactiveness=$(cat /proc/sys/vm/compaction_proactiveness) (persisted)"'

tune_local() {
    local now
    now=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "?")
    echo "local ($(hostname)): vm.compaction_proactiveness=${now} (want 0)"
    if [ "$now" = "0" ]; then
        echo "  ✓ already set"
        return 0
    fi
    echo "  Will run: sudo bash -c '$APPLY_CMD'"
    read -rp "  Proceed on $(hostname)? [y/N] " ans
    if [[ "${ans:-N}" =~ ^[Yy]$ ]]; then
        sudo bash -c "$APPLY_CMD"
    else
        echo "  skipped $(hostname)"
    fi
}

tune_worker() {
    local target="$1" now
    now=$(ssh -o BatchMode=yes "$target" "cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo '?'")
    echo "worker ($target): vm.compaction_proactiveness=${now} (want 0)"
    if [ "$now" = "0" ]; then
        echo "  ✓ already set"
        return 0
    fi
    echo "  Will run on $target: sudo bash -c '$APPLY_CMD'"
    read -rp "  Proceed on $target? [y/N] " ans
    if [[ "${ans:-N}" =~ ^[Yy]$ ]]; then
        ssh -t "$target" "sudo bash -c $(printf '%q' "$APPLY_CMD")"
    else
        echo "  skipped $target"
    fi
}

tune_local
if [ -n "$WORKER_HOST" ]; then
    echo
    tune_worker "$WORKER_TARGET"
fi
