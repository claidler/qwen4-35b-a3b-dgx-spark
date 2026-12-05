#!/usr/bin/env bash
# GB10 unified-memory freeze guard for DGX Spark.
# Drops Linux page cache when MemFree < 6 GiB and kills the vLLM container if
# MemAvailable < 10 GiB (GB10 freezes instead of OOM-killing).
set -euo pipefail

CONTAINER="${CONTAINER:-qwen4-vllm}"
LOG_FILE="${LOG_FILE:-/tmp/qwen4-memguard.log}"
LOW_FREE_KB="${LOW_FREE_KB:-6291456}"       # 6 GiB
KILL_AVAIL_KB="${KILL_AVAIL_KB:-10485760}"  # 10 GiB
INTERVAL="${INTERVAL:-2}"

min_free=999999999999
min_avail=999999999999
last_drop=0

while true; do
    read -r mem_free mem_avail < <(awk '
        /^MemFree:/      { f = $2 }
        /^MemAvailable:/ { a = $2 }
        END              { print f+0, a+0 }
    ' /proc/meminfo)

    (( mem_free  < min_free  )) && min_free=$mem_free
    (( mem_avail < min_avail )) && min_avail=$mem_avail

    now=$(date +%s)
    if (( mem_free < LOW_FREE_KB && now - last_drop >= 10 )); then
        last_drop=$now
        sync
        echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
        printf '%s [memguard] dropped caches: MemFree=%dMiB MemAvail=%dMiB\n' \
            "$(date -Is)" "$((mem_free/1024))" "$((mem_avail/1024))" >> "$LOG_FILE"
    fi

    if (( mem_avail < KILL_AVAIL_KB )); then
        printf '%s [memguard] EMERGENCY KILL %s: MemAvail=%dMiB < %dMiB\n' \
            "$(date -Is)" "$CONTAINER" "$((mem_avail/1024))" "$((KILL_AVAIL_KB/1024))" >> "$LOG_FILE"
        docker kill "$CONTAINER" >/dev/null 2>&1 || true
        exit 0
    fi

    printf 'min_free_mib=%d min_avail_mib=%d last_free_mib=%d last_avail_mib=%d\n' \
        "$((min_free/1024))" "$((min_avail/1024))" "$((mem_free/1024))" "$((mem_avail/1024))" \
        > "${LOG_FILE}.low"
    sleep "$INTERVAL"
done
