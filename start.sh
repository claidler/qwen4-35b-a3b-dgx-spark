#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on 2x NVIDIA DGX Spark (TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2)
# or 1x NVIDIA DGX Spark (TP=1 via --single).
#
# Serves official Qwen/Qwen4-35B-A3B-FP8 by default, with --abliterated for
# slugger2333/Qwen4-35B-A3B-FP8-Abliterated.
#
# Quick start:
#   WORKER_HOST=<worker-ip> ./start.sh                 # 2x Spark TP=2, official FP8, dflash2-4bit (~235 tok/s c=1)
#   WORKER_HOST=<worker-ip> ./start.sh --abliterated   # 2x Spark TP=2, abliterated FP8, dflash2-4bit
#   WORKER_HOST=<worker-ip> ./start.sh --lossless      # 2x Spark TP=2, 100% untouched FP8 weights + DFlash2 (~134 tok/s)
#   ./start.sh --single                                  # 1x Spark TP=1 (disk-offloaded Engram, 262K ctx)
#
# Flags:
#   --official               Default: Qwen/Qwen4-35B-A3B-FP8 ($HOME/models/Qwen4-35B-A3B-FP8)
#   --abliterated            Alternative: slugger2333/Qwen4-35B-A3B-FP8-Abliterated (alias: --uncensored)
#   --profile <name>         Quantization profile: dflash2-4bit (default) | dflash2-fp8exp | dflash2-lossless
#   --4bit                   Shorthand for --profile dflash2-4bit
#   --fp8exp                 Shorthand for --profile dflash2-fp8exp
#   --lossless               Shorthand for --profile dflash2-lossless
#   --nvfp4-kv               Default: SM121 JIT-compiled FlashInfer NVFP4 KV cache (KV_DTYPE=nvfp4, BLOCK_SIZE=1344)
#   --fp8-kv                 Fallback: FP8 KV cache (KV_DTYPE=fp8, BLOCK_SIZE=2304)
#   --single                 Force single-Spark TP=1 mode even if WORKER_HOST is set
#
# Profiles:
#   dflash2-4bit     (default) NVFP4 trunk & shared_expert + MXFP4 Marlin routed experts + FP8 lm_head + DFlash2 (dynamic k=5->3->2)
#   dflash2-fp8exp   NVFP4 trunk & shared_expert + native FP8 experts (Humming) + FP8 lm_head + DFlash2 (dynamic k=5->3->2)
#   dflash2-lossless 100% untouched FP8 target weights (Humming) + DFlash2 (dynamic k=5->3->2, NVFP4 drafter head copy)
#
# Environment overrides:
#   WORKER_HOST=             SSH host/IP of 2nd DGX Spark (enables TP=2 mode)
#   WORKER_USER=             SSH user on worker Spark (defaults to SSH config / current user)
#   WORKER_DIR=              Remote dir for synced overlays/memguard (default: $WORKER_HOME/qwen4-35b-a3b-dgx-spark)
#   HEAD_IC=                 Head ConnectX-7 RoCE IPv4 (auto-detected from IFACE if unset)
#   WORKER_IC=               Worker ConnectX-7 RoCE IPv4 (auto-detected from IFACE on worker if unset)
#   IFACE=enp1s0f0np0        ConnectX-7 RoCE network interface
#   HCA=rocep1s0f0,roceP2p1s0f0  Dual-rail InfiniBand/RoCE HCA list
#   MODEL_DIR=               Override local model directory (same relative path under $HOME on worker)
#   DFLASH_DIR=              Override local DFlash2 drafter directory (default: $HOME/models/Qwen4-35B-A3B-Dflash2)
#   SERVED=qwen-4            OpenAI API served model name
#   IMAGE=vllm/vllm-openai:qwen4
#   PORT=8000  HOST_IP=0.0.0.0  MASTER_PORT=25000
#   GPU_UTIL=0.65 (TP=2) / 0.62 (TP=1)
#   MAX_LEN=1048576 (TP=2) / 262144 (TP=1)
#   MAX_SEQS=32 (TP=2) / 8 (TP=1)
#   SPEC_JSON=               Override full --speculative-config JSON (default: dynamic k=5->3->2 by batch size)
#   MAX_BATCHED=16384  KV_DTYPE=nvfp4 (or fp8 via --fp8-kv)  INDEXER_KV_DTYPE=fp8
#   BLOCK_SIZE=1344 (nvfp4) / 2304 (fp8)  ENGRAM_MODE=gpu (TP=2) / disk (TP=1)
#   SKINNY_GEMM=1  DFLASH_SKINNY=1  HC_FUSED_UP=1 (HC_SMALL_M_MAX=8, HC_TRITON_MIN_M=128)
#   DFLASH_DRAFT_HEAD=auto (nvfp4 on lossless, off on 4bit/fp8exp)  ROCE_ALLREDUCE=1  WARMUP=1
#   CPUSET=5-9,15-19  RESTART=unless-stopped
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PROFILE="${PROFILE:-dflash2-4bit}"
PORT="${PORT:-8000}"
HOST_IP="${HOST_IP:-0.0.0.0}"
MASTER_PORT="${MASTER_PORT:-25000}"
MODEL_VARIANT="official"
MODEL_SUBDIR="Qwen4-35B-A3B-FP8"
MODEL_DIR_OVERRIDE="${MODEL_DIR:-}"
DFLASH_SUBDIR="${DFLASH_SUBDIR:-Qwen4-35B-A3B-Dflash2}"
DFLASH_DIR_OVERRIDE="${DFLASH_DIR:-}"
OVERLAY_DIR="${OVERLAY_DIR:-$DIR/overlay}"
SERVED="${SERVED:-qwen-4}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
CONTAINER="${CONTAINER:-qwen4-vllm}"
CACHE_REL="${CACHE_REL:-.cache/qwen4-vllm}"
CACHE_DIR="${CACHE_DIR:-$HOME/$CACHE_REL}"
MAX_BATCHED="${MAX_BATCHED:-16384}"
KV_DTYPE="${KV_DTYPE:-nvfp4}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
BLOCK_SIZE_OVERRIDE="${BLOCK_SIZE:-}"
SKINNY_GEMM="${SKINNY_GEMM:-1}"
DFLASH_SKINNY="${DFLASH_SKINNY:-1}"
HC_FUSED_UP="${HC_FUSED_UP:-1}"
HC_SMALL_M_MAX="${HC_SMALL_M_MAX:-8}"
HC_TRITON_MIN_M="${HC_TRITON_MIN_M:-128}"
DFLASH_DRAFT_HEAD="${DFLASH_DRAFT_HEAD:-auto}"
ROCE_ALLREDUCE="${ROCE_ALLREDUCE:-1}"
WARMUP="${WARMUP:-1}"
CPUSET="${CPUSET:-5-9,15-19}"
RESTART="${RESTART:-unless-stopped}"
LOG_DIR="${LOG_DIR:-$DIR/logs}"
MOE_BACKEND_OVERRIDE="${MOE_BACKEND:-}"

WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_DIR_OVERRIDE="${WORKER_DIR:-}"
HEAD_IC="${HEAD_IC:-}"
WORKER_IC="${WORKER_IC:-}"
IFACE="${IFACE:-enp1s0f0np0}"
HCA="${HCA:-rocep1s0f0,roceP2p1s0f0}"
FORCE_SINGLE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --official)
            MODEL_VARIANT="official"
            MODEL_SUBDIR="Qwen4-35B-A3B-FP8"
            ;;
        --abliterated|--uncensored)
            MODEL_VARIANT="abliterated"
            MODEL_SUBDIR="slugger2333-Qwen4-35B-A3B-FP8-Abliterated"
            ;;
        --profile)
            shift
            [ $# -gt 0 ] || { echo "ERROR: --profile requires an argument" >&2; exit 2; }
            PROFILE="$1"
            ;;
        --profile=*)
            PROFILE="${1#*=}"
            ;;
        --4bit)
            PROFILE="dflash2-4bit"
            ;;
        --fp8exp)
            PROFILE="dflash2-fp8exp"
            ;;
        --lossless)
            PROFILE="dflash2-lossless"
            ;;
        --nvfp4-kv)
            KV_DTYPE="nvfp4"
            ;;
        --fp8-kv)
            KV_DTYPE="fp8"
            ;;
        --single)
            FORCE_SINGLE=1
            ;;
        -h|--help)
            sed -n '2,47p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

TP2=0
if [ "$FORCE_SINGLE" = "0" ] && [ -n "$WORKER_HOST" ]; then
    TP2=1
fi

if [ "$TP2" = "1" ]; then
    GPU_UTIL="${GPU_UTIL:-0.65}"
    MAX_LEN="${MAX_LEN:-1048576}"
    MAX_SEQS="${MAX_SEQS:-32}"
    ENGRAM_MODE="${ENGRAM_MODE:-gpu}"
else
    GPU_UTIL="${GPU_UTIL:-0.62}"
    MAX_LEN="${MAX_LEN:-262144}"
    MAX_SEQS="${MAX_SEQS:-8}"
    ENGRAM_MODE="${ENGRAM_MODE:-disk}"
fi

if [ -n "$BLOCK_SIZE_OVERRIDE" ]; then
    BLOCK_SIZE="$BLOCK_SIZE_OVERRIDE"
elif [ "$KV_DTYPE" = "nvfp4" ]; then
    BLOCK_SIZE=1344
else
    BLOCK_SIZE=2304
fi

MODEL_DIR="${MODEL_DIR_OVERRIDE:-$HOME/models/$MODEL_SUBDIR}"
DFLASH_DIR="${DFLASH_DIR_OVERRIDE:-$HOME/models/$DFLASH_SUBDIR}"

if [ -z "${SPEC_JSON:-}" ]; then
    SPEC_JSON='{"method":"dflash","model":"/models/dflash2","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,2,5],[3,6,3],[7,32,2]],"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic"}'
fi
case "$PROFILE" in
    dflash2-4bit)
        MOE_BACKEND="${MOE_BACKEND_OVERRIDE:-auto}"
        QUANT_CONFIG='{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.indexer\\.index_qk_proj$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.experts.*":{"weight":"mxfp4","activation":null},"re:.*lm_head$":"fp8_per_channel"}}'
        [ "$DFLASH_DRAFT_HEAD" = "auto" ] && DFLASH_DRAFT_HEAD=""
        ;;
    dflash2-fp8exp)
        MOE_BACKEND="${MOE_BACKEND_OVERRIDE:-humming}"
        QUANT_CONFIG='{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.indexer\\.index_qk_proj$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*lm_head$":"fp8_per_channel"}}'
        [ "$DFLASH_DRAFT_HEAD" = "auto" ] && DFLASH_DRAFT_HEAD=""
        ;;
    dflash2-lossless)
        MOE_BACKEND="${MOE_BACKEND_OVERRIDE:-humming}"
        QUANT_CONFIG=""
        [ "$DFLASH_DRAFT_HEAD" = "auto" ] && DFLASH_DRAFT_HEAD="nvfp4"
        ;;
    *)
        echo "ERROR: unknown PROFILE='$PROFILE' (use dflash2-4bit | dflash2-fp8exp | dflash2-lossless)" >&2
        exit 1
        ;;
esac
[ "$DFLASH_DRAFT_HEAD" = "off" ] && DFLASH_DRAFT_HEAD=""

# Verify local overlays and model directories before stopping anything
(cd "$OVERLAY_DIR" && sha256sum -c SHA256SUMS >/dev/null) || {
    echo "ERROR: overlay SHA-256 check failed in $OVERLAY_DIR" >&2
    exit 1
}
if [ ! -f "$MODEL_DIR/config.json" ]; then
    echo "ERROR: target model missing in $MODEL_DIR" >&2
    if [ "$MODEL_VARIANT" = "abliterated" ]; then
        echo "Run: ./download.sh --abliterated" >&2
    else
        echo "Run: ./download.sh" >&2
    fi
    exit 1
fi
if [ ! -f "$DFLASH_DIR/model.safetensors" ]; then
    echo "ERROR: DFlash2 drafter missing in $DFLASH_DIR (run ./download.sh first)" >&2
    exit 1
fi
if [ -n "$(find "$MODEL_DIR/.cache" "$DFLASH_DIR/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
    echo "ERROR: incomplete Hugging Face download shards detected in $MODEL_DIR or $DFLASH_DIR — rerun ./download.sh" >&2
    exit 1
fi

SP="/usr/local/lib/python3.14/dist-packages"
VL="$SP/vllm"
FI="$SP/flashinfer"

# Check Linux proactive page compaction (causes 4-5s stalls on GB10 UMA if != 0)
check_compaction() {
    local worker_target="${1:-}" cp_head cp_worker
    cp_head=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "?")
    if [ "$cp_head" != "0" ]; then
        echo "⚠ head: vm.compaction_proactiveness=$cp_head (want 0; prevents periodic 4-5s UMA stalls) — run ./tune-host.sh"
    fi
    if [ -n "$worker_target" ]; then
        cp_worker=$(ssh -o BatchMode=yes "$worker_target" "cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo '?'")
        if [ "$cp_worker" != "0" ]; then
            echo "⚠ worker: vm.compaction_proactiveness=$cp_worker (want 0) — run WORKER_HOST=$WORKER_HOST ./tune-host.sh"
        fi
    fi
}

# Rootless shard page-cache eviction (POSIX_FADV_DONTNEED via dd — no sudo needed).
# Keeps safetensors out of Linux page cache so GB10's GPU driver has MemFree for KV allocation.
evict_shards_local() {
    find "$(readlink -f "$MODEL_DIR")" "$(readlink -f "$DFLASH_DIR")" \
        -type f -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true
}

evict_shards_worker() {
    local target="$1" mdir="$2" ddir="$3"
    ssh -o BatchMode=yes "$target" \
        "find \"\$(readlink -f '$mdir')\" \"\$(readlink -f '$ddir')\" -type f -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \\; 2>/dev/null || true" \
        2>/dev/null || true
}

# Helper: wait for UMA memory reclaim (>= 95 GiB available)
reclaim_uma() {
    local worker_target="${1:-}"
    local i hm wm
    evict_shards_local
    for i in $(seq 1 15); do
        sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
        hm=$(free -g | awk '/^Mem:/{print $7}')
        if [ -n "$worker_target" ]; then
            ssh -o BatchMode=yes "$worker_target" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true"
            wm=$(ssh -o BatchMode=yes "$worker_target" "free -g | awk '/^Mem:/{print \$7}'")
            if [ "${hm:-0}" -ge 95 ] && [ "${wm:-0}" -ge 95 ]; then
                echo "✓ UMA memory ready: head=${hm}GiB worker=${wm}GiB"
                return 0
            fi
        else
            if [ "${hm:-0}" -ge 95 ]; then
                echo "✓ UMA memory ready: ${hm}GiB available"
                return 0
            fi
        fi
        sleep 2
    done
    echo "· Proceeding with available UMA memory: head=${hm:-?}GiB${worker_target:+ worker=${wm:-?}GiB}"
}

WORKER_TARGET=""
WORKER_MODEL_DIR=""
WORKER_DFLASH_DIR=""

if [ "$TP2" = "0" ]; then
    # ==================== 1x DGX Spark (TP=1) ====================
    mkdir -p "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/vllm" "$LOG_DIR"
    check_compaction ""
    pkill -f "[m]emguard.sh" 2>/dev/null || true
    if docker ps -aq --filter "name=^${CONTAINER}$" | grep -q .; then
        docker stop -t 30 "$CONTAINER" >/dev/null 2>&1 || true
        docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    fi

    reclaim_uma ""

    nohup env CONTAINER="$CONTAINER" LOG_FILE="$LOG_DIR/memguard-prod.log" \
        "$DIR/memguard.sh" >/dev/null 2>&1 </dev/null &

    CMD=(docker run -d --name "$CONTAINER" --restart "$RESTART"
        --gpus all --ipc=host --network host --cap-add SYS_PTRACE
        --ulimit memlock=-1:-1 --ulimit stack=67108864)
    [ -n "$CPUSET" ] && CMD+=(--cpuset-cpus "$CPUSET")
    CMD+=(-v "${MODEL_DIR}:/models/qwen4:ro"
        -v "${DFLASH_DIR}:/models/dflash2:ro"
        -v "${OVERLAY_DIR}/config.py:${VL}/model_executor/models/config.py:ro"
        -v "${OVERLAY_DIR}/model.py:${VL}/models/qwen4_exp/nvidia/model.py:ro"
        -v "${OVERLAY_DIR}/low_latency_gemm.py:${VL}/models/qwen4_exp/nvidia/low_latency_gemm.py:ro"
        -v "${OVERLAY_DIR}/hyperconnection.py:${VL}/models/qwen4_exp/nvidia/hyperconnection.py:ro"
        -v "${OVERLAY_DIR}/qwen3_dflash2.py:${VL}/model_executor/models/qwen3_dflash2.py:ro"
        -v "${OVERLAY_DIR}/dflash_utils.py:${VL}/v1/worker/gpu/spec_decode/dflash/utils.py:ro"
        -v "${OVERLAY_DIR}/cake_jit.py:${FI}/experimental/cake_qsa_nvfp4/cake_jit.py:ro"
        -v "${OVERLAY_DIR}/cake_build.json:${FI}/experimental/cake_qsa_nvfp4/build.json:ro"
        -v "${CACHE_DIR}/triton:/root/.triton"
        -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer"
        -v "${CACHE_DIR}/vllm:/root/.cache/vllm"
        -e HF_HUB_OFFLINE=1
        -e TRANSFORMERS_OFFLINE=1
        -e VLLM_USE_RUST_FRONTEND=1
        -e TORCH_CUDA_ARCH_LIST=12.1a
        -e FLASHINFER_CUDA_ARCH_LIST=12.1a
        -e VLLM_MARLIN_USE_ATOMIC_ADD=1
        -e "QWEN4_SKINNY_GEMM=$SKINNY_GEMM"
        -e "QWEN4_DFLASH_SKINNY=$DFLASH_SKINNY"
        -e "QWEN4_HC_FUSED_UP=$HC_FUSED_UP"
        -e "QWEN4_HC_SMALL_M_MAX=$HC_SMALL_M_MAX"
        -e "QWEN4_HC_TRITON_MIN_M=$HC_TRITON_MIN_M"
        -e "QWEN4_DFLASH_DRAFT_HEAD=$DFLASH_DRAFT_HEAD"
        -e MALLOC_MMAP_THRESHOLD_=65536
        -e MALLOC_TRIM_THRESHOLD_=131072
        "$IMAGE" /models/qwen4
        --served-model-name "$SERVED"
        --host "$HOST_IP" --port "$PORT"
        --tensor-parallel-size 1
        --trust-remote-code
        --enable-prefix-caching
        --enable-prompt-tokens-details
        --max-model-len "$MAX_LEN"
        --max-num-batched-tokens "$MAX_BATCHED"
        --gpu-memory-utilization "$GPU_UTIL"
        --max-num-seqs "$MAX_SEQS"
        --kv-cache-dtype "$KV_DTYPE"
        --block-size "$BLOCK_SIZE"
        --mamba-ssm-cache-dtype bfloat16
        --async-scheduling
        --disable-flashinfer-autotune
        --enable-auto-tool-choice
        --tool-call-parser qwen4
        --reasoning-parser qwen4
        --speculative-config "$SPEC_JSON")
    [ -n "$INDEXER_KV_DTYPE" ] && CMD+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
    [ "$MOE_BACKEND" != "auto" ] && CMD+=(--moe-backend "$MOE_BACKEND")
    [ -n "$QUANT_CONFIG" ] && CMD+=(--quantization-config "$QUANT_CONFIG")
    case "$ENGRAM_MODE" in
        disk) CMD+=(--engram-config '{"disk_offload":true}') ;;
        ram)  ;;
        gpu)  CMD+=(--engram-config '{"cpu_offload":false}') ;;
        *)    echo "ERROR: invalid ENGRAM_MODE='$ENGRAM_MODE' (use disk | ram | gpu)" >&2; exit 2 ;;
    esac

    t0=$(date +%s)
    echo "Launching Qwen4-35B-A3B-FP8 TP=1 (variant=$MODEL_VARIANT, served=$SERVED, profile=$PROFILE) on :$PORT (moe=$MOE_BACKEND kv=$KV_DTYPE block=$BLOCK_SIZE engram=$ENGRAM_MODE max_len=$MAX_LEN)..."
    "${CMD[@]}" >/dev/null
else
    # ==================== 2x DGX Spark (TP=2 RoCEv2) ====================
    WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"
    WORKER_HOME="$(ssh -o BatchMode=yes "$WORKER_TARGET" 'printf %s "$HOME"')"
    WORKER_DIR="${WORKER_DIR_OVERRIDE:-$WORKER_HOME/qwen4-35b-a3b-dgx-spark}"
    WORKER_CACHE_DIR="$WORKER_HOME/$CACHE_REL"
    WORKER_LOG_DIR="$WORKER_DIR/logs"

    # Resolve model & drafter paths on worker (remap local $HOME prefix -> $WORKER_HOME)
    if [ -n "$MODEL_DIR_OVERRIDE" ]; then
        WORKER_MODEL_DIR="${MODEL_DIR_OVERRIDE/#$HOME/$WORKER_HOME}"
    else
        WORKER_MODEL_DIR="$WORKER_HOME/models/$MODEL_SUBDIR"
    fi
    if [ -n "$DFLASH_DIR_OVERRIDE" ]; then
        WORKER_DFLASH_DIR="${DFLASH_DIR_OVERRIDE/#$HOME/$WORKER_HOME}"
    else
        WORKER_DFLASH_DIR="$WORKER_HOME/models/$DFLASH_SUBDIR"
    fi

    # Auto-detect RoCEv2 interconnect IPs from IFACE if not explicitly set
    if [ -z "$HEAD_IC" ]; then
        HEAD_IC="$(ip -4 -o addr show dev "$IFACE" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"
    fi
    if [ -z "$WORKER_IC" ]; then
        WORKER_IC="$(ssh -o BatchMode=yes "$WORKER_TARGET" "ip -4 -o addr show dev '$IFACE' 2>/dev/null | awk '{split(\$4,a,\"/\"); print a[1]; exit}'" || true)"
    fi
    if [ -z "$HEAD_IC" ] || [ -z "$WORKER_IC" ]; then
        echo "ERROR: could not detect ConnectX-7 IPv4 addresses on interface '$IFACE' (head='${HEAD_IC:-missing}', worker='${WORKER_IC:-missing}')." >&2
        echo "Set HEAD_IC, WORKER_IC, and IFACE explicitly, e.g.:" >&2
        echo "  HEAD_IC=10.0.0.1 WORKER_IC=10.0.0.2 WORKER_HOST=10.0.0.2 ./start.sh" >&2
        exit 1
    fi

    # Verify worker model checkpoints exist
    ssh -o BatchMode=yes "$WORKER_TARGET" "[ -f '$WORKER_MODEL_DIR/config.json' ]" || {
        echo "ERROR: target model missing on worker ($WORKER_TARGET:$WORKER_MODEL_DIR)" >&2
        echo "Run: WORKER_HOST=$WORKER_HOST ./download.sh$([ "$MODEL_VARIANT" = "abliterated" ] && echo " --abliterated")" >&2
        exit 1
    }
    ssh -o BatchMode=yes "$WORKER_TARGET" "[ -f '$WORKER_DFLASH_DIR/model.safetensors' ]" || {
        echo "ERROR: DFlash2 drafter missing on worker ($WORKER_TARGET:$WORKER_DFLASH_DIR)" >&2
        echo "Run: WORKER_HOST=$WORKER_HOST ./download.sh --draft-only" >&2
        exit 1
    }
    ssh -o BatchMode=yes "$WORKER_TARGET" "[ -z \"\$(find '$WORKER_MODEL_DIR/.cache' '$WORKER_DFLASH_DIR/.cache' -name '*.incomplete' -print -quit 2>/dev/null)\" ]" || {
        echo "ERROR: incomplete Hugging Face download shards detected on worker ($WORKER_TARGET) — rerun download.sh" >&2
        exit 1
    }

    check_compaction "$WORKER_TARGET"

    # Sync verified overlays and memguard.sh to worker
    ssh -o BatchMode=yes "$WORKER_TARGET" "mkdir -p '$WORKER_DIR/overlay' '$WORKER_LOG_DIR' '$WORKER_CACHE_DIR/triton' '$WORKER_CACHE_DIR/flashinfer' '$WORKER_CACHE_DIR/vllm' '$WORKER_CACHE_DIR/b12x-roce'"
    tar -C "$DIR" -cf - overlay memguard.sh | ssh -o BatchMode=yes "$WORKER_TARGET" \
        "tar -C '$WORKER_DIR' -xf - && chmod +x '$WORKER_DIR/memguard.sh' && cd '$WORKER_DIR/overlay' && sha256sum -c SHA256SUMS >/dev/null"

    mkdir -p "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/vllm" "$CACHE_DIR/b12x-roce" "$LOG_DIR"

    GID_PROBE='hca=$1; ifc=$2; p=/sys/class/infiniband/$hca/ports/1; best=""
for i in $(ls "$p/gids" 2>/dev/null | sort -n); do
  g=$(cat "$p/gids/$i" 2>/dev/null); t=$(cat "$p/gid_attrs/types/$i" 2>/dev/null); n=$(cat "$p/gid_attrs/ndevs/$i" 2>/dev/null)
  case "$g" in 0000:0000:0000:0000:0000:ffff:*) case "$t" in *v2*)
    [ "$n" = "$ifc" ] && { echo "$i"; exit 0; }; [ -z "$best" ] && best=$i;; esac;; esac
done; [ -n "$best" ] && echo "$best"; true'

    # Stop previous Qwen4 containers & memguards gracefully so UMA GPU pages release cleanly
    pkill -f "[m]emguard.sh" 2>/dev/null || true
    if docker ps -aq --filter "name=^${CONTAINER}$" | grep -q .; then
        docker stop -t 30 "$CONTAINER" >/dev/null 2>&1 || true
        docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    fi
    ssh -o BatchMode=yes "$WORKER_TARGET" "pkill -f '[m]emguard.sh' 2>/dev/null || true; if docker ps -aq --filter 'name=^${CONTAINER}$' | grep -q .; then docker stop -t 30 '$CONTAINER' >/dev/null 2>&1 || true; docker rm -f '$CONTAINER' >/dev/null 2>&1 || true; fi"

    evict_shards_worker "$WORKER_TARGET" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR"
    reclaim_uma "$WORKER_TARGET"

    PRIMARY_HCA="${HCA%%,*}"
    HEAD_GID=$(bash -c "$GID_PROBE" _ "$PRIMARY_HCA" "$IFACE" || true)
    WORKER_GID=$(ssh -o BatchMode=yes "$WORKER_TARGET" "bash -c $(printf '%q' "$GID_PROBE") _ '$PRIMARY_HCA' '$IFACE'" || true)
    echo "✓ RoCEv2 dual-rail ($HCA, $HEAD_IC <-> $WORKER_IC): head GID=${HEAD_GID:-auto}, worker GID=${WORKER_GID:-auto}"

    # Start GB10 unified-memory freeze guard on both boxes
    nohup env CONTAINER="$CONTAINER" LOG_FILE="$LOG_DIR/memguard-prod.log" \
        "$DIR/memguard.sh" >/dev/null 2>&1 </dev/null &
    ssh -n -f -o BatchMode=yes "$WORKER_TARGET" \
        "CONTAINER='$CONTAINER' LOG_FILE='$WORKER_LOG_DIR/memguard-prod.log' '$WORKER_DIR/memguard.sh' >/dev/null 2>&1 </dev/null &"

    build_tp2_cmd() {
        local rank=$1 ic=$2 gid=$3 mdir=$4 ddir=$5 odir=$6 cdir=$7
        local a=(docker run -d --name "$CONTAINER" --restart "$RESTART"
            --gpus all --ipc=host --network host --cap-add SYS_PTRACE
            --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864)
        [ -n "$CPUSET" ] && a+=(--cpuset-cpus "$CPUSET")
        a+=(-v "${mdir}:/models/qwen4:ro"
            -v "${ddir}:/models/dflash2:ro"
            -v "${odir}/config.py:${VL}/model_executor/models/config.py:ro"
            -v "${odir}/model.py:${VL}/models/qwen4_exp/nvidia/model.py:ro"
            -v "${odir}/low_latency_gemm.py:${VL}/models/qwen4_exp/nvidia/low_latency_gemm.py:ro"
            -v "${odir}/hyperconnection.py:${VL}/models/qwen4_exp/nvidia/hyperconnection.py:ro"
            -v "${odir}/qwen3_dflash2.py:${VL}/model_executor/models/qwen3_dflash2.py:ro"
            -v "${odir}/dflash_utils.py:${VL}/v1/worker/gpu/spec_decode/dflash/utils.py:ro"
            -v "${odir}/cake_jit.py:${FI}/experimental/cake_qsa_nvfp4/cake_jit.py:ro"
            -v "${odir}/cake_build.json:${FI}/experimental/cake_qsa_nvfp4/build.json:ro"
            -v "${odir}/b12x_roce_all_reduce.py:${VL}/distributed/device_communicators/b12x_roce_all_reduce.py:ro"
            -v "${odir}/cuda_communicator.py:${VL}/distributed/device_communicators/cuda_communicator.py:ro"
            -v "${odir}/parallel_state.py:${VL}/distributed/parallel_state.py:ro"
            -v "${cdir}/triton:/root/.triton"
            -v "${cdir}/flashinfer:/root/.cache/flashinfer"
            -v "${cdir}/vllm:/root/.cache/vllm"
            -v "${cdir}/b12x-roce:/root/.cache/b12x-roce"
            -e HF_HUB_OFFLINE=1
            -e TRANSFORMERS_OFFLINE=1
            -e VLLM_USE_RUST_FRONTEND=1
            -e TORCH_CUDA_ARCH_LIST=12.1a
            -e FLASHINFER_CUDA_ARCH_LIST=12.1a
            -e VLLM_MARLIN_USE_ATOMIC_ADD=1
            -e "QWEN4_SKINNY_GEMM=$SKINNY_GEMM"
            -e "QWEN4_DFLASH_SKINNY=$DFLASH_SKINNY"
            -e "QWEN4_HC_FUSED_UP=$HC_FUSED_UP"
            -e "QWEN4_HC_SMALL_M_MAX=$HC_SMALL_M_MAX"
            -e "QWEN4_HC_TRITON_MIN_M=$HC_TRITON_MIN_M"
            -e "QWEN4_DFLASH_DRAFT_HEAD=$DFLASH_DRAFT_HEAD"
            -e MALLOC_MMAP_THRESHOLD_=65536
            -e MALLOC_TRIM_THRESHOLD_=131072
            -e "VLLM_ENABLE_ROCE_ALLREDUCE=$ROCE_ALLREDUCE"
            -e B12X_ROCE_CACHE_DIR=/root/.cache/b12x-roce
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
            -e TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180
            -e "NCCL_SOCKET_IFNAME=$IFACE"
            -e "GLOO_SOCKET_IFNAME=$IFACE"
            -e "VLLM_HOST_IP=$ic"
            -e NCCL_IB_DISABLE=0
            -e "NCCL_IB_HCA=$HCA"
            -e NCCL_IB_ROCE_VERSION_NUM=2
            -e NCCL_IB_ADDR_FAMILY=AF_INET
            -e NCCL_CROSS_NIC=1
            -e NCCL_IB_MERGE_NICS=1
            -e NCCL_IB_QPS_PER_CONNECTION=1
            -e NCCL_IB_SPLIT_DATA_ON_QPS=0
            -e NCCL_IGNORE_CPU_AFFINITY=1
            -e NCCL_CUMEM_ENABLE=0
            -e NCCL_NVLS_ENABLE=0
            -e NCCL_MAX_NCHANNELS=4)
        [ -n "$gid" ] && a+=(-e "NCCL_IB_GID_INDEX=$gid")
        a+=("$IMAGE" /models/qwen4
            --served-model-name "$SERVED"
            --host "$HOST_IP" --port "$PORT"
            --nnodes 2 --node-rank "$rank"
            --master-addr "$HEAD_IC" --master-port "$MASTER_PORT"
            --tensor-parallel-size 2
            --distributed-executor-backend mp
            --mm-encoder-tp-mode data
            --trust-remote-code
            --enable-prefix-caching
            --enable-prompt-tokens-details
            --max-model-len "$MAX_LEN"
            --max-num-batched-tokens "$MAX_BATCHED"
            --gpu-memory-utilization "$GPU_UTIL"
            --max-num-seqs "$MAX_SEQS"
            --kv-cache-dtype "$KV_DTYPE"
            --block-size "$BLOCK_SIZE"
            --mamba-ssm-cache-dtype bfloat16
            --async-scheduling
            --disable-flashinfer-autotune
            --enable-auto-tool-choice
            --tool-call-parser qwen4
            --reasoning-parser qwen4
            --speculative-config "$SPEC_JSON")
        [ -n "$INDEXER_KV_DTYPE" ] && a+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
        [ "$rank" != "0" ] && a+=(--headless)
        [ "$MOE_BACKEND" != "auto" ] && a+=(--moe-backend "$MOE_BACKEND")
        [ -n "$QUANT_CONFIG" ] && a+=(--quantization-config "$QUANT_CONFIG")
        case "$ENGRAM_MODE" in
            disk) a+=(--engram-config '{"disk_offload":true}') ;;
            ram)  ;;
            gpu)  a+=(--engram-config '{"cpu_offload":false}') ;;
            *)    echo "ERROR: invalid ENGRAM_MODE='$ENGRAM_MODE' (use disk | ram | gpu)" >&2; exit 2 ;;
        esac
        printf '%q ' "${a[@]}"
    }

    HEAD_CMD=$(build_tp2_cmd 0 "$HEAD_IC" "$HEAD_GID" "$MODEL_DIR" "$DFLASH_DIR" "$OVERLAY_DIR" "$CACHE_DIR")
    WORKER_CMD=$(build_tp2_cmd 1 "$WORKER_IC" "$WORKER_GID" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR" "$WORKER_DIR/overlay" "$WORKER_CACHE_DIR")

    t0=$(date +%s)
    echo "Launching Qwen4-35B-A3B-FP8 TP=2 (variant=$MODEL_VARIANT, served=$SERVED, profile=$PROFILE) on :$PORT (moe=$MOE_BACKEND kv=$KV_DTYPE block=$BLOCK_SIZE roce_ar=$ROCE_ALLREDUCE engram=$ENGRAM_MODE max_len=$MAX_LEN)..."
    ssh -o BatchMode=yes "$WORKER_TARGET" "$WORKER_CMD >/dev/null"
    bash -c "$HEAD_CMD >/dev/null"
fi

for i in $(seq 1 420); do
    # Periodically evict freshly read safetensors from page cache during load (every 5s)
    if (( i % 5 == 0 )); then
        evict_shards_local
        if [ "$TP2" = "1" ]; then
            evict_shards_worker "$WORKER_TARGET" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR"
            if ! ssh -o BatchMode=yes "$WORKER_TARGET" "docker ps --format '{{.Names}}' | grep -qx '$CONTAINER'" 2>/dev/null; then
                echo "ERROR: worker container exited during boot ($WORKER_TARGET)!" >&2
                ssh -o BatchMode=yes "$WORKER_TARGET" "docker logs --tail 60 '$CONTAINER'" >&2 || true
                docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
                exit 1
            fi
        fi
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
        echo "ERROR: head container exited during boot!" >&2
        docker logs --tail 60 "$CONTAINER" >&2 || true
        exit 1
    fi
    if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "✓ Qwen4 ready in $(( $(date +%s) - t0 ))s at http://127.0.0.1:${PORT}/v1 (model: $SERVED, variant: $MODEL_VARIANT, profile: $PROFILE)"
        docker logs "$CONTAINER" 2>&1 | grep -E "Model loading took|GPU KV cache size|init engine" | tail -n 5 || true
        if [ "$WARMUP" = "1" ]; then
            python3 - "$PORT" "$SERVED" <<'WARMUP_PY' || echo "· warm-up skipped"
import json, sys, time, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {
    "model": model,
    "max_tokens": 256,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "What is 17 * 24? Reply with just the number."}],
}
t0 = time.time()
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
msg = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]
ans = " ".join((msg.get("content") or "").split())
ok = "408" in ans
print(f"{'✓' if ok else '⚠'} warm-up: {time.time() - t0:.1f}s · {ans[:80]}")
WARMUP_PY
        fi
        exit 0
    fi
    sleep 1
done

echo "ERROR: timed out waiting for vLLM readiness" >&2
exit 1
