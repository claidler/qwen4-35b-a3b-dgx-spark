#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on 2x NVIDIA DGX Spark (TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2)
# using SGLang (lmsysorg/sglang:qwen4) with transferred vLLM DGX Spark learnings.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
HOST_IP="${HOST_IP:-0.0.0.0}"
MASTER_PORT="${MASTER_PORT:-25000}"
MODEL_VARIANT="${MODEL_VARIANT:-official}"
MODEL_DIR_OVERRIDE="${MODEL_DIR:-}"
DFLASH_SUBDIR="${DFLASH_SUBDIR:-Qwen4-35B-A3B-Dflash2}"
DFLASH_DIR_OVERRIDE="${DFLASH_DIR:-}"
OVERLAY_DIR="${OVERLAY_DIR:-$DIR/overlay}"
SERVED="${SERVED:-qwen-4}"
IMAGE="${IMAGE:-lmsysorg/sglang:qwen4}"
CONTAINER="${CONTAINER:-qwen4-sglang}"
CACHE_REL="${CACHE_REL:-.cache/qwen4-sglang}"
CACHE_DIR="${CACHE_DIR:-$HOME/$CACHE_REL}"
LOG_DIR="${LOG_DIR:-$DIR/logs}"

# Tuning knobs (transferred from vLLM DGX Spark A/Bs)
SPEC="${SPEC:-dflash2}"                           # dflash2 | mtp | none
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-6}"       # 6 = k=5 draft tokens (vLLM winner)
MTP_STEPS="${MTP_STEPS:-3}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-4}"
KV_DTYPE="${KV_DTYPE:-fp4_e4m3_block16}"          # NVFP4 KV cache (native Qwen4)
INDEXER_DTYPE="${INDEXER_DTYPE:-fp8_e4m3}"        # FP8 QSA sparse indexer
MEM_FRACTION="${MEM_FRACTION:-0.65}"              # Safe UMA headroom on 128 GB GB10
MAX_LEN="${MAX_LEN:-1048576}"                     # Full 1M native context
CHUNKED_PREFILL="${CHUNKED_PREFILL:-16384}"
MAX_RUNNING="${MAX_RUNNING:-32}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-32}"
PLE_OFFLOAD="${PLE_OFFLOAD:-0}"                   # 0 = keep FP8 PLE on GPU (TP=2)
MOE_BACKEND="${MOE_BACKEND:-auto}"                # auto | marlin | humming | flashinfer_cutlass | triton
ATTN_BACKEND="${ATTN_BACKEND:-}"                  # empty = auto
DRAFT_ATTN_BACKEND="${DRAFT_ATTN_BACKEND:-triton}" # triton = needs_cpu_seq_lens=False (zero-sync overlap!)
LINEAR_PREFILL="${LINEAR_PREFILL:-flashinfer}"
LINEAR_DECODE="${LINEAR_DECODE:-flashinfer}"
ROCE_ALLREDUCE="${ROCE_ALLREDUCE:-1}"             # RoCEnante b12x one-shot RoCE all-reduce + all-gather
ROCE_ALLGATHER_MAX_SIZE="${ROCE_ALLGATHER_MAX_SIZE:-32MB}" # keep RoCEnante active up to bs=32 x vlen=4 vocab shard (31.8MB)
ONLINE_QUANT="${ONLINE_QUANT:-4bit}"              # lossless | fp8exp | 4bit (all-NVFP4 trunk + experts)
DENSE_BACKEND="${DENSE_BACKEND:-humming}"         # humming (SM121 PDL+Stream-K W4A16) | marlin
SM121_STACK="${SM121_STACK:-1}"                   # 1 = mount 12-PR SM121-unlocked SGLang stack
LM_HEAD_QUANT="${LM_HEAD_QUANT:-nvfp4}"           # nvfp4 | none (load-time W4A16 NVFP4 lm_head)
DRAFT_QUANT="${DRAFT_QUANT:-nvfp4}"               # nvfp4 | "" (load-time W4A16 NVFP4 DFlash2 layers + fc)
LINEAR_REPLAYSSM_SPEC="${LINEAR_REPLAYSSM_SPEC:-1}" # 1 = ReplaySSM circular ring for GDN spec-verify (eliminates intermediate state snapshots + scatter)
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-bfloat16}"    # bfloat16 (2x less GDN state bandwidth; validated 100% on eval_quality + 42K needle)
HYBRID_CKPT_LEVEL="${HYBRID_CKPT_LEVEL:-3}"       # 3 = checkpoint Mamba states along prompt (instant prefix hit)
MAMBA_TRACK_INTERVAL="${MAMBA_TRACK_INTERVAL:-64}" # align with page_size=64 for 100% prefix hit on arbitrary len
DFLASH_DYNAMIC_VERIFY="${DFLASH_DYNAMIC_VERIFY:-1-2:6,3-10:4,11-32:3}" # dynamic draft+target verify width by batch size (k=5->3->2)
DFLASH_DEFER_GATHER="${DFLASH_DEFER_GATHER:-1}"   # 1 = skip full vocab all-gather on greedy verify steps
ADMIN_API_KEY="${ADMIN_API_KEY:-}"
WARMUP="${WARMUP:-1}"
CPUSET="${CPUSET:-5-9,15-19}"
RESTART="${RESTART:-unless-stopped}"
API_KEY="${API_KEY:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"
WORKER_DIR_OVERRIDE="${WORKER_DIR:-}"
HEAD_IC="${HEAD_IC:-}"
WORKER_IC="${WORKER_IC:-}"
IFACE="${IFACE:-enp1s0f0np0}"
HCA="${HCA:-rocep1s0f0,roceP2p1s0f0}"
FORCE_SINGLE=0
STOP_VLLM="${STOP_VLLM:-1}"

while [ $# -gt 0 ]; do
    case "$1" in
        --official)                 MODEL_VARIANT="official" ;;
        --abliterated|--uncensored) MODEL_VARIANT="abliterated" ;;
        --dflash2)     SPEC="dflash2" ;;
        --mtp)         SPEC="mtp" ;;
        --no-spec)     SPEC="none" ;;
        --4bit)        ONLINE_QUANT="4bit" ;;
        --fp8exp)      ONLINE_QUANT="fp8exp" ;;
        --lossless)    ONLINE_QUANT="lossless" ;;
        --sm121)       SM121_STACK="1" ;;
        --no-roce)     ROCE_ALLREDUCE="0" ;;
        --single)      FORCE_SINGLE=1 ;;
        *)             echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
    shift
done

case "$MODEL_VARIANT" in
    official)    MODEL_SUBDIR="Qwen4-35B-A3B-FP8" ;;
    abliterated) MODEL_SUBDIR="slugger2333-Qwen4-35B-A3B-FP8-Abliterated" ;;
    *)           echo "Unknown MODEL_VARIANT: $MODEL_VARIANT" >&2; exit 2 ;;
esac

TP2=1
[ "$FORCE_SINGLE" = "1" ] || [ -z "$WORKER_HOST" ] && TP2=0

MODEL_DIR="${MODEL_DIR_OVERRIDE:-$HOME/models/$MODEL_SUBDIR}"
DFLASH_DIR="${DFLASH_DIR_OVERRIDE:-$HOME/models/$DFLASH_SUBDIR}"

[ -f "$MODEL_DIR/config.json" ] || { echo "ERROR: model missing in $MODEL_DIR" >&2; exit 1; }
if [ "$SPEC" = "dflash2" ] && [ ! -f "$DFLASH_DIR/model.safetensors" ]; then
    echo "ERROR: DFlash2 drafter missing in $DFLASH_DIR" >&2; exit 1
fi

SGL="/sgl-workspace/sglang/python/sglang"

check_compaction() {
    local wt="${1:-}" cph cpw
    cph=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "?")
    [ "$cph" = "0" ] || echo "⚠ head: vm.compaction_proactiveness=$cph (want 0)"
    if [ -n "$wt" ]; then
        cpw=$(ssh -o BatchMode=yes "$wt" "cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo '?'")
        [ "$cpw" = "0" ] || echo "⚠ worker: vm.compaction_proactiveness=$cpw (want 0)"
    fi
}

evict_shards_local() {
    find "$(readlink -f "$MODEL_DIR")" "$(readlink -f "$DFLASH_DIR")" \
        -type f -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true
}

evict_shards_worker() {
    local wt="$1" md="$2" dd_="$3"
    ssh -o BatchMode=yes "$wt" \
        "find \"\$(readlink -f '$md')\" \"\$(readlink -f '$dd_')\" -type f -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \\; 2>/dev/null || true" \
        2>/dev/null || true
}

reclaim_uma() {
    local wt="${1:-}" i hm wm
    evict_shards_local
    for i in $(seq 1 15); do
        sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
        hm=$(free -g | awk '/^Mem:/{print $7}')
        if [ -n "$wt" ]; then
            ssh -o BatchMode=yes "$wt" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true"
            wm=$(ssh -o BatchMode=yes "$wt" "free -g | awk '/^Mem:/{print \$7}'")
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
    echo "· Proceeding with available UMA memory: head=${hm:-?}GiB${wt:+ worker=${wm:-?}GiB}"
}

stop_containers_local() {
    pkill -f "[m]emguard.sh" 2>/dev/null || true
    local names=("$CONTAINER")
    [ "$STOP_VLLM" = "1" ] && names+=("qwen4-vllm")
    for c in "${names[@]}"; do
        if docker ps -aq --filter "name=^${c}$" | grep -q .; then
            docker stop -t 30 "$c" >/dev/null 2>&1 || true
            docker rm -f "$c" >/dev/null 2>&1 || true
        fi
    done
}

stop_containers_worker() {
    local wt="$1"
    local extra=""
    [ "$STOP_VLLM" = "1" ] && extra="qwen4-vllm"
    ssh -o BatchMode=yes "$wt" "pkill -f '[m]emguard.sh' 2>/dev/null || true; for c in '$CONTAINER' $extra; do if docker ps -aq --filter \"name=^\${c}$\" | grep -q .; then docker stop -t 30 \"\$c\" >/dev/null 2>&1 || true; docker rm -f \"\$c\" >/dev/null 2>&1 || true; fi; done"
}

WORKER_TARGET=""
WORKER_MODEL_DIR=""
WORKER_DFLASH_DIR=""

if [ "$TP2" = "1" ]; then
    WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"
    WORKER_HOME="$(ssh -o BatchMode=yes "$WORKER_TARGET" 'printf %s "$HOME"')"
    WORKER_DIR="${WORKER_DIR_OVERRIDE:-$WORKER_HOME/qwen4-sglang-ab}"
    WORKER_CACHE_DIR="$WORKER_HOME/$CACHE_REL"
    WORKER_LOG_DIR="$WORKER_DIR/logs"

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

    [ -z "$HEAD_IC" ] && HEAD_IC="$(ip -4 -o addr show dev "$IFACE" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"
    [ -z "$WORKER_IC" ] && WORKER_IC="$(ssh -o BatchMode=yes "$WORKER_TARGET" "ip -4 -o addr show dev '$IFACE' 2>/dev/null | awk '{split(\$4,a,\"/\"); print a[1]; exit}'" || true)"
    if [ -z "$HEAD_IC" ] || [ -z "$WORKER_IC" ]; then
        echo "ERROR: could not detect ConnectX-7 IPv4 on '$IFACE' (head=${HEAD_IC:-?}, worker=${WORKER_IC:-?})" >&2
        exit 1
    fi

    check_compaction "$WORKER_TARGET"

    # Sync overlays & memguard to worker
    ssh -o BatchMode=yes "$WORKER_TARGET" "mkdir -p '$WORKER_DIR/overlay' '$WORKER_LOG_DIR' '$WORKER_CACHE_DIR/triton' '$WORKER_CACHE_DIR/flashinfer' '$WORKER_CACHE_DIR/sglang' '$WORKER_CACHE_DIR/b12x-roce' '$WORKER_CACHE_DIR/b12x'"
    tar -C "$DIR" -cf - overlay memguard.sh | ssh -o BatchMode=yes "$WORKER_TARGET" "tar -C '$WORKER_DIR' -xf - && chmod +x '$WORKER_DIR/memguard.sh'"

    mkdir -p "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/sglang" "$CACHE_DIR/b12x-roce" "$CACHE_DIR/b12x" "$LOG_DIR"

    GID_PROBE='hca=$1; ifc=$2; p=/sys/class/infiniband/$hca/ports/1; best=""
for i in $(ls "$p/gids" 2>/dev/null | sort -n); do
  g=$(cat "$p/gids/$i" 2>/dev/null); t=$(cat "$p/gid_attrs/types/$i" 2>/dev/null); n=$(cat "$p/gid_attrs/ndevs/$i" 2>/dev/null)
  case "$g" in 0000:0000:0000:0000:0000:ffff:*) case "$t" in *v2*)
    [ "$n" = "$ifc" ] && { echo "$i"; exit 0; }; [ -z "$best" ] && best=$i;; esac;; esac
done; [ -n "$best" ] && echo "$best"; true'

    stop_containers_local
    stop_containers_worker "$WORKER_TARGET"
    evict_shards_worker "$WORKER_TARGET" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR"
    reclaim_uma "$WORKER_TARGET"

    PRIMARY_HCA="${HCA%%,*}"
    HEAD_GID=$(bash -c "$GID_PROBE" _ "$PRIMARY_HCA" "$IFACE" || true)
    WORKER_GID=$(ssh -o BatchMode=yes "$WORKER_TARGET" "bash -c $(printf '%q' "$GID_PROBE") _ '$PRIMARY_HCA' '$IFACE'" || true)
    echo "✓ RoCEv2 dual-rail ($HCA, $HEAD_IC <-> $WORKER_IC): head GID=${HEAD_GID:-auto}, worker GID=${WORKER_GID:-auto}"

    nohup env CONTAINER="$CONTAINER" LOG_FILE="$LOG_DIR/memguard-sglang.log" \
        "$DIR/memguard.sh" >/dev/null 2>&1 </dev/null &
    ssh -n -f -o BatchMode=yes "$WORKER_TARGET" \
        "CONTAINER='$CONTAINER' LOG_FILE='$WORKER_LOG_DIR/memguard-sglang.log' '$WORKER_DIR/memguard.sh' >/dev/null 2>&1 </dev/null &"

    build_tp2_cmd() {
        local rank=$1 ic=$2 gid=$3 mdir=$4 ddir=$5 odir=$6 cdir=$7
        local a=(docker run -d --name "$CONTAINER" --restart "$RESTART"
            --gpus all --ipc=host --network host --cap-add SYS_PTRACE
            --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864)
        [ -n "$CPUSET" ] && a+=(--cpuset-cpus "$CPUSET")
        a+=(-v "${mdir}:/models/qwen4:ro"
            -v "${ddir}:/models/dflash2:ro"
            -v "${odir}/qwen4_exp_overrides.py:${SGL}/srt/arg_groups/model_overrides/qwen4_exp.py:ro"
            -v "${odir}/b12x_roce_all_reduce.py:${SGL}/srt/distributed/device_communicators/b12x_roce_all_reduce.py:ro"
            -v "${odir}/parallel_state.py:${SGL}/srt/distributed/parallel_state.py:ro")

        # Optional online 4-bit quant overlay
        if [ "$ONLINE_QUANT" != "lossless" ] && [ -f "$OVERLAY_DIR/online_qwen4_quant.py" ]; then
            a+=(-v "${odir}/online_qwen4_quant.py:${SGL}/srt/layers/quantization/online_qwen4_quant.py:ro"
                -v "${odir}/fp8.py:${SGL}/srt/layers/quantization/fp8.py:ro")
            [ -f "$OVERLAY_DIR/qwen4_exp_model.py" ] && a+=(-v "${odir}/qwen4_exp_model.py:${SGL}/srt/models/qwen4_exp.py:ro")
        fi

        # Optional SM121 unlocked 12-PR stack overlay (34 individual files)
        if [ "$SM121_STACK" = "1" ] && [ -d "$OVERLAY_DIR/sm121" ]; then
            local f rel
            while IFS= read -r -d '' f; do
                rel="${f#"$OVERLAY_DIR/sm121/"}"
                a+=(-v "${odir}/sm121/${rel}:${SGL}/${rel}:ro")
            done < <(find "$OVERLAY_DIR/sm121" -type f -print0 | sort -z)
        fi

        a+=(-v "${cdir}/triton:/root/.triton"
            -v "${cdir}/flashinfer:/root/.cache/flashinfer"
            -v "${cdir}/sglang:/root/.cache/sglang"
            -v "${cdir}/b12x-roce:/root/.cache/b12x-roce"
            -v "${cdir}/b12x:/root/.cache/b12x"
            -e HF_HUB_OFFLINE=1
            -e TRANSFORMERS_OFFLINE=1
            -e PYTHONUNBUFFERED=1
            -e TORCH_CUDA_ARCH_LIST=12.1a
            -e FLASHINFER_CUDA_ARCH_LIST=12.1a
            -e MALLOC_MMAP_THRESHOLD_=65536
            -e MALLOC_TRIM_THRESHOLD_=131072
            -e "SGLANG_ENABLE_ROCE_ALLREDUCE=$ROCE_ALLREDUCE"
            -e "SGLANG_ROCE_ALLGATHER_MAX_SIZE=$ROCE_ALLGATHER_MAX_SIZE"
            -e "SGLANG_QWEN4_ONLINE_QUANT=$ONLINE_QUANT"
            -e "SGLANG_QWEN4_DENSE_BACKEND=$DENSE_BACKEND"
            -e "SGLANG_QWEN4_LM_HEAD_QUANT=$LM_HEAD_QUANT"
            -e "SGLANG_QWEN4_DRAFT_QUANT=$DRAFT_QUANT"
            -e "SGLANG_DFLASH_DRAFT_HEAD=${DFLASH_DRAFT_HEAD:-}"
            -e "SGLANG_DFLASH_DYNAMIC_VERIFY=$DFLASH_DYNAMIC_VERIFY"
            -e "SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=$DFLASH_DEFER_GATHER"
            -e "SGLANG_OPT_DFLASH_COMMIT_METADATA=1"
            -e "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1"
            -e "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1"
            -e B12X_ROCE_CACHE_DIR=/root/.cache/b12x-roce
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
            -e TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180
            -e "NCCL_SOCKET_IFNAME=$IFACE"
            -e "GLOO_SOCKET_IFNAME=$IFACE"
            -e "SGLANG_HOST_IP=$ic"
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

        local ssm_dtype="$MAMBA_SSM_DTYPE"
        local lin_decode="$LINEAR_DECODE"
        # FlashInfer GDN decode on SM100+ requires bfloat16; under DFlash2 spec
        # decode, verify uses ReplaySSM-spec so triton decode has zero decode cost.
        if [ "$ssm_dtype" = "float32" ] && [ "$lin_decode" = "flashinfer" ]; then
            lin_decode="triton"
        fi
        a+=("$IMAGE" python3 -m sglang.launch_server
            --model-path /models/qwen4
            --served-model-name "$SERVED"
            --host "$HOST_IP" --port "$PORT"
            --nnodes 2 --node-rank "$rank"
            --dist-init-addr "${HEAD_IC}:${MASTER_PORT}"
            --tp-size 2
            --trust-remote-code
            --context-length "$MAX_LEN"
            --mem-fraction-static "$MEM_FRACTION"
            --chunked-prefill-size "$CHUNKED_PREFILL"
            --max-running-requests "$MAX_RUNNING"
            --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
            --kv-cache-dtype "$KV_DTYPE"
            --qsa-indexer-dtype "$INDEXER_DTYPE"
            --linear-attn-prefill-backend "$LINEAR_PREFILL"
            --linear-attn-decode-backend "$lin_decode"
            --mamba-ssm-dtype "$ssm_dtype"
            --hybrid-cache-checkpoints-level "$HYBRID_CKPT_LEVEL"
            --mamba-track-interval "$MAMBA_TRACK_INTERVAL"
            --reasoning-parser qwen4
            --tool-call-parser qwen4
            --enable-metrics)

        if [ "$PLE_OFFLOAD" = "0" ]; then
            a+=(--no-ple-offload-embedding)
        else
            a+=(--ple-offload-embedding)
        fi
        [ "$MOE_BACKEND" != "auto" ] && a+=(--moe-runner-backend "$MOE_BACKEND")
        [ "$LINEAR_REPLAYSSM_SPEC" = "1" ] && [ "$SPEC" != "none" ] && a+=(--enable-linear-replayssm-spec)
        [ -n "$ATTN_BACKEND" ] && a+=(--attention-backend "$ATTN_BACKEND")
        [ -n "$DRAFT_ATTN_BACKEND" ] && a+=(--speculative-draft-attention-backend "$DRAFT_ATTN_BACKEND")
        [ -n "$API_KEY" ] && a+=(--api-key "$API_KEY")
        [ -n "$ADMIN_API_KEY" ] && a+=(--admin-api-key "$ADMIN_API_KEY")

        case "$SPEC" in
            dflash2)
                a+=(--speculative-algorithm DFLASH
                    --speculative-draft-model-path /models/dflash2
                    --speculative-dflash-block-size "$DFLASH_BLOCK_SIZE"
                    --speculative-draft-kv-cache-dtype bf16
                    --speculative-use-block-verification)
                ;;
            mtp)
                a+=(--speculative-algorithm NEXTN
                    --speculative-num-steps "$MTP_STEPS"
                    --speculative-eagle-topk 1
                    --speculative-num-draft-tokens "$MTP_DRAFT_TOKENS")
                ;;
            none) ;;
            *) echo "ERROR: unknown SPEC=$SPEC" >&2; exit 2 ;;
        esac

        if [ -n "$EXTRA_ARGS" ]; then
            # shellcheck disable=SC2206
            local extra=($EXTRA_ARGS)
            a+=("${extra[@]}")
        fi
        printf '%q ' "${a[@]}"
    }

    HEAD_CMD=$(build_tp2_cmd 0 "$HEAD_IC" "$HEAD_GID" "$MODEL_DIR" "$DFLASH_DIR" "$OVERLAY_DIR" "$CACHE_DIR")
    WORKER_CMD=$(build_tp2_cmd 1 "$WORKER_IC" "$WORKER_GID" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR" "$WORKER_DIR/overlay" "$WORKER_CACHE_DIR")

    t0=$(date +%s)
    echo "Launching SGLang Qwen4 TP=2 (variant=$MODEL_VARIANT spec=$SPEC block=$DFLASH_BLOCK_SIZE quant=$ONLINE_QUANT dense=$DENSE_BACKEND replayssm_spec=$LINEAR_REPLAYSSM_SPEC sm121=$SM121_STACK roce=$ROCE_ALLREDUCE kv=$KV_DTYPE moe=$MOE_BACKEND) on $HOST_IP:$PORT..."
    ssh -o BatchMode=yes "$WORKER_TARGET" "$WORKER_CMD >/dev/null"
    bash -c "$HEAD_CMD >/dev/null"
else
    echo "ERROR: single-node mode not implemented in A/B script (set WORKER_HOST)" >&2
    exit 2
fi

WHOST="$HOST_IP"
[ "$WHOST" = "0.0.0.0" ] && WHOST="127.0.0.1"

for i in $(seq 1 900); do
    if (( i % 5 == 0 )); then
        evict_shards_local
        evict_shards_worker "$WORKER_TARGET" "$WORKER_MODEL_DIR" "$WORKER_DFLASH_DIR"
        if ! ssh -o BatchMode=yes "$WORKER_TARGET" "docker ps --format '{{.Names}}' | grep -qx '$CONTAINER'" 2>/dev/null; then
            echo "ERROR: worker container exited during boot ($WORKER_TARGET)!" >&2
            ssh -o BatchMode=yes "$WORKER_TARGET" "docker logs --tail 80 '$CONTAINER'" >&2 || true
            docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
            exit 1
        fi
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
        echo "ERROR: head container exited during boot!" >&2
        docker logs --tail 80 "$CONTAINER" >&2 || true
        exit 1
    fi
    if [ "$(docker inspect --format '{{.RestartCount}}' "$CONTAINER" 2>/dev/null || echo 0)" -gt 0 ]; then
        echo "ERROR: head container crash-looped during boot!" >&2
        docker logs --tail 80 "$CONTAINER" >&2 || true
        docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
        exit 1
    fi
    AUTH_HDR=()
    [ -n "$API_KEY" ] && AUTH_HDR=(-H "Authorization: Bearer $API_KEY")
    if curl -sf --max-time 2 "${AUTH_HDR[@]}" "http://${WHOST}:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "✓ SGLang Qwen4 ready in $(( $(date +%s) - t0 ))s at http://${WHOST}:${PORT}/v1"
        docker logs "$CONTAINER" 2>&1 | grep -iE "RoCEnante|KV cache|fp4_e4m3|Load weight|DFLASH|mem_fraction|token pool" | tail -n 12 || true
        if [ "$WARMUP" = "1" ]; then
            python3 - "$WHOST" "$PORT" "$SERVED" "$API_KEY" <<'WARMUP_PY' || echo "· warm-up skipped"
import json, sys, time, urllib.request
host, port, model, key = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
body = {
    "model": model,
    "max_tokens": 128,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "What is 17 * 24? Reply with just the number."}],
}
hdrs = {"Content-Type": "application/json"}
if key:
    hdrs["Authorization"] = f"Bearer {key}"
t0 = time.time()
req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs)
msg = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]
ans = " ".join((msg.get("content") or "").split())
ok = "408" in ans
print(f"{'✓' if ok else '⚠'} warm-up: {time.time() - t0:.1f}s · {ans[:80]}")
WARMUP_PY
        fi
        exit 0
    fi
    sleep 1
done

echo "ERROR: timed out waiting for SGLang readiness" >&2
docker logs --tail 80 "$CONTAINER" >&2 || true
exit 1
