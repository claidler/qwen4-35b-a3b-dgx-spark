#!/usr/bin/env bash
# Download Qwen4-35B-A3B-FP8 (default: official Qwen/Qwen4-35B-A3B-FP8)
# and the RadixArk DFlash2 drafter into local model directories.
#
# Usage:
#   ./download.sh                   # official Qwen/Qwen4-35B-A3B-FP8 + DFlash2 drafter
#   ./download.sh --abliterated     # slugger2333/Qwen4-35B-A3B-FP8-Abliterated + DFlash2 drafter
#   ./download.sh --draft-only      # only download the DFlash2 drafter (~754 MB)
#
# Optional: set WORKER_HOST (and WORKER_USER if different) to mirror the
# downloads on your 2nd DGX Spark for TP=2 serving:
#   WORKER_HOST=<worker-ip> ./download.sh
set -euo pipefail

MODEL_REPO="Qwen/Qwen4-35B-A3B-FP8"
MODEL_SUBDIR="Qwen4-35B-A3B-FP8"
DFLASH_REPO="${DFLASH_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_SUBDIR="${DFLASH_SUBDIR:-Qwen4-35B-A3B-Dflash2}"
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
DRAFT_ONLY=0
ABLITERATED=0
WORKER_HOST="${WORKER_HOST:-}"
WORKER_USER="${WORKER_USER:-}"

for arg in "$@"; do
    case "$arg" in
        --abliterated|--uncensored)
            MODEL_REPO="slugger2333/Qwen4-35B-A3B-FP8-Abliterated"
            MODEL_SUBDIR="slugger2333-Qwen4-35B-A3B-FP8-Abliterated"
            ABLITERATED=1
            ;;
        --official)
            MODEL_REPO="Qwen/Qwen4-35B-A3B-FP8"
            MODEL_SUBDIR="Qwen4-35B-A3B-FP8"
            ABLITERATED=0
            ;;
        --draft-only)
            DRAFT_ONLY=1
            ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/$MODEL_SUBDIR}"
DFLASH_DIR="${DFLASH_DIR:-$MODELS_ROOT/$DFLASH_SUBDIR}"

download_local() {
    local hf_bin=""
    if command -v hf >/dev/null 2>&1; then
        hf_bin="hf download"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        hf_bin="huggingface-cli download"
    else
        echo "ERROR: neither 'hf' nor 'huggingface-cli' found. Install with: pip install -U huggingface_hub" >&2
        exit 1
    fi

    mkdir -p "$DFLASH_DIR"
    echo "==> Downloading DFlash2 drafter ($DFLASH_REPO -> $DFLASH_DIR)..."
    $hf_bin "$DFLASH_REPO" --local-dir "$DFLASH_DIR"

    if [ "$DRAFT_ONLY" = "0" ]; then
        mkdir -p "$MODEL_DIR"
        echo "==> Downloading target model ($MODEL_REPO -> $MODEL_DIR)..."
        $hf_bin "$MODEL_REPO" --local-dir "$MODEL_DIR"
        if [ -n "$(find "$MODEL_DIR/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
            echo "WARNING: incomplete shards remain in $MODEL_DIR/.cache — rerun ./download.sh to resume" >&2
            exit 1
        fi
    fi
    if [ -n "$(find "$DFLASH_DIR/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
        echo "WARNING: incomplete shards remain in $DFLASH_DIR/.cache — rerun ./download.sh to resume" >&2
        exit 1
    fi
}

download_local

if [ -n "$WORKER_HOST" ]; then
    WORKER_TARGET="${WORKER_USER:+${WORKER_USER}@}${WORKER_HOST}"
    echo ""
    echo "==> Mirroring download on worker ($WORKER_TARGET)..."
    ssh -o BatchMode=yes "$WORKER_TARGET" \
        "mkdir -p \"\$HOME/models/${DFLASH_SUBDIR}\" && \
         (command -v hf >/dev/null 2>&1 && HF='hf download' || HF='huggingface-cli download') && \
         \$HF '${DFLASH_REPO}' --local-dir \"\$HOME/models/${DFLASH_SUBDIR}\" && \
         ([ '${DRAFT_ONLY}' = '1' ] || (mkdir -p \"\$HOME/models/${MODEL_SUBDIR}\" && \$HF '${MODEL_REPO}' --local-dir \"\$HOME/models/${MODEL_SUBDIR}\"))"
fi

echo ""
echo "Done. Launch with:"
if [ -n "$WORKER_HOST" ]; then
    if [ "$ABLITERATED" = "1" ]; then
        echo "  WORKER_HOST=${WORKER_HOST} ./start.sh --abliterated"
    else
        echo "  WORKER_HOST=${WORKER_HOST} ./start.sh"
    fi
else
    if [ "$ABLITERATED" = "1" ]; then
        echo "  ./start.sh --single --abliterated"
    else
        echo "  ./start.sh --single"
    fi
fi
