# Qwen4-35B-A3B on DGX Spark (2× TP=2 RoCEv2)

High-throughput serving recipe for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **2× NVIDIA DGX Spark (GB10)** over dual-rail 200GbE ConnectX-7 RoCEv2 (`TP=2`), using stock `vllm/vllm-openai:qwen4`, load-time online quantization, [RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, **RoCEnante** (`b12x` one-shot RoCE all-reduce), SM121 JIT FlashInfer NVFP4 KV cache, fused SM121 HyperConnection `up+gate+mix` kernels, GB10 skinny BF16 GEMM plans (target + drafter), and a GPU-sharded Engram table.

Serves the official **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** by default, with a one-flag `--abliterated` option for [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated).

## Headline Numbers (2× DGX Spark `TP=2`, 1M Context)

| Metric | Default (`dflash2-4bit`, NVFP4 KV + RoCEnante) |
|---|---:|
| **Single stream (no-think)** | **219–235 tok/s** (`17.7 ms/step`, peak **243.3**) |
| **Single stream (thinking)** | **178–195 tok/s** (`17.5 ms/step`, peak **202.6**) |
| **2 concurrent streams** | **355.3 tok/s** aggregate |
| **4 concurrent streams** | **480–507 tok/s** aggregate (`25.2 ms/step` realistic `T=0.7`) |
| **16–22 concurrent streams** *(realistic `T=0.7` reasoning)* | **693–704 tok/s** (`c=16`) · **813–827 tok/s** (`c=22`, `p95 TTFT 0.54–0.75s`) |
| **Long context (42K / 91K)** | **7,194 / 7,150 tok/s** cold prefill (**+20% / +11%**) · **232.7 tok/s** decode (`18.5 ms/step`) · **0.14 s** warm TTFT |
| **KV cache pool (NVFP4 + FP8 indexer)** | **14.76M tokens** (**14.08×** full 1,048,576 context) |
| **UMA headroom** | **~30 GiB free** per Spark |

*(Single-stream / `c=2..4` measured at `T=0` with `bench_qwen4.py`; A/B sweeps and raw logs in [`benchmarks/spec-decode-ab/`](benchmarks/spec-decode-ab/) and [`benchmarks/hc-skinny-ab/`](benchmarks/hc-skinny-ab/). Quality gauntlet `eval_quality.py`: Math 6/6, MMLU 4/4, coding PASS, tool-calling & all reasoning levels PASS, 0/8 false refusals, 0 loops.)*

## Why It's Fast

In `Qwen4-35B-A3B-FP8`, **82% of per-step decode weight reads** (`4.63 GB / 5.64 GB`) are unquantized BF16 (`linear_attn`, `self_attn`, `shared_expert`, `lm_head`). Combining load-time quantization with DFlash2 dynamic batch-size speculative decoding (`k=5` for `c=1..2`, `k=3` for `c=3..6`, `k=2` for `c=7..32`, `MAX_SEQS=32`), GB10-tuned skinny BF16 GEMM plans, SM121 JIT-compiled FlashInfer NVFP4 KV cache (`block-size 1344`, native to Qwen4), and dual-rail RoCEv2 `TP=2` with **RoCEnante** (`b12x` one-shot RoCE all-reduce ≤ 2 MB) delivers **~5.2× higher single-stream speed** than stock `TP=1` (`44.9 tok/s`) and **+69% higher throughput at `c=22`** than static `k=7 / MAX_SEQS=16`—with no custom Docker build required (only read-only overlay files mounted over `vllm/vllm-openai:qwen4`).

### Profiles

| Profile | Weights | c=1 No-Think | c=1 Think | c=4 Agg | KV Pool |
|---|---|---:|---:|---:|---:|
| **`dflash2-4bit`** *(default, `--4bit`)* | NVFP4 trunk/shared + MXFP4 experts + FP8 `lm_head` | **234.5** | **177.8** | **507.4** | **15.15M** |
| **`dflash2-fp8exp`** (`--fp8exp`)* | NVFP4 trunk/shared + native FP8 experts + FP8 `lm_head` | 171.5+ | 123.8+ | 377.4+ | ~14M |
| **`dflash2-lossless`** (`--lossless`)* | 100% untouched FP8 target weights (+ NVFP4 drafter head copy) | 134.1+ | 119.5+ | 281.9+ | ~13M |

*\*`dflash2-fp8exp` and `dflash2-lossless` throughput floors are from the pre-RoCEnante / FP8-KV baseline and run faster with the current NVFP4 KV + RoCEnante + skinny GEMM defaults.*

## Quick Start

### Prerequisites

- 2× NVIDIA DGX Spark (GB10) linked via ConnectX-7 QSFP with passwordless SSH, Docker + NVIDIA Container Toolkit, and `huggingface_hub` CLI (`hf` or `huggingface-cli`)
- ~58 GB disk per Spark for the FP8 checkpoint + DFlash2 drafter, plus ~27 GB for `vllm/vllm-openai:qwen4`

### 1. Download models

```bash
git clone https://github.com/claidler/qwen4-35b-a3b-dgx-spark
cd qwen4-35b-a3b-dgx-spark

# Official Qwen/Qwen4-35B-A3B-FP8 + DFlash2 (head + worker)
WORKER_HOST=<worker-ip> ./download.sh

# Optional: abliterated variant
WORKER_HOST=<worker-ip> ./download.sh --abliterated
```

### 2. One-time host tuning (recommended)

Disable Linux proactive page compaction (`vm.compaction_proactiveness = 0`) so `kcompactd` does not migrate GB10 UMA pages out from under the GPU (prevents periodic 4–5 s stalls under sustained load):

```bash
WORKER_HOST=<worker-ip> ./tune-host.sh
```

### 3. Launch

```bash
# 2x DGX Spark TP=2 (official FP8, dflash2-4bit + NVFP4 KV default)
WORKER_HOST=<worker-ip> ./start.sh

# Optional: abliterated variant, alternate profile, or FP8 KV fallback
WORKER_HOST=<worker-ip> ./start.sh --abliterated
WORKER_HOST=<worker-ip> ./start.sh --fp8exp
WORKER_HOST=<worker-ip> ./start.sh --lossless
WORKER_HOST=<worker-ip> ./start.sh --fp8-kv

# Single-Spark TP=1 fallback (262K ctx, disk-offloaded Engram)
./start.sh --single
```

`start.sh` SHA-256-verifies and syncs `overlay/` + `memguard.sh` (GB10 UMA freeze guard) to the worker, evicts safetensors from page cache rootlessly during boot (`dd iflag=nocache`), auto-detects RoCEv2 IPs/GIDs on `enp1s0f0np0`, and mounts persistent compile caches (`~/.cache/qwen4-vllm`).

### 4. Verify, Benchmark & Stop

```bash
WORKER_HOST=<worker-ip> ./status.sh

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-4","messages":[{"role":"user","content":"What is 17 * 24?"}],"reasoning_effort":"low"}'

python3 bench_qwen4.py --url http://127.0.0.1:8000 --model qwen-4
python3 eval_quality.py --url http://127.0.0.1:8000 --model qwen-4

WORKER_HOST=<worker-ip> ./stop.sh
```

## Key Overrides

| Flag / Env Var | Default | Description |
|---|---|---|
| `--official` / `--abliterated` | `--official` | Select `Qwen/Qwen4-35B-A3B-FP8` or `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` |
| `--4bit` / `--fp8exp` / `--lossless` | `--4bit` | Select quantization profile (`PROFILE=...`) |
| `--nvfp4-kv` / `--fp8-kv` | `--nvfp4-kv` | SM121 JIT FlashInfer NVFP4 KV (`BLOCK_SIZE=1344`, default) or FP8 KV fallback (`BLOCK_SIZE=2304`) |
| `--single` | off | Run 1× Spark `TP=1` |
| `SKINNY_GEMM` / `DFLASH_SKINNY` | `1` / `1` | GB10 skinny BF16 GEMM plans for target (`gdn.in_proj_ba`, `router`, `hc.down`, etc.) and DFlash2 drafter |
| `HC_FUSED_UP` | `1` | Fused SM121 HyperConnection `up+gate+mix` (`HC_SMALL_M_MAX=8` CuTe DSL decode, `HC_TRITON_MIN_M=128` Triton prefill) |
| `DFLASH_DRAFT_HEAD` / `MAX_BATCHED` | `auto` / `16384` | Drafter-only NVFP4 `lm_head` copy (`nvfp4` on `--lossless`); batched prefill + image/video encoder token budget |
| `ROCE_ALLREDUCE` | `1` | Enable RoCEnante (`b12x` one-shot RoCE all-reduce ≤ 2 MB on TP=2; set `0` for NCCL only) |
| `INDEXER_KV_DTYPE` / `WARMUP` | `fp8` / `1` | QSA sparse-attention indexer KV dtype; post-boot warm-up check (`0` to skip) |
| `WORKER_HOST` / `WORKER_USER` | *(unset)* | Worker Spark SSH host and optional username |
| `HEAD_IC` / `WORKER_IC` | *(auto)* | ConnectX-7 RoCEv2 IPv4 addresses (auto-detected from `IFACE=enp1s0f0np0`) |
| `HCA` | `rocep1s0f0,roceP2p1s0f0` | Dual-rail RDMA HCA list |
| `SERVED` / `PORT` | `qwen-4` / `8000` | Served model name and listen port |
| `GPU_UTIL` / `MAX_LEN` | `0.65` / `1048576` | Memory fraction and max context (`0.62` / `262144` in `--single`) |
| `MAX_SEQS` / `SPEC_JSON` | `32` / dynamic `5→3→2` | Max concurrent sequences (`8` in `--single`); DFlash2 batch-size schedule `[[1,2,5],[3,6,3],[7,32,2]]` |
| `ENGRAM_MODE` | `gpu` | Engram placement: `gpu`, `ram`, or `disk` (`disk` in `--single`) |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Tested on `vllm 0.1.dev26393+gf247de72b` |

## Credits & License

Apache-2.0 (`LICENSE`). See [`NOTICE.md`](NOTICE.md) for full attribution:

- **Models:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (default), [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (`--abliterated`), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **vLLM / FlashInfer overlays & collectives:** [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast), [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark), [`local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x) (RoCEnante), [`myllmbox/qwen4-35B-A3B-cluster-recipe`](https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe)
- **Inference engine & kernels:** [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
