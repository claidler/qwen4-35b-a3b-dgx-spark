# Qwen4-35B-A3B on DGX Spark (2× TP=2 RoCEv2)

High-throughput serving recipe for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **2× NVIDIA DGX Spark (GB10)** over dual-rail 200GbE ConnectX-7 RoCEv2 (`TP=2`), using stock `vllm/vllm-openai:qwen4`, load-time online quantization, [RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, and a GPU-sharded Engram table.

Serves the official **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** by default, with a one-flag `--abliterated` option for [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated).

## Headline Numbers (2× DGX Spark `TP=2`, 1M Context)

| Metric | Default (`dflash2-4bit`) |
|---|---:|
| **Single stream (no-think)** | **209.5 tok/s** (`21.4 ms/step`, ~4.56 tok/step) |
| **Single stream (thinking)** | **177.9 tok/s** |
| **2 concurrent streams** | **296.7 tok/s** aggregate |
| **4 concurrent streams** | **474.5 tok/s** aggregate (`121–134 tok/s` per stream) |
| **43K long context** | **6,001 tok/s** cold prefill · **205.2 tok/s** decode · **0.34 s** warm TTFT |
| **KV cache pool (FP8)** | **7.43M tokens** (**7.08×** full 1,048,576 context) |
| **UMA headroom** | **~35 GiB free** per Spark |

*(Measured at `T=0` with `bench_qwen4.py`. Quality gauntlet `eval_quality.py`: Math 6/6, MMLU 4/4, coding PASS, 43K multi-turn needle PASS, tool-calling & all reasoning levels PASS, 0 loops.)*

## Why It's Fast

In `Qwen4-35B-A3B-FP8`, **82% of per-step decode weight reads** (`4.63 GB / 5.64 GB`) are unquantized BF16 (`linear_attn`, `self_attn`, `shared_expert`, `lm_head`). Combining load-time quantization with DFlash2 (`k=7`) and dual-rail RoCEv2 `TP=2` delivers **4.6× higher single-stream speed** than stock `TP=1` (`44.9 tok/s`) on the same FP8 checkpoint—with no custom Docker build required (only two read-only overlay files mounted over `vllm/vllm-openai:qwen4`).

### Profiles

| Profile | Weights | c=1 No-Think | c=1 Think | c=4 Agg | KV Pool |
|---|---|---:|---:|---:|---:|
| **`dflash2-4bit`** *(default, `--4bit`)* | NVFP4 trunk/shared + MXFP4 experts + FP8 `lm_head` | **209.5** | **177.9** | **474.5** | **7.43M** |
| **`dflash2-fp8exp`** (`--fp8exp`) | NVFP4 trunk/shared + native FP8 experts + FP8 `lm_head` | 171.5 | 123.8 | 377.4 | 6.5M |
| **`dflash2-lossless`** (`--lossless`) | 100% untouched FP8 weights | 134.1 | 119.5 | 281.9 | 6.4M |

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

### 2. Launch

```bash
# 2x DGX Spark TP=2 (official FP8, dflash2-4bit default)
WORKER_HOST=<worker-ip> ./start.sh

# Optional: abliterated variant or alternate profile
WORKER_HOST=<worker-ip> ./start.sh --abliterated
WORKER_HOST=<worker-ip> ./start.sh --fp8exp
WORKER_HOST=<worker-ip> ./start.sh --lossless

# Single-Spark TP=1 fallback (262K ctx, disk-offloaded Engram)
./start.sh --single
```

`start.sh` SHA-256-verifies and syncs `overlay/` + `memguard.sh` (GB10 UMA freeze guard) to the worker, auto-detects RoCEv2 IPs/GIDs on `enp1s0f0np0`, and mounts persistent compile caches (`~/.cache/qwen4-vllm`).

### 3. Verify, Benchmark & Stop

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
| `--single` | off | Run 1× Spark `TP=1` |
| `WORKER_HOST` / `WORKER_USER` | *(unset)* | Worker Spark SSH host and optional username |
| `HEAD_IC` / `WORKER_IC` | *(auto)* | ConnectX-7 RoCEv2 IPv4 addresses (auto-detected from `IFACE=enp1s0f0np0`) |
| `HCA` | `rocep1s0f0,roceP2p1s0f0` | Dual-rail RDMA HCA list |
| `SERVED` / `PORT` | `qwen-4` / `8000` | Served model name and listen port |
| `GPU_UTIL` / `MAX_LEN` | `0.65` / `1048576` | Memory fraction and max context (`0.62` / `262144` in `--single`) |
| `ENGRAM_MODE` | `gpu` | Engram placement: `gpu`, `ram`, or `disk` (`disk` in `--single`) |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Tested on `vllm 0.1.dev26393+gf247de72b` |

## Credits & License

Apache-2.0 (`LICENSE`). See [`NOTICE.md`](NOTICE.md) for full attribution:

- **Models:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (default), [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (`--abliterated`), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **vLLM overlay patches:** [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast), [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)
- **Inference engine:** [vLLM](https://github.com/vllm-project/vllm)
