# Qwen4-35B-A3B on DGX Spark (2× TP=2 RoCEv2 or 1× Solo)

High-throughput serving recipe for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **2× NVIDIA DGX Spark (GB10)** over dual-rail 200GbE ConnectX-7 RoCEv2 (`TP=2`) — with single-Spark `TP=1` fallback — using stock `vllm/vllm-openai:qwen4`, load-time online quantization, [RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block-parallel drafter, and a GPU-sharded Engram table.

Serves the **official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** checkpoint by default, with a one-flag **`--abliterated`** option for [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated).

## Highlights

- **4.6× faster than stock TP=1 on the exact same FP8 checkpoint:** In `Qwen4-35B-A3B-FP8`, **82% of per-step decode weight reads** (`4.63 GB / 5.64 GB`) are unquantized BF16 (`linear_attn`, `self_attn`, `shared_expert`, `lm_head`). On memory-bandwidth-bound GB10 (`546 GB/s` aggregate across 2× Spark `TP=2`), combining load-time online quantization (`NVFP4` trunk + `shared_expert`, `MXFP4` Marlin routed experts, `FP8` per-channel `lm_head`) with DFlash2 takes single-stream decode from **44.9 tok/s → 209.5 tok/s** and 4-stream aggregate throughput from **102 tok/s → 474.5 tok/s**.
- **DFlash2 block-parallel speculative decoding (`k=7`):** Mounts two minimal read-only vLLM overlay files (`overlay/config.py`, `overlay/model.py` from [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast), based on [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)) on top of the stock `vllm/vllm-openai:qwen4` image—no custom Docker build required. Averages **~4.56 accepted tokens/step** at **21.4 ms/step** with `--block-size 2304` (DFlash2 sliding-window alignment), `--mamba-ssm-cache-dtype bfloat16`, and `"draft_sample_method": "probabilistic"`.
- **Three selectable quantization profiles (including 100% lossless):**
  - `dflash2-4bit` *(default)*: NVFP4 trunk & `shared_expert` + MXFP4 routed experts + FP8 `lm_head` + DFlash2 (**~210 tok/s** `c=1`, **~475 tok/s** `c=4`)
  - `dflash2-fp8exp`: NVFP4 trunk & `shared_expert` + native FP8 experts (Humming MoE) + FP8 `lm_head` + DFlash2 (**~171 tok/s** `c=1`, **~377 tok/s** `c=4`)
  - `dflash2-lossless`: 100% untouched FP8 target weights (Humming MoE) + DFlash2 (**~134 tok/s** `c=1`, **~282 tok/s** `c=4`)
- **Dual-rail 200GbE ConnectX-7 RoCEv2 (`TP=2`):** Automatically probes IPv4 RoCEv2 GIDs across `rocep1s0f0,roceP2p1s0f0`, auto-detects `enp1s0f0np0` IPs on both boxes, and syncs SHA-256-verified overlays + `memguard.sh` to the worker Spark.
- **Full 1M native context + GPU-sharded Engram:** Keeps Qwen4's 20B PLE Engram table sharded in GPU memory (`--engram-config '{"cpu_offload":false}'`, `21.7 GiB` total model footprint per Spark, zero disk I/O) with FP8 KV cache providing **7.43M GPU KV tokens** (**7.08×** full 1,048,576-token context) and **~35 GiB free UMA headroom** per Spark.
- **GB10 unified-memory freeze guard (`memguard.sh`):** Runs on both Sparks, dropping Linux page cache when `MemFree < 6 GiB` and cleanly killing the container if `MemAvailable < 10 GiB` to prevent GB10 UMA freezes.
- **Persistent compile caches & P-core pinning:** Mounts `~/.cache/qwen4-vllm` (`triton`, `flashinfer`, `vllm`) and pins to Cortex-X925 performance cores (`--cpuset-cpus 5-9,15-19`).

## Quick Start

### Prerequisites

- **2× NVIDIA DGX Spark (GB10)** linked over QSFP ConnectX-7 (`enp1s0f0np0`) with Docker + NVIDIA Container Toolkit (or **1× DGX Spark** for `--single` mode)
- `huggingface_hub` CLI (`hf` or `huggingface-cli`)
- ~58 GB free disk per Spark for the FP8 model (`57 GB`) + DFlash2 drafter (`754 MB`), plus ~27 GB for `vllm/vllm-openai:qwen4`
- For 2× Spark `TP=2`: passwordless SSH from head Spark to worker Spark

### 1. Clone and download models

```bash
git clone https://github.com/claidler/qwen4-35b-a3b-dgx-spark
cd qwen4-35b-a3b-dgx-spark

# 2x DGX Spark (downloads on head and mirrors to worker):
# Default: official Qwen/Qwen4-35B-A3B-FP8 + RadixArk DFlash2 drafter
WORKER_HOST=<worker-ip> ./download.sh

# Optional: abliterated variant (slugger2333/Qwen4-35B-A3B-FP8-Abliterated) + DFlash2 drafter
WORKER_HOST=<worker-ip> ./download.sh --abliterated
```

For a single DGX Spark, omit `WORKER_HOST`:

```bash
./download.sh                 # official model + DFlash2
./download.sh --abliterated   # optional abliterated model + DFlash2
```

### 2. Launch

#### 2× DGX Spark `TP=2` over RoCEv2 (recommended, port `8000`)

```bash
# Official Qwen/Qwen4-35B-A3B-FP8 (default, dflash2-4bit profile)
WORKER_HOST=<worker-ip> ./start.sh

# Optional: abliterated variant (slugger2333/Qwen4-35B-A3B-FP8-Abliterated)
WORKER_HOST=<worker-ip> ./start.sh --abliterated

# Optional: switch quantization tier
WORKER_HOST=<worker-ip> ./start.sh --fp8exp      # native FP8 routed experts
WORKER_HOST=<worker-ip> ./start.sh --lossless    # 100% untouched FP8 weights + DFlash2
```

`start.sh` automatically SHA-256-verifies `overlay/SHA256SUMS`, syncs `overlay/` and `memguard.sh` to `WORKER_HOST`, auto-detects RoCEv2 IPv4 addresses and GID indices on `enp1s0f0np0`, and starts both ranks.

> If your SSH host differs from the QSFP interface or your NIC uses a different name, override `HEAD_IC`, `WORKER_IC`, `IFACE`, or `HCA` explicitly (see [Options & Overrides](#options--overrides)).

#### 1× DGX Spark `TP=1` fallback (port `8000`)

```bash
./start.sh --single                  # official model, disk-offloaded Engram, 262K ctx
./start.sh --single --abliterated    # abliterated variant
```

### 3. Verify & Query

```bash
WORKER_HOST=<worker-ip> ./status.sh

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-4",
    "messages": [{"role": "user", "content": "What is 17 * 24?"}],
    "reasoning_effort": "low"
  }'
```

To stop:

```bash
WORKER_HOST=<worker-ip> ./stop.sh   # 2x Spark TP=2
./stop.sh                             # 1x Spark TP=1
```

## Benchmarks (2× DGX Spark `TP=2`, 1M context, FP8 KV)

Measured on **2× NVIDIA DGX Spark (GB10)** over dual-rail ConnectX-7 RoCEv2 with `vllm/vllm-openai:qwen4` (`0.1.dev26393+gf247de72b`), `max_model_len=1048576`, `gpu_memory_utilization=0.65`, GPU-sharded Engram, and FP8 KV cache (`T=0`, deterministic `bench_qwen4.py`; measured on the FP8 checkpoint, whose architecture, shapes, and quantization layout are identical between `Qwen/Qwen4-35B-A3B-FP8` and `slugger2333/Qwen4-35B-A3B-FP8-Abliterated`):

| Config / Profile | Target Quant | Spec Decode | c=1 No-Think | c=1 Think | c=2 Agg | c=4 Agg | Step | KV Pool |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Stock TP=1 baseline (`262K`) | None (FP8) | MTP-1 | 44.9 | 42.4 | 72.4 | 102.1 | 42.1 ms | — |
| Round 1 `TP=2` (`B8`) | None (FP8) | MTP-2 | 82.8 | 73.3 | 142.2 | 213.7 | 29.5 ms | 6.1M |
| `R2-1b` (lossless) | None (FP8) | MTP-2 + NVFP4 draft head | 103.2 | 97.0 | 162.3 | 255.1 | 24.5 ms | 6.1M |
| `R2-3` | NVFP4 trunk, native FP8 experts | MTP-2 + NVFP4 draft head | 122.1 | 108.5 | 195.8 | 306.3 | 20.4 ms | 6.5M |
| `R2-4` | NVFP4 trunk + MXFP4 experts | MTP-2 + NVFP4 draft head | 134.4 | 120.0 | 215.4 | 357.3 | 18.2 ms | 7.1M |
| `R2-5c` | NVFP4 trunk/shared + MXFP4 exp + FP8 head | MTP-2 (shared FP8 head) | 133.4 | 127.3 | 226.1 | 367.5 | 17.6 ms | 7.8M |
| **`dflash2-lossless`** (`R2-6a`) | None (100% untouched FP8) | **DFlash2 (`k=7`)** | **134.1** | **119.5** | **173.2** | **281.9** | 32.4 ms | 6.4M |
| **`dflash2-fp8exp`** (`R2-6d`) | NVFP4 trunk/shared + native FP8 exp + FP8 head | **DFlash2 (`k=7`)** | **171.5** | **123.8** | **255.1** | **377.4** | 25.6 ms | 6.5M |
| **`dflash2-4bit` (default, `R2-6b`)** | **NVFP4 trunk/shared + MXFP4 exp + FP8 head** | **DFlash2 (`k=7`)** | **209.5** | **177.9** | **296.7** | **474.5** | **21.4 ms** | **7.43M** |

*(All speeds in tok/s. At `c=4`, `dflash2-4bit` delivers `121–134 tok/s` per stream—faster per stream at 4 concurrent requests than Round 1 was at 1 stream.)*

### Long-Context & Quality Verification (`dflash2-4bit`)

- **43.1K long context:** **6,001 tok/s** cold prefill, **205.2 tok/s** decode (`needle=PASS`), warm multi-turn **0.34 s TTFT** / **164–234 tok/s** (`needle77=PASS`)
- **Quality gauntlet (`eval_quality.py`):** Math **6/6**, MMLU **4/4**, Python `merge_intervals` execution **PASS**, tool-calling **PASS**, all reasoning levels (`none` / `low` / `high` / `xhigh`) **PASS**, **0** repetition loops
- **Warm engine init:** `~98 s` (`40 s` model load + online quant + CUDA graph capture) with persistent `~/.cache/qwen4-vllm`

Run the included benchmark and quality scripts yourself:

```bash
python3 bench_qwen4.py --url http://127.0.0.1:8000 --model qwen-4 --label my-run
python3 eval_quality.py --url http://127.0.0.1:8000 --model qwen-4
```

## Options & Overrides

| Flag / Env Var | Default | Description |
|---|---|---|
| `--official` | *(default)* | Serve `Qwen/Qwen4-35B-A3B-FP8` (`$HOME/models/Qwen4-35B-A3B-FP8`) |
| `--abliterated` / `--uncensored` | off | Serve `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` |
| `--profile` / `PROFILE` | `dflash2-4bit` | `dflash2-4bit` (`--4bit`), `dflash2-fp8exp` (`--fp8exp`), or `dflash2-lossless` (`--lossless`) |
| `--single` | off | Run 1× Spark `TP=1` (also used automatically if `WORKER_HOST` is unset) |
| `WORKER_HOST` | *(unset)* | SSH hostname or IP of 2nd Spark (enables 2× Spark `TP=2`) |
| `WORKER_USER` | *(SSH default)* | SSH username on worker Spark |
| `HEAD_IC` / `WORKER_IC` | *(auto from `IFACE`)* | ConnectX-7 RoCEv2 IPv4 addresses for head and worker |
| `IFACE` | `enp1s0f0np0` | ConnectX-7 network interface for NCCL/Gloo/RoCE |
| `HCA` | `rocep1s0f0,roceP2p1s0f0` | Dual-rail RDMA HCA list |
| `MODEL_DIR` / `DFLASH_DIR` | `$HOME/models/...` | Override local checkpoint directories |
| `SERVED` | `qwen-4` | `--served-model-name` exposed on the OpenAI API |
| `PORT` / `HOST_IP` | `8000` / `0.0.0.0` | API listen port and bind address |
| `GPU_UTIL` / `MAX_LEN` | `0.65` / `1048576` (`TP=2`) | `--gpu-memory-utilization` and `--max-model-len` (`0.62` / `262144` in `TP=1`) |
| `KV_DTYPE` / `BLOCK_SIZE` | `fp8` / `2304` | KV cache dtype and DFlash2-aligned block size |
| `ENGRAM_MODE` | `gpu` (`TP=2`) / `disk` (`TP=1`) | Engram table placement: `gpu`, `ram`, or `disk` |
| `CPUSET` | `5-9,15-19` | Cortex-X925 P-core affinity (`""` to disable) |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Tested against `vllm 0.1.dev26393+gf247de72b` (`sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`) |

## Credits & License

Apache-2.0 (`LICENSE`). See [`NOTICE.md`](NOTICE.md) for full attribution:

- **Target model:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (default) / [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (`--abliterated` option)
- **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) ([z-lab/dflash](https://github.com/z-lab/dflash))
- **DFlash2 tap & `lm_head` quant patches:** [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast) and [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)
- **Inference engine:** [vLLM](https://github.com/vllm-project/vllm)
