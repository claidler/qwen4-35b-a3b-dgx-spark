# Qwen4-35B-A3B on DGX Spark (2× TP=2 RoCEv2)

High-throughput serving recipes for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **2× NVIDIA DGX Spark (GB10, SM121)** over dual-rail 200GbE ConnectX-7 RoCEv2 (`TP=2`), with **[RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding, load-time online NVFP4 quantization, and **RoCEnante** (`b12x` one-shot RoCE all-reduce & all-gather).

Two fully tuned engines live side by side — **SGLang (`sglang/`) is the recommended default** for thinking-heavy, interactive, and long-context multi-turn serving; **vLLM (root `./start.sh`)** remains intact for maximum cold prefill and peak 16–22 stream saturation:

- **Recommended — SGLang ([`sglang/`](sglang/README.md)):** `lmsysorg/sglang:qwen4` + 12-PR SM121-unlocked kernel stack + **100% NVFP4** online W4A16 quantization (**Humming SM121** PDL + Stream-K for all 186 trunk/draft linears & `lm_head`, eliminating Marlin's `M=64` cliff, plus Marlin NVFP4 MoE with `bsm=16` at `M≥56` + `moe_topk_sum`) + **GDN ReplaySSM spec-verify** (`--enable-linear-replayssm-spec`, eliminating per-step intermediate GDN state snapshots & scatter copies) + zero-sync Triton draft overlap with grouped-head split-KV attention (`verify_shared_kv_fwd`, `8.5×` faster draft attention) + batch-size-adaptive draft+target DFlash2 width (`1-2:6,3-10:4,11-32:3`) + Mamba checkpointing (`--hybrid-cache-checkpoints-level 3 --mamba-track-interval 64`) + 32 MiB RoCEnante all-gather. **Faster across `c=1..8`, `42K` long-context (`232.9 tok/s` cold / `0.114s` warm), and `c=22` per-stream (`42.2 tok/s`, steady peak `1,034.9 tok/s`), with 4.23M KV slots and 100% `eval_quality.py` pass.**
- **Alternative — vLLM (root `./start.sh`):** `vllm/vllm-openai:qwen4` + load-time `dflash2-4bit` + SM121 JIT FlashInfer NVFP4 KV cache + fused SM121 HyperConnection `up+gate+mix` + GB10 skinny BF16 GEMM plans + RoCEnante. Faster cold 42K prefill (`7,517` vs `5,372 p/s`) and slightly higher `c=22` aggregate (`836.6` vs `786.9–797.6 tok/s`, using MXFP4 MoE).

Both recipes serve the official **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** by default, with a one-flag `--abliterated` option for [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated).

## SGLang vs vLLM Controlled A/B (2× DGX Spark `TP=2`, 1M Context)

Measured back-to-back on the same 2× DGX Spark cluster (`salt=sglang-ab-v1`, raw JSONs in [`benchmarks/sglang-ab/results/`](benchmarks/sglang-ab/results/)). Quality gauntlet `eval_quality.py` passes 100% on both engines (Math 6/6, MMLU 4/4, coding PASS, tool-calling PASS, 0/16 refusals/loops).

| Metric | **SGLang (`sglang/`, B16 default, all-NVFP4)** | vLLM (`./start.sh`) | Notes |
|---|---:|---:|---|
| **`c=1` no-think (`bench_qwen4`)** | **217.8 tok/s** (pk **233.8**) | **226.6 tok/s** | Effectively tied (B16 peak higher) |
| **`c=1` thinking (`ab_spec_bench`)** | **134.2 tok/s** (pk **142.3**) | 130.9 tok/s | **SGLang +2.5%** (`bench_qwen4`: 165.3–217.2) |
| **`c=1` prose (`ab_spec_bench`)** | **144.7 tok/s** (pk **146.7**) | 144.5 tok/s | Tied |
| **`c=1` coding (`ab_spec_bench`)** | **195.8 tok/s** (pk **204.0**) | **203.3 tok/s** | Tied |
| **`c=4` realistic (`T=0.7`, warm)** | **303.3 tok/s** (`p95 0.12s`) | 276.0 tok/s (`p95 0.54s`) | **SGLang +9.9%, 4.5× lower TTFT** |
| **`c=8` realistic (`T=0.7`, warm)** | **477.9 tok/s** (`p95 0.14s`) | 470.5 tok/s (`p95 0.26s`) | **SGLang +1.6%, 1.9× lower TTFT** |
| **`c=16` realistic (`T=0.7`, warm)** | **672.8 tok/s** (`p95 0.20s`) | **679.3 tok/s** (`p95 0.33s`) | Within 1%, **1.65× lower TTFT** |
| **`c=22` realistic (`T=0.7`)** | **786.9–797.6 tok/s** (med **42.2/s**, pk **1,034.9**) | **836.6 tok/s** (med 41.8/s) | **SGLang higher per-stream**, within 4.6% agg (all-NVFP4) |
| **42K `long-cold` decode** | **232.9 tok/s** (`needle=True`) | 216.9 tok/s | **SGLang +7.4%** |
| **42K `long-warm` t2 TTFT / decode** | **0.114s / 202.0 tok/s** | 0.119s / 186.9 tok/s | **SGLang wins both (+8.1%)** |
| **42K `long-warm` t3 TTFT / decode** | **0.126s** / 246.0 tok/s | 0.142s / **258.6 tok/s** | **SGLang lower TTFT** |
| **42K `long-cold` prefill** | 5,372 p/s (`7.89s`) | **7,517 p/s** (`5.61s`) | vLLM +40% cold prefill |
| **KV cache pool (NVFP4 + FP8 indexer)** | **4.23M tokens** | ~1.3M tokens *(controlled A/B)* | **SGLang 3.3× KV capacity** |
| **UMA headroom** | **24 GiB** head / **21 GiB** worker | ~22–30 GiB | Safe on both |

*(Historical vLLM-only A/B sweeps also remain in [`benchmarks/spec-decode-ab/`](benchmarks/spec-decode-ab/) and [`benchmarks/hc-skinny-ab/`](benchmarks/hc-skinny-ab/).)*

## Quick Start

### Prerequisites

- 2× NVIDIA DGX Spark (GB10) linked via ConnectX-7 QSFP with passwordless SSH, Docker + NVIDIA Container Toolkit, and `huggingface_hub` CLI (`hf` or `huggingface-cli`)
- ~58 GB disk per Spark for the FP8 checkpoint + DFlash2 drafter, plus container image (`lmsysorg/sglang:qwen4` for SGLang or `vllm/vllm-openai:qwen4` for vLLM)

### 1. Download models & tune host (once)

```bash
git clone https://github.com/claidler/qwen4-35b-a3b-dgx-spark
cd qwen4-35b-a3b-dgx-spark

# Official Qwen/Qwen4-35B-A3B-FP8 + DFlash2 (head + worker)
WORKER_HOST=<worker-ip> ./download.sh

# Optional: abliterated variant
WORKER_HOST=<worker-ip> ./download.sh --abliterated

# Disable Linux proactive page compaction (prevents 4-5s GB10 UMA stalls)
WORKER_HOST=<worker-ip> ./tune-host.sh
```

### 2. Launch SGLang (Recommended Default)

```bash
# 2x DGX Spark TP=2 (official FP8, 4-bit NVFP4 + SM121 stack + DFlash2 dynamic 6->4->3 + RoCEnante)
WORKER_HOST=<worker-ip> ./sglang/start.sh

# Abliterated variant
WORKER_HOST=<worker-ip> ./sglang/start.sh --abliterated

# With API key authentication
WORKER_HOST=<worker-ip> API_KEY="<your-key>" ./sglang/start.sh --abliterated

# Status & stop
WORKER_HOST=<worker-ip> ./sglang/status.sh
WORKER_HOST=<worker-ip> ./sglang/stop.sh
```

See [`sglang/README.md`](sglang/README.md) for the complete B0 → B16 progression, architecture notes, and SGLang tuning overrides.

### 3. Alternative: Launch vLLM

```bash
# 2x DGX Spark TP=2 (official FP8, dflash2-4bit + NVFP4 KV default)
WORKER_HOST=<worker-ip> ./start.sh

# Optional: abliterated variant, alternate profile, FP8 KV fallback, or 1x Spark TP=1
WORKER_HOST=<worker-ip> ./start.sh --abliterated
WORKER_HOST=<worker-ip> ./start.sh --fp8exp
WORKER_HOST=<worker-ip> ./start.sh --lossless
WORKER_HOST=<worker-ip> ./start.sh --fp8-kv
./start.sh --single

# Status & stop
WORKER_HOST=<worker-ip> ./status.sh
WORKER_HOST=<worker-ip> ./stop.sh
```

Both `sglang/start.sh` and `./start.sh` sync `overlay/` + `memguard.sh` (GB10 UMA freeze guard) to the worker, evict safetensors from page cache rootlessly during boot (`dd iflag=nocache`), auto-detect RoCEv2 IPs/GIDs on `enp1s0f0np0`, and mount persistent compile caches (`~/.cache/qwen4-sglang` / `~/.cache/qwen4-vllm`).

### 4. Verify & Benchmark

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-4","messages":[{"role":"user","content":"What is 17 * 24?"}],"reasoning_effort":"low"}'

python3 bench_qwen4.py --url http://127.0.0.1:8000 --model qwen-4
python3 eval_quality.py --url http://127.0.0.1:8000 --model qwen-4
python3 benchmarks/sglang-ab/ab_spec_bench.py --url http://127.0.0.1:8000 --model qwen-4 --label run
```

## Key Overrides

### SGLang (`sglang/start.sh`)

| Flag / Env Var | Default | Description |
|---|---|---|
| `--official` / `--abliterated` | `--official` | Select `Qwen/Qwen4-35B-A3B-FP8` or `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` |
| `--4bit` / `--fp8exp` / `--lossless` | `--4bit` | Online W4A16 NVFP4 quantization mode (`ONLINE_QUANT=...`, all-NVFP4 trunk + experts) |
| `DENSE_BACKEND` | `humming` | Dense NVFP4 W4A16 kernel backend (`humming` SM121 PDL+Stream-K or `marlin`) |
| `LINEAR_REPLAYSSM_SPEC` | `1` | ReplaySSM circular ring for GDN spec-verify (eliminates intermediate state snapshots + scatter) |
| `SM121_STACK` | `1` | Mount the 12-PR SM121-unlocked SGLang kernel & runtime stack + grouped-head split-KV draft attention |
| `LM_HEAD_QUANT` / `DRAFT_QUANT` | `nvfp4` / `nvfp4` | Load-time W4A16 NVFP4 `ParallelLMHead` and `DFlash2DraftModel` |
| `DRAFT_ATTN_BACKEND` | `triton` | Zero-sync draft attention (`needs_cpu_seq_lens=False`, hides Python overhead) |
| `DFLASH_DYNAMIC_VERIFY` | `1-2:6,3-10:4,11-32:3` | Batch-size-adaptive draft+target verify width (`k=5→3→2`; empty = fixed `DFLASH_BLOCK_SIZE`) |
| `HYBRID_CKPT_LEVEL` / `MAMBA_TRACK_INTERVAL` | `3` / `64` | Prompt-level Mamba checkpoints aligned to `page_size=64` for instant prefix cache hits |
| `ROCE_ALLREDUCE` / `ROCE_ALLGATHER_MAX_SIZE` | `1` / `32MB` | RoCEnante (`b12x.comm.roce`) one-shot RoCE all-reduce (≤ 2 MB) & vocab all-gather (≤ 32 MB) |
| `KV_DTYPE` / `INDEXER_DTYPE` | `fp4_e4m3_block16` / `fp8_e4m3` | Native Qwen4 NVFP4 KV cache (with BF16 draft KV) + FP8 QSA sparse indexer |
| `WORKER_HOST` / `PORT` / `API_KEY` | *(unset)* / `8000` / *(unset)* | Worker Spark SSH host, listen port, and optional Bearer API key |
| `IMAGE` | `lmsysorg/sglang:qwen4` | Tested on `sglang 0.5.24.dev1` (PyTorch `2.14.1+cu130`, FlashInfer `0.7.4`) |

### vLLM (`./start.sh`)

| Flag / Env Var | Default | Description |
|---|---|---|
| `--official` / `--abliterated` | `--official` | Select `Qwen/Qwen4-35B-A3B-FP8` or `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` |
| `--4bit` / `--fp8exp` / `--lossless` | `--4bit` | Select quantization profile (`PROFILE=...`) |
| `--nvfp4-kv` / `--fp8-kv` | `--nvfp4-kv` | SM121 JIT FlashInfer NVFP4 KV (`BLOCK_SIZE=1344`, default) or FP8 KV fallback (`BLOCK_SIZE=2304`) |
| `--single` | off | Run 1× Spark `TP=1` |
| `SKINNY_GEMM` / `DFLASH_SKINNY` / `HC_FUSED_UP` | `1` / `1` / `1` | GB10 skinny BF16 GEMM plans and fused SM121 HyperConnection `up+gate+mix` |
| `ROCE_ALLREDUCE` / `MAX_SEQS` / `SPEC_JSON` | `1` / `32` / `5→3→2` | RoCEnante one-shot RoCE all-reduce, max concurrency, and dynamic DFlash2 schedule |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Tested on `vllm 0.1.dev26393+gf247de72b` |

## Credits & License

Apache-2.0 (`LICENSE`). See [`NOTICE.md`](NOTICE.md) for full attribution:

- **Models:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (default), [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (`--abliterated`), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Inference engines & kernels:** [SGLang](https://github.com/sgl-project/sglang) (`lmsysorg/sglang:qwen4`), [vLLM](https://github.com/vllm-project/vllm) (`vllm/vllm-openai:qwen4`), [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
- **Overlays, collectives & Spark recipes:** [`local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x) (RoCEnante), [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast), [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark), [`myllmbox/qwen4-35B-A3B-cluster-recipe`](https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe)
