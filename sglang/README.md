# Qwen4-35B-A3B-FP8 + DFlash2 on 2× NVIDIA DGX Spark (SGLang TP=2 A/B Kit)

Controlled A/B port of all DGX Spark (GB10, SM121) Qwen4-35B-A3B inference learnings from vLLM to SGLang (`lmsysorg/sglang:qwen4`, TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2).

## What Was Transferred & Built

1. **GB10 UMA & Dual-Rail RoCEv2 Discipline** (`start.sh`, `memguard.sh`, `tune-host.sh`):
   - `cpuset=5-9,15-19`, `MALLOC_MMAP_THRESHOLD_=65536`, `MALLOC_TRIM_THRESHOLD_=131072`, `TORCH_CUDA_ARCH_LIST=12.1a`, `FLASHINFER_CUDA_ARCH_LIST=12.1a`
   - Rootless `dd iflag=nocache` shard page-cache eviction pre-boot and every 5s via `memguard.sh`
   - Dual-rail ConnectX-7 RoCEv2 (`rocep1s0f0,roceP2p1s0f0`, auto GID probe, all 14 `NCCL_*` vars)
   - Persistent caches under `~/.cache/qwen4-sglang/{triton,flashinfer,sglang,b12x-roce,b12x}`
2. **RoCEnante (`b12x.comm.roce`) All-Reduce & All-Gather** (`overlay/b12x_roce_all_reduce.py`, `overlay/parallel_state.py`):
   - One-shot RoCEv2 all-reduce (≤ 2 MB) and vocab all-gather (≤ 32 MB via `SGLANG_ROCE_ALLGATHER_MAX_SIZE=32MB`) wired directly into SGLang's TP `GroupCoordinator`.
3. **Load-Time Online W4A16 NVFP4 Marlin Quantization** (`overlay/online_qwen4_quant.py`, `overlay/fp8.py`, `overlay/sm121/srt/models/dflash.py`):
   - Target BF16 trunk (170 linears: GDN, QSA, indexer, shared expert) → NVFP4 Marlin
   - Target FP8 MoE experts (40 layers × 256 experts) → NVFP4 Marlin (~5s on GPU)
   - Target `ParallelLMHead` (`124160 × 2048` per rank) → NVFP4 Marlin at load time (shared cleanly by target verify & DFlash2 draft CUDA graphs)
   - `DFlash2DraftModel` (`fc`, `o_proj`, `mlp.gate_up_proj`, `mlp.down_proj`, 16 linears, ~252 MB → 63 MB/rank) → NVFP4 Marlin while keeping `qkv_proj` BF16 for fused context KV materialization
4. **SM121-Unlocked 12-PR Upstream Performance Stack** (`overlay/sm121/`):
   - Backported 34 files from SGLang's Dec 6–14 `qwen4` SM120 PRs (`#55370`–`#58047`) and unlocked SM121 `(12, 1)` gates (`hc_boundary_sm120`, `hc_mix_sm120`, `sm120_pdl_gemv`, `qsa_fp4_sparse_decode`, `fused_sigmoid_gating_recurrent`).
   - Generalized `nvfp4_moe_lowm_sm120` to TP=2 (`kInter=256` alongside `512`) and `sparse_gqa_prefill_sm120` to TP=2 (`kKvHeads=1, kQueryHeads=8`).
   - Preserved SM121 safety exclusion on `_resolve_trtllm_sparse_decode` (broken on GB10).
5. **Zero-Sync Overlap Scheduling + Grouped-Head Split-KV Draft Attention + Instant Prefix Cache**:
   - `--speculative-draft-attention-backend triton` flips the entire cluster to `needs_cpu_seq_lens=False`, eliminating a `14.7 ms` `Stream.synchronize()` barrier and hiding Python launch overhead behind GPU execution.
   - `overlay/sm121/kernels/ops/attention/verify_mla.py` + `overlay/sm121/srt/layers/attention/triton_backend.py` unlock grouped-head split-KV attention (`verify_shared_kv_fwd`, `BLOCK_H=8`, causal + `sliding_window=2048`) for DFlash2 draft (`HQ=8, HKV=1, D=128`), cutting 5-layer draft attention by **8.5×** (`3.59 → 0.42 ms` at `c=22`, `0.70 → 0.15 ms` at `c=1`).
   - `--hybrid-cache-checkpoints-level 3 --mamba-track-interval 64` aligns Mamba checkpoints with `page_size=64` for instant prefix cache hits (`long-warm t2` TTFT `7.995s → 0.112–0.115s`).
   - `overlay/qwen4_exp_overrides.py` allows `--kv-cache-dtype fp4_e4m3_block16` alongside DFlash2 `--speculative-draft-kv-cache-dtype bf16`.
6. **Batch-Size-Adaptive Uniform DFlash2 Width (Draft + Target) & Safe CUDA Opts** (`overlay/sm121/srt/model_executor/runner/decode_cuda_graph_runner.py`, `overlay/sm121/srt/speculative/dflash_worker_v2.py`, `overlay/sm121/srt/layers/attention/hybrid_linear_attn_backend.py`):
   - `SGLANG_DFLASH_DYNAMIC_VERIFY="1-2:6,3-10:4,11-32:3"` captures both target verify and draft CUDA graph buckets at the optimal width per concurrency (`k=5` for `bs=1..2`, `k=3` for `bs=3..10`, `k=2` for `bs=11..32`).
   - Safe DFlash CUDA optimizations enabled: `SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=1`, `SGLANG_OPT_DFLASH_COMMIT_METADATA=1`, `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1`, `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1` (`AUX_GRAPH` / `AUX_OVERLAP` remain off).

## A/B Benchmark Results (`salt=sglang-ab-v1`, 2× DGX Spark TP=2)

Model: `Qwen/Qwen4-35B-A3B-FP8` (default) or `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (`--abliterated`) + `RadixArk/Qwen4-35B-A3B-Dflash2`. All A/B JSONs in [`../benchmarks/sglang-ab/results/`](../benchmarks/sglang-ab/results/) (measured on the abliterated variant; identical architecture & weights layout).

> **Note on `ab_spec_bench.py` `c=4`/`c=8`:** SGLang's Qwen4 chat template places `"Reasoning effort is set to off/medium."` at token 9, so `ab_spec_bench.py`'s `reasoning_effort="none"` warmup does not warm the `medium` system prefix until after `c=8` (whereas vLLM's template only differs at the prompt suffix). The **True-Warm** columns show apples-to-apples cached-prefix `c=4..22` with matching `reasoning_effort="medium"`.

| Metric | `vllm_A` (4bit + dyn 5→3→2 + RoCEnante) | `sglang_B0` (stock + RoCEnante) | `sglang_B12` (dyn `6→4→3`, serial draft) | `sglang_B14` (+shared-KV draft + MXFP4 MoE) | **`sglang_B15`** (default: +shared-KV draft + NVFP4 MoE) | **B15 True-Warm** (matching prefix) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` no-think (`bench_qwen4`) | **226.6** | 124.1 | 189.8 | **200.7** | **199.2** (pk 203.2) | — |
| `c=1` think (`bench_qwen4`) | 163.7 | 130.2 | 200.4 | 164.4 | **217.2** (pk **219.8**, **+32.7%**) | — |
| `c=1` code (`ab_spec_bench`) | **203.3** | 121.0 | **198.9** | 169.8 | **194.6** (pk **201.1**) | — |
| `c=1` prose (`ab_spec_bench`) | 144.5 | 85.6 | 134.9 | 137.3 | **152.9** (pk **155.9**, **+5.8%**) | — |
| `c=2` no-think agg | **324.5** | 198.8 | 260.8 | **292.1** | **286.1** | — |
| `c=4` no-think agg | **489.3** | 316.2 | 410.7 | **442.9** | 419.0 | — |
| `long-cold` 42.2K prefill | **7,517 p/s** (5.61s) | 5,586 | 5,245 | 5,308 | 5,229 (8.07s) | — |
| `long-cold` 42.2K decode | 216.9 | 123.2 | 191.7 | **237.7** | **215.9** | — |
| `long-warm` t2 TTFT / decode | 0.119s / 186.9 | 7.273s / 114.2 | **0.113s** / 183.3 | **0.114s / 208.1** | **0.115s / 192.8** | — |
| `long-warm` t3 TTFT / decode | 0.142s / 258.6 | 3.454s / 139.1 | **0.132s** / 215.7 | **0.132s** / 175.1 | **0.134s** / 240.0 | — |
| `c=4` realistic (`T=0.7`) | 276.0 (p95 0.54s) | 131.6 | 188.5 (cold split) | 193.2 (`B14` warm **327.0**) | 205.3 (cold split) | **318.6** (p95 **0.16s**, **+15.4%**) |
| `c=8` realistic (`T=0.7`) | 470.5 (p95 0.26s) | 197.6 | 278.2 (cold split) | 283.9 (`B14` warm **472.4**) | 279.4 (cold split) | **450.9** (p95 **0.21s**) |
| `c=16` realistic (`T=0.7`) | **679.3** (p95 0.33s) | 347.2 | 584.8 | 635.0 (`B14` warm **665.2**) | 614.2 | **651.4** (p95 0.35s) |
| `c=22` realistic (`T=0.7`) | **836.6** (p95 0.44s) | 388.6 | 666.7 | 690.0 (`B14` warm 745.9) | **710.3** | **747.1** (pk **913.5**, p95 **0.42s**) |
| KV pool / UMA headroom | ~1.3M / ~22 GiB | — | 5.78M / 21 GiB | 5.81M / 21 GiB | **5.76M / 21–24 GiB** | — |
| Quality (`eval_quality.py`) | 6/6, 4/4, PASS | — | 6/6, 4/4, PASS | 6/6, 4/4, PASS | **6/6, 4/4, PASS (0/16 ref/loop)** | — |

## Usage

```bash
# Default winning preset (B12: 4-bit target + draft + lm_head, SM121 stack,
# zero-sync triton draft, dynamic draft+target width 1-2:6,3-10:4,11-32:3, 32MB RoCEnante)
WORKER_HOST=<worker-ip> ./start.sh

# Abliterated variant
WORKER_HOST=<worker-ip> ./start.sh --abliterated

# With API key authentication
WORKER_HOST=<worker-ip> API_KEY="<your-key>" ./start.sh --abliterated

# Long-context / max single-stream preset (B5: fixed block=8)
WORKER_HOST=<worker-ip> DFLASH_BLOCK_SIZE=8 DFLASH_DYNAMIC_VERIFY="" ./start.sh

# Status & stop
WORKER_HOST=<worker-ip> ./status.sh
WORKER_HOST=<worker-ip> ./stop.sh
```
