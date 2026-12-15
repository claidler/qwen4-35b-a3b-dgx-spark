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
3. **Load-Time Online W4A16 NVFP4 Quantization (Humming SM121 Dense + Marlin MoE)** (`overlay/online_qwen4_quant.py`, `overlay/fp8.py`, `overlay/sm121/srt/models/dflash.py`, `overlay/sm121/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py`):
   - **Humming SM121 (`humming.tune.sm121`, PDL + Stream-K)** for all 186 dense NVFP4 linears + `lm_head` (`SGLANG_QWEN4_DENSE_BACKEND=humming`, bit-equivalent W4A16 `rel=0.005`), eliminating Marlin's `M=64` tile cliff (`lm_head` `1.59 → 0.93 ms`, total dense `6.46 → 3.92 ms` at `M=66`, `1.97 → 1.72 ms` at `M=6`).
   - Target BF16 trunk (170 linears: GDN, QSA, indexer, shared expert) → NVFP4 Humming SM121
   - Target FP8 MoE experts (40 layers × 256 experts) → NVFP4 Marlin (~5s on GPU), with `block_size_m=16` at `M≥56` + `moe_topk_sum` (`-0.75 ms` at `c=22`) while preserving `nvfp4_moe_lowm_sm120` at `c=1`
   - Target `ParallelLMHead` (`124160 × 2048` per rank) → NVFP4 Humming SM121 at load time (shared cleanly by target verify & DFlash2 draft CUDA graphs)
   - `DFlash2DraftModel` (`fc`, `o_proj`, `mlp.gate_up_proj`, `mlp.down_proj`, 16 linears, ~252 MB → 63 MB/rank) → NVFP4 Humming SM121 while keeping `qkv_proj` BF16 for fused context KV materialization
4. **SM121-Unlocked 12-PR Upstream Performance Stack** (`overlay/sm121/`):
   - Backported 34 files from SGLang's Dec 6–14 `qwen4` SM120 PRs (`#55370`–`#58047`) and unlocked SM121 `(12, 1)` gates (`hc_boundary_sm120`, `hc_mix_sm120`, `sm120_pdl_gemv`, `qsa_fp4_sparse_decode`, `fused_sigmoid_gating_recurrent`).
   - Generalized `nvfp4_moe_lowm_sm120` to TP=2 (`kInter=256` alongside `512`) and `sparse_gqa_prefill_sm120` to TP=2 (`kKvHeads=1, kQueryHeads=8`).
   - Preserved SM121 safety exclusion on `_resolve_trtllm_sparse_decode` (broken on GB10).
5. **Zero-Sync Overlap Scheduling + Grouped-Head Split-KV Draft Attention + Instant Prefix Cache**:
   - `--speculative-draft-attention-backend triton` flips the entire cluster to `needs_cpu_seq_lens=False`, eliminating a `14.7 ms` `Stream.synchronize()` barrier and hiding Python launch overhead behind GPU execution.
   - `overlay/sm121/kernels/ops/attention/verify_mla.py` + `overlay/sm121/srt/layers/attention/triton_backend.py` unlock grouped-head split-KV attention (`verify_shared_kv_fwd`, `BLOCK_H=8`, causal + `sliding_window=2048`) for DFlash2 draft (`HQ=8, HKV=1, D=128`), cutting 5-layer draft attention by **8.5×** (`3.59 → 0.42 ms` at `c=22`, `0.70 → 0.15 ms` at `c=1`).
   - `--hybrid-cache-checkpoints-level 3 --mamba-track-interval 64` aligns Mamba checkpoints with `page_size=64` for instant prefix cache hits (`long-warm t2` TTFT `7.995s → 0.112–0.115s`).
   - `overlay/qwen4_exp_overrides.py` allows `--kv-cache-dtype fp4_e4m3_block16` alongside DFlash2 `--speculative-draft-kv-cache-dtype bf16`.
6. **GDN ReplaySSM Spec-Verify + Batch-Size-Adaptive Uniform DFlash2 Width (Draft + Target)** (`start.sh`, `overlay/sm121/srt/model_executor/runner/decode_cuda_graph_runner.py`, `overlay/sm121/srt/speculative/dflash_worker_v2.py`, `overlay/sm121/srt/layers/attention/hybrid_linear_attn_backend.py`):
   - `--enable-linear-replayssm-spec` (`LINEAR_REPLAYSSM_SPEC=1`, `MAMBA_SSM_DTYPE=bfloat16`) replaces per-step full `[vlen, 16, 128, 128]` intermediate GDN state snapshots (`1.04 GB/step` across 30L) and post-verify state scatter copies (`0.69 GB/step`) with a compact circular ring (`181 MB`), cutting 30-layer GDN verify+commit from `~10.5 ms` → `1.12 ms` at `c=22` (`-5.8 ms/step` live end-to-end).
   - `SGLANG_DFLASH_DYNAMIC_VERIFY="1-2:6,3-10:4,11-32:3"` captures both target verify and draft CUDA graph buckets at the optimal width per concurrency (`k=5` for `bs=1..2`, `k=3` for `bs=3..10`, `k=2` for `bs=11..32`).
   - Safe DFlash CUDA optimizations enabled: `SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=1`, `SGLANG_OPT_DFLASH_COMMIT_METADATA=1`, `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1`, `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1` (`AUX_GRAPH` / `AUX_OVERLAP` remain off).

## A/B Benchmark Results (`salt=sglang-ab-v1`, 2× DGX Spark TP=2)

Model: `Qwen/Qwen4-35B-A3B-FP8` (default) or `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (`--abliterated`) + `RadixArk/Qwen4-35B-A3B-Dflash2`. All A/B JSONs in [`../benchmarks/sglang-ab/results/`](../benchmarks/sglang-ab/results/) (measured on the abliterated variant; identical architecture & weights layout).

> **Note on `ab_spec_bench.py` `c=4`/`c=8`:** SGLang's Qwen4 chat template places `"Reasoning effort is set to off/medium."` at token 9, so `ab_spec_bench.py`'s `reasoning_effort="none"` warmup does not warm the `medium` system prefix until after `c=8` (whereas vLLM's template only differs at the prompt suffix). The **True-Warm** columns show apples-to-apples cached-prefix `c=4..22` with matching `reasoning_effort="medium"`.

| Metric | `vllm_A` (4bit + dyn 5→3→2 + RoCEnante) | `sglang_B0` (stock + RoCEnante) | `sglang_B15` (all-NVFP4 Marlin + shared-KV draft) | **`sglang_B16`** (all-NVFP4 + Humming SM121 + ReplaySSM-spec) | **B16 True-Warm** (matching prefix) |
|---|---:|---:|---:|---:|---:|
| `c=1` no-think (`bench_qwen4`) | **226.6** | 124.1 | 199.2 | **217.8** (pk **233.8**) | — |
| `c=1` think (`bench_qwen4`) | 163.7 | 130.2 | **217.2** | 165.3 (ab_spec **134.2**, pk **142.3**) | — |
| `c=1` code (`ab_spec_bench`) | **203.3** | 121.0 | 194.6 | **195.8** (pk **204.0**) | — |
| `c=1` prose (`ab_spec_bench`) | 144.5 | 85.6 | **152.9** | **144.7** (pk **146.7**) | — |
| `c=2` no-think agg | **324.5** | 198.8 | 286.1 | **292.8** | — |
| `c=4` no-think agg | **489.3** | 316.2 | 419.0 | **442.6** | — |
| `long-cold` 42.2K prefill | **7,517 p/s** (5.61s) | 5,586 | 5,229 (8.07s) | 5,372 (7.89s) | — |
| `long-cold` 42.2K decode | 216.9 | 123.2 | 215.9 | **232.9** (`needle=True`, **+7.4%**) | — |
| `long-warm` t2 TTFT / decode | 0.119s / 186.9 | 7.273s / 114.2 | 0.115s / 192.8 | **0.114s / 202.0** (**+8.1%**) | — |
| `long-warm` t3 TTFT / decode | 0.142s / **258.6** | 3.454s / 139.1 | 0.134s / 240.0 | **0.126s** / 246.0 | — |
| `c=4` realistic (`T=0.7`) | 276.0 (p95 0.54s) | 131.6 | 318.6 (warm, p95 0.16s) | **297.8–314.8** (p95 0.26s) | **303.3** (p95 **0.12s**, **4.5× lower TTFT**) |
| `c=8` realistic (`T=0.7`) | 470.5 (p95 0.26s) | 197.6 | 450.9 (warm, p95 0.21s) | **442.0–463.4** (p95 0.24s) | **477.9** (p95 **0.14s**, **beats vLLM!**) |
| `c=16` realistic (`T=0.7`) | **679.3** (p95 0.33s) | 347.2 | 651.4 (warm, p95 0.35s) | **672.8** (p95 0.38s) | **664.7** (p95 **0.20s**, **1.65× lower TTFT**) |
| `c=22` realistic (`T=0.7`) | **836.6** (med 41.8, p95 0.44s) | 388.6 | 747.1 (warm, med 35.4) | **786.9–797.6** (pk **1,034.9**, p95 **0.41s**) | med **42.2/stream** (**beats vLLM per-stream!**) |
| KV pool / UMA headroom | ~1.3M / ~22 GiB | — | 5.81M / 25 & 21 GiB | **4.23M / 24 GiB head, 21 GiB worker** | — |
| Quality (`eval_quality.py`) | 6/6, 4/4, PASS | — | 6/6, 4/4, PASS | **6/6, 4/4, PASS (0/16 ref/loop)** | — |

## Usage

```bash
# Default winning preset (B16: 100% NVFP4 — Humming SM121 dense + Marlin MoE bsm=16,
# ReplaySSM-spec GDN verify, SM121 stack + shared-KV draft, dynamic 1-2:6,3-10:4,11-32:3, 32MB RoCEnante)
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
