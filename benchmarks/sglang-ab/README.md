# SGLang vs vLLM A/B Benchmark Sweep (`B0`–`B16`)

Controlled A/B campaign porting and tuning `Qwen4-35B-A3B-FP8` + `DFlash2` on **SGLang** (`lmsysorg/sglang:qwen4`, TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2) against the tuned **vLLM** baseline (`vllm_A`) on 2× NVIDIA DGX Spark (GB10, SM121), using shared benchmark salt `sglang-ab-v1` (and `b16_truewarm` for the final B16 true-warm verification).

For the full production recipe, overlay architecture, and launch commands, see [`sglang/README.md`](../../sglang/README.md).

## Headline Results

- **`sglang_B16` (Production Default):** All-NVFP4 (Humming SM121 dense + Marlin MoE `bsm=16`), ReplaySSM-spec GDN verify, SM121 kernel stack, grouped-head split-KV DFlash2 draft attention, dynamic verify `1-2:6,3-10:4,11-32:3`, 32 MB RoCEnante all-gather. Beats `vllm_A` on 42.2K long-context cold decode (`232.9` vs `216.9` tok/s, **+7.4%**), warm turn-2 decode (`202.0` vs `186.9` tok/s, **+8.1%**), true-warm `c=4`/`c=8` throughput (`303.3` / `477.9` vs `276.0` / `470.5` tok/s) with **1.65–4.5× lower p95 TTFT**, and `c=22` per-stream median (`42.2` vs `41.8` tok/s), while passing `eval_quality.py` 100% (`math=6/6`, `mmlu=4/4`, `code=PASS`, `0/16` refusals/loops).
- **`sglang_B15` (Think-Mode Champion):** All-NVFP4 Marlin + grouped-head split-KV draft. Hit **`217.2` tok/s** on `c=1` think (`bench_qwen4.py`), **+32.7%** over `vllm_A` (`163.7` tok/s), and **`152.9` tok/s** on `c=1` prose (`ab_spec_bench.py`), also passing `eval_quality.py` 100%.
- **Where vLLM still wins:** `vllm_A` retains the lead on 42.2K cold prefill (`7,517` vs `5,372` tok/s), `c=1` no-think median (`226.6` vs `217.8` tok/s, though B16 peaks at `233.8`), `c=2`/`c=4` no-think (`324.5`/`489.3` vs `292.8`/`442.6`), and `c=22` aggregate (`836.6` vs `786.9` tok/s).

| Metric | `vllm_A` (baseline) | `sglang_B0` (stock + RoCE) | `sglang_B15` (think champ) | **`sglang_B16`** (prod default) | **B16 True-Warm** |
|---|---:|---:|---:|---:|---:|
| `c=1` no-think (`bench_qwen4`) | **226.6** | 124.1 | 199.2 | 217.8 (pk **233.8**) | — |
| `c=1` think (`bench_qwen4`) | 163.7 | 130.2 | **217.2** (+32.7%) | 165.3 | — |
| `c=1` code (`ab_spec_bench`) | **203.3** | 121.0 | 194.6 | 195.8 (pk **204.0**) | 186.9 |
| `c=1` prose (`ab_spec_bench`) | 144.5 | 85.6 | **152.9** | 144.7 | 134.2 |
| `c=1` think (`ab_spec_bench`) | 130.9 | 72.6 | 114.2 | **134.2** (pk **142.3**) | 114.8 |
| `42.2K` cold prefill | **7,517 p/s** (5.61s) | 5,586 (7.55s) | 5,229 (8.07s) | 5,372 (7.89s) | — |
| `42.2K` cold decode | 216.9 | 123.2 | 215.9 | **232.9** (+7.4%) | — |
| `long-warm t2` TTFT / decode | 0.119s / 186.9 | 7.273s / 114.2 | 0.115s / 192.8 | **0.114s / 202.0** (+8.1%) | — |
| `c=4` realistic (`T=0.7`) | 276.0 (p95 0.54s) | 131.6 | 318.6 (warm, 0.16s) | 297.8 (p95 0.26s) | **303.3** (p95 **0.12s**) |
| `c=8` realistic (`T=0.7`) | 470.5 (p95 0.26s) | 197.6 | 450.9 (warm, 0.21s) | 442.0 (p95 0.24s) | **477.9** (p95 **0.14s**) |
| `c=16` realistic (`T=0.7`) | **679.3** (p95 0.33s) | 347.2 | 651.4 (warm, 0.35s) | 672.8 (p95 0.38s) | 664.7 (p95 **0.20s**) |
| `c=22` realistic (`T=0.7`) | **836.6** (med 41.8) | 388.6 | 747.1 (warm, med 37.7) | 786.9 (med 40.1) | 768.5 (med **42.2**) |

## Sweep Progression (`B0`–`B16`)

`B7` was aborted during experimental `AUX_GRAPH`/`AUX_OVERLAP` capture and never benchmarked, so the sweep comprises `vllm_A` plus 16 SGLang runs (`B0`–`B6`, `B8`–`B16`):

| Run | Key Change | Console Log | Structured JSONs |
|---|---|---|---|
| `vllm_A` | Tuned vLLM baseline (4-bit + dynamic `5→3→2` + RoCEnante) | [`vllm_A.log`](vllm_A.log) | [`bench`](results/vllm_A_bench.json) · [`spec`](results/vllm_A_spec.json) |
| `sglang_B0` | Stock SGLang lossless + DFlash2 `block_size=6` + NVFP4 KV + RoCEnante | [`sglang_B0.log`](sglang_B0.log) | [`bench`](results/sglang_B0_bench.json) · [`spec`](results/sglang_B0_spec.json) |
| `sglang_B1` | Load-time 4-bit NVFP4 target (`ONLINE_QUANT=4bit`, no SM121 stack) | [`sglang_B1.log`](sglang_B1.log) | [`bench`](results/sglang_B1_bench.json) · [`spec`](results/sglang_B1_spec.json) |
| `sglang_B2` | 12-PR SM121 kernel stack + TP=2 `nvfp4_moe_lowm` + NVFP4 `lm_head` | [`sglang_B2.log`](sglang_B2.log) | [`bench`](results/sglang_B2_bench.json) · [`spec`](results/sglang_B2_spec.json) |
| `sglang_B3` | Quantize 16 DFlash2 draft linears to NVFP4 Marlin | [`sglang_B3.log`](sglang_B3.log) | [`bench`](results/sglang_B3_bench.json) · [`spec`](results/sglang_B3_spec.json) |
| `sglang_B4` | `--speculative-draft-attention-backend triton` (zero-sync overlap) | [`sglang_B4.log`](sglang_B4.log) | [`bench`](results/sglang_B4_bench.json) · [`spec`](results/sglang_B4_spec.json) |
| `sglang_B5` | Fixed `block_size=8` + Triton GDN prefill | [`sglang_B5.log`](sglang_B5.log) | [`bench`](results/sglang_B5_bench.json) · [`spec`](results/sglang_B5_spec.json) |
| `sglang_B6` | Fixed `block_size=4` | [`sglang_B6.log`](sglang_B6.log) | [`bench`](results/sglang_B6_bench.json) · [`spec`](results/sglang_B6_spec.json) |
| `sglang_B8` | Dynamic verify `1-2:6,3-6:4,7-32:3` + `mamba_track_interval=64` + `DEFER_PLAIN_GATHER` | [`sglang_B8.log`](sglang_B8.log) | [`bench`](results/sglang_B8_bench.json) · [`spec`](results/sglang_B8_spec.json) |
| `sglang_B9` | Dynamic verify on both draft + target CUDA graphs + DFlash CUDA opts | [`sglang_B9.log`](sglang_B9.log) | [`bench`](results/sglang_B9_bench.json) · [`spec`](results/sglang_B9_spec.json) |
| `sglang_B10` | Dynamic verify `1-2:6,3-6:4,7-12:3,13-32:2` (`k=1` at `c=16..22`, regressed) | [`sglang_B10.log`](sglang_B10.log) | [`bench`](results/sglang_B10_bench.json) · [`spec`](results/sglang_B10_spec.json) |
| `sglang_B11` | Dynamic verify `1-2:6,3-32:4` + `SGLANG_ROCE_ALLGATHER_MAX_SIZE=32MB` | [`sglang_B11.log`](sglang_B11.log) | [`bench`](results/sglang_B11_bench.json) · [`spec`](results/sglang_B11_spec.json) |
| `sglang_B12` | Dynamic verify `1-2:6,3-10:4,11-32:3` + 32 MB RoCE all-gather | [`sglang_B12.log`](sglang_B12.log) | [`bench`](results/sglang_B12_bench.json) · [`spec`](results/sglang_B12_spec.json) |
| `sglang_B13` | Grouped-head split-KV DFlash2 draft attention (`verify_shared_kv_fwd`) | [`sglang_B13.log`](sglang_B13.log) | [`bench`](results/sglang_B13_bench.json) · [`spec`](results/sglang_B13_spec.json) |
| `sglang_B14` | Shared-KV draft + MXFP4 Marlin MoE experiment (removed in `8a15414`) | [`sglang_B14.log`](sglang_B14.log) | [`bench`](results/sglang_B14_bench.json) · [`spec`](results/sglang_B14_spec.json) |
| `sglang_B15` | Shared-KV draft + all-NVFP4 Marlin MoE (**think-mode champion**) | [`sglang_B15.log`](sglang_B15.log) | [`bench`](results/sglang_B15_bench.json) · [`spec`](results/sglang_B15_spec.json) |
| **`sglang_B16`** | **Humming SM121 NVFP4 dense + ReplaySSM-spec GDN + MoE `bsm=16` (production default)** | [`sglang_B16.log`](sglang_B16.log) | [`bench`](results/sglang_B16_bench.json) · [`spec`](results/sglang_B16_spec.json) · [`warm`](results/sglang_B16_spec_warm.json) |

## Files

- [`ab_spec_bench.py`](ab_spec_bench.py): Concurrency & speculative-decoding benchmark harness (`c=1` `code`/`prose`/`think` at `T=0`, realistic `c=4..22` at `T=0.7` with shared ~3.5K system prefix).
- `results/*_bench.json`: Raw JSON outputs from `bench_qwen4.py` (`c=1` no-think/think, `c=2`/`c=4` no-think, 42.2K cold/warm long-context, tool-call check).
- `results/*_spec.json` & `results/sglang_B16_spec_warm.json`: Raw JSON outputs from `ab_spec_bench.py` (35 JSON files total across `vllm_A` and `B0`–`B16`).
- `vllm_A.log`, `sglang_B0.log`–`sglang_B6.log`, `sglang_B8.log`–`sglang_B16.log`: Sanitized console run logs capturing `bench_qwen4.py`, `ab_spec_bench.py`, true-warm `c=4..22` passes, `eval_quality.py` gauntlets, UMA memory headroom, and SGLang server decode-batch telemetry where recorded.
