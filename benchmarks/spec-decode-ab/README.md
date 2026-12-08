# DFlash2 Speculative Decoding & Concurrency A/B Sweep

Controlled A/B evaluation of DFlash2 speculative depth (`num_speculative_tokens`), dynamic batch-size scheduling (`num_speculative_tokens_per_batch_size`), and `MAX_SEQS` on 2× NVIDIA DGX Spark (`TP=2`, `dflash2-4bit`, NVFP4 KV + RoCEnante).

All tested configurations use lossless block verification (`rejection_sample_method: "block"`), preserving the exact target token distribution.

## Summary Results

Measured with [`ab_spec_bench.py`](ab_spec_bench.py):
- `c=1` buckets: deterministic (`T=0.0`, 2 reps × 512 tokens) across high-acceptance coding (`code`), technical prose (`prose`), and reasoning (`think`, `reasoning_effort=low`).
- `c=4, 8, 16, 22` buckets: realistic stochastic workload (`T=0.7`, `reasoning_effort=low`, ~3.5K shared system prefix + unique prompts, 384 max tokens), reproducing ~2.65–2.70 mean acceptance length and ~95% prefix cache hit rate.

| Config | `MAX_SEQS` | `c=1` code | `c=1` prose | `c=1` think | `c=4` agg | `c=8` agg | `c=16` agg | `c=22` agg | `c=22` p95 TTFT | Raw Log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline `k=7`** | 16 | **208.1** | 124.6 | 109.4 | 243.7 | 368.9 | 547.9 | 488.9 | 10.26s | [`baseline_k7_ms16.json`](baseline_k7_ms16.json) |
| `static k=5` | 16 | 205.4 | 135.3 | 108.1 | 265.0 | 412.7 | 610.5 | 561.2 | 9.16s | [`static_k5_ms16.json`](static_k5_ms16.json) |
| `static k=4` | 16 | 188.7 | 134.7 | 116.5 | 270.0 | 445.9 | 639.0 | 601.8 | 8.06s | [`static_k4_ms16.json`](static_k4_ms16.json) |
| `static k=3` | 16 | 185.5 | 131.8 | 117.4 | 275.7 | 471.1 | 682.8 | 618.4 | 7.90s | [`static_k3_ms16.json`](static_k3_ms16.json) |
| `static k=2` | 16 | 158.2 | 130.5 | 115.8 | 290.2 | 468.2 | **710.9** | 614.3 | 8.12s | [`static_k2_ms16.json`](static_k2_ms16.json) |
| `static k=3` | 32 | 183.9 | **140.4** | **126.0** | 292.0 | 465.0 | 708.0 | 785.2 | 0.59s | [`static_k3_ms32.json`](static_k3_ms32.json) |
| `static k=2` *(fixed salt)* | 32 | 155.3 | 127.7 | 119.9 | 276.7 | 471.4 | 670.6 | 820.6 | 0.56s | [`p3_static_k2_ms32.json`](p3_static_k2_ms32.json) |
| `dyn 5→3→2` *(run 1 / fixed salt)* | 32 | 186.0 / 201.6 | 128.4 / 128.5 | 109.9 / 108.8 | 271.4 / 279.6 | 465.8 / 462.0 | 687.5 / 684.8 | **842.2** / 817.6 | 0.61s / **0.54s** | [`dyn_k5_3_2_ms32.json`](dyn_k5_3_2_ms32.json) · [`p3_dyn_k5_3_2_ms32.json`](p3_dyn_k5_3_2_ms32.json) |
| `dyn 7→4→3→2` *(fixed salt)* | 32 | 207.9 | 138.8 | 109.5 | 259.4 | 467.5 | 666.8 | 799.6 | 0.70s | [`p3_dyn_k7_4_3_2_ms32.json`](p3_dyn_k7_4_3_2_ms32.json) |
| `dyn 5→3→2→1` *(fixed salt)* | 32 | 187.7 | 131.9 | 112.7 | **293.3** | **481.9** | 669.7 | 775.8 | 0.57s | [`p3_dyn_k5_3_2_1_ms32.json`](p3_dyn_k5_3_2_1_ms32.json) |
| **`dyn 5→3→2` (chosen default)** | **32** | **195.0** *(pk 209.3)* | **129.9** | **113.5** | **280.1** *(+15%)* | **468.8** *(+27%)* | **703.5** *(+28%)* | **827.1** *(+69%)* | **0.54s** *(-95%)* | [`winner_dyn_k5_3_2_ms32.json`](winner_dyn_k5_3_2_ms32.json) |

Standard `bench_qwen4.py` output for the chosen default is saved in [`bench_qwen4_winner.json`](bench_qwen4_winner.json).

## Key Findings

1. **Optimal high-concurrency depth is `k=2`:** Under realistic stochastic concurrency (`c=8..22`), per-position acceptance falls below 10% from position 4 onward; verifying 7 draft tokens wastes target compute. Dropping to `k=2` maximizes throughput, while dropping further to `k=1` regresses (`818–842 → 776 tok/s` at `c=22`) because position 1 retains ~40% acceptance.
2. **Dynamic batch-size scheduling (`[[1,2,5],[3,6,3],[7,32,2]]`) avoids the single-stream trade-off:** It matches static `k=2` at `c=16..22` while avoiding static `k=2`'s `-25%` regression on high-acceptance single-stream coding (`195–205` vs `155 tok/s`).
3. **Raising `MAX_SEQS` from `16` to `32` removes queuing stalls at `c=22`:** With lower `k` (`22 × 3 = 66` tokens/step vs `16 × 8 = 128` baseline), all 22 requests decode concurrently, cutting p95 TTFT from `10.26s → 0.54s` while maintaining ~30 GiB free UMA memory per Spark and a 15.02M-token KV pool.

## Reproducing

```bash
python3 benchmarks/spec-decode-ab/ab_spec_bench.py \
  --url http://127.0.0.1:8000 \
  --model qwen-4 \
  --label my_run \
  --salt ab-final-v1 \
  --json-out my_run.json
```
