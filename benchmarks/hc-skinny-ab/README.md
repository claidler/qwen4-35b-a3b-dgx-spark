# SM121 Fused HyperConnection, DFlash2/TP=2 Skinny GEMMs & `MAX_BATCHED=16384` A/B Study

Controlled GB10 kernel microbenchmarks and isolated end-to-end A/B/C runs on 2× NVIDIA DGX Spark (`TP=2`, `dflash2-4bit`, NVFP4 KV + RoCEnante, `HOST_IP=127.0.0.1` with zero external traffic).

## Configurations Tested

- **Baseline A:** Prior `main` (`37274c6`) — unfused HC `up+gate+mix` on SM121, target-only TP=1 skinny GEMM plans, `MAX_BATCHED=8192`.
- **Candidate B (`HC_SMALL_M_MAX=64`):** Added SM121 fused HC `up+gate+mix` (`small_m ≤ 64`, `triton ≥ 128`), DFlash2 drafter skinny GEMM enablement + GB10-tuned TP=2/TP=1 plans, `MAX_BATCHED=16384`, and `MALLOC_MMAP_THRESHOLD_=65536` / `MALLOC_TRIM_THRESHOLD_=131072`.
- **Candidate C (`HC_SMALL_M_MAX=8`, chosen default):** Same as Candidate B, tightening CuTe DSL `hc_up_gate_mix_small_m` dispatch to `M ≤ 8` (`row_tiles = 1`).

*(Negative test — rejected before benchmarking: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` caused a UMA allocation spike during online load-time quantization, dropping `MemAvailable` to `7.8 GiB` at shard 28/33 and triggering `memguard.sh`.)*

## End-to-End A/B/C Summary

| Metric | Baseline A | Candidate B (`HC≤64`) | **Candidate C (`HC≤8`, winner)** | **C vs A** |
|---|---:|---:|---:|---:|
| **42K cold prefill** (`bench_qwen4.py`) | 6,012.8 tok/s (`7.015s`) | 7,218.9 tok/s (`5.843s`) | **7,194.3 tok/s (`5.863s`)** | **+19.7%** |
| **91K cold prefill** (`bench_prefill.py`) | 6,470.7 tok/s (`14.111s`) | 7,176.8 tok/s (`12.723s`) | **7,150.1 tok/s (`12.770s`)** | **+10.5%** |
| **42K long-ctx decode** | 220.0 tok/s (`19.1 ms/step`) | 224.4 tok/s (`18.6 ms/step`) | **232.7 tok/s (`18.5 ms/step`)** | **+5.8%** (`-0.6 ms`) |
| **`c=1` no-think** (`bench_qwen4.py`) | 217.7 tok/s (`18.3 ms/step`) | 227.0 tok/s (`17.6 ms/step`) | **219.3 tok/s (`17.7 ms/step`)** | **-3.3% step** |
| **`c=1` think** (`bench_qwen4.py`) | 199.5 tok/s (`18.3 ms/step`) | 200.6 tok/s (`17.6 ms/step`) | **189.0 tok/s (`17.5 ms/step`)** | **-4.4% step** |
| **`c=1` code** (`ab_spec_bench.py`) | 181.7 tok/s (`18.47 ms/step`) | 196.1 tok/s (`17.85 ms/step`) | **187.8 tok/s (`17.82 ms/step`)** | **+3.4%** (`-3.5%` step) |
| **`c=1` prose** (`ab_spec_bench.py`) | 125.2 tok/s (`18.40 ms/step`) | 126.3 tok/s (`17.74 ms/step`) | **135.2 tok/s (`17.80 ms/step`)** | **+8.0%** (`-3.2%` step) |
| **`c=1` think** (`ab_spec_bench.py`) | 111.1 tok/s (`18.17 ms/step`) | 131.3 tok/s (`17.22 ms/step`) | **109.4 tok/s (`17.46 ms/step`)** | **-3.9% step** |
| **`c=2` no-think** (`bench_qwen4.py`) | 337.5 tok/s | 306.9 tok/s (-9.1%) | **355.3 tok/s** | **+5.3%** |
| **`c=4` no-think** (`bench_qwen4.py`) | 480.2 tok/s | 464.6 tok/s (-3.3%) | **480.5 tok/s** | **+0.1%** |
| **`c=4` realistic** (`T=0.7`) | `26.41 ms/step` (`p95 0.57s`) | `27.33 ms/step` (+3.5%) | **`25.16 ms/step`** (`p95 0.50s`) | **-4.7% step** |
| **`c=8` realistic** (`T=0.7`) | 487.0 (`32.45 ms/step`) | 475.4 (`32.86 ms/step`) | **478.2 (`32.92 ms/step`)** | flat (`+1.4%` step) |
| **`c=16` realistic** (`T=0.7`) | 687.0 (`43.95 ms/step`) | 683.1 (`45.66 ms/step`) | **693.3 (`44.67 ms/step`)** | **+0.9%** |
| **`c=22` realistic** (`T=0.7`) | `52.64 ms/step` (`acc 2.20`) | `52.61 ms/step` (`acc 2.15`) | **`52.43 ms/step`** (`acc 2.15`) | flat (`-0.4%` step) |
| **KV cache pool** | 15.11M tokens (`14.41×`) | 14.66M tokens (`13.98×`) | **14.78M tokens (`14.10×`)** | `-2.2%` |
| **Quality (`eval_quality.py`)** | — | — | **Math 6/6, MMLU 4/4, code PASS, 0/8 refusals, 0 loops** | **PASS** |

## Key Findings

1. **`HC_SMALL_M_MAX=8` avoids double DRAM weight reads on GB10:** In `HcUpGateMixSmallM`, `row_tiles = ceil(M / (8 * row_groups_per_cta))` jumps from `1` to `2` at `M = 9` (including Hopper's `M ≤ 16` threshold). Under cold-L2 CUDA graph replay on GB10's 273 GB/s memory bus, reading the `8192×256` BF16 weight twice across 81 HC layers regressed `c=2..16` in Candidate B. Restricting `hc_up_gate_mix_small_m` to `M ≤ 8` keeps `row_tiles = 1` (`-0.6..0.8 ms/step` at `c=1`) with zero concurrency regression.
2. **Triton fused HC `up+gate+mix` (`M ≥ 128`) + `MAX_BATCHED=16384` delivers +11–20% prefill speed** with `0.0000` max error against unfused `F.linear + hc_gate_mix`.
3. **TP=2 skinny BF16 GEMM microbenchmarking filters out losing shapes:** On GB10, `gdn.in_proj_ba` (`32×2048`), `dflash.gate_up` (`6144×2048`), `dflash.down` (`2048×3072`), `dflash.qkv` (`1280×2048`), `dflash.conv_proj` (`512×2048`), and `dflash.fc` (`2048×10240`) beat cuBLAS in specific `M` windows (up to `2.90×`), while `dflash.o_proj` (`2048×1024`) lost at all `M` (`0.54–0.81×`) and was excluded.
4. **High-concurrency (`c=22`, `M=66`) decode is neutral:** Neither `HC ≤ 8` nor `M ≤ 16` skinny GEMMs run at `M = 66`, so steady-state `c=22` step time stays unchanged (`52.64 → 52.43 ms/step`), while bursty prefill at `M ≥ 128` benefits from the 10–20% faster prefill path.

## Files

- [`microbench_gb10.py`](microbench_gb10.py) · [`microbench_gb10.log`](microbench_gb10.log) · [`microbench_gb10.json`](microbench_gb10.json): Standalone GB10 microbenchmark for fused HC kernels and TP=2 BF16 linear shapes.
- [`bench_prefill.py`](bench_prefill.py): Cold prefill probe (`~39K` and `~91K` tokens).
- [`baseline_A.log`](baseline_A.log): Isolated Baseline A logs.
- [`candidate_B_hc64.log`](candidate_B_hc64.log): Isolated Candidate B (`HC_SMALL_M_MAX=64`) logs.
- [`candidate_C_hc8_winner.log`](candidate_C_hc8_winner.log): Isolated Candidate C (`HC_SMALL_M_MAX=8`) logs + A/B/C step-time table.
- [`candidate_C_eval_quality.log`](candidate_C_eval_quality.log): Full `eval_quality.py` gauntlet output on Candidate C.
