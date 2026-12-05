# Notices

This repository is licensed under the Apache License 2.0 (`LICENSE`).

## vLLM

`overlay/` and `patches/` contain modified files derived from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0, copyright the vLLM contributors), targeting `vllm/vllm-openai:qwen4` (`vllm 0.1.dev26393+gf247de72b`, manifest digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`):

- `overlay/config.py` (`vllm/model_executor/models/config.py`): **modified**. Adds `"dflash"` to `Qwen4ExpForConditionalGenerationConfig`'s allowed speculative decoding methods.
- `overlay/model.py` (`vllm/models/qwen4_exp/nvidia/model.py`): **modified**. Adds `EagleModelMixin` / `SupportsEagle3` DFlash2 auxiliary hidden-state taps at `Qwen4ExpDecoderLayer`'s attention input, and passes `quant_config` through to `ParallelLMHead` so load-time `quantization_config.targets` can quantize `lm_head`.
- `overlay/low_latency_gemm.py` (`vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`): **modified**. Adds GB10 (SM121) tuned BF16 skinny GEMM plans for Qwen4-35B-A3B (`K=2048` and HC `256×8192`), interpolates intermediate row counts `M=1..16`, and covers FP8/ModelOpt-excluded BF16 `ParallelLMHead` (toggleable via `QWEN4_SKINNY_GEMM=0`).
- `overlay/dflash_utils.py` (`vllm/v1/worker/gpu/spec_decode/dflash/utils.py`): **modified**. Optionally creates an online-quantized (`nvfp4`/`fp8`) drafter-only copy of an unquantized BF16 `target_lm_head` via `QWEN4_DFLASH_DRAFT_HEAD` (used in `dflash2-lossless` so target verification stays untouched BF16).

## FlashInfer

- `overlay/cake_jit.py` & `overlay/cake_build.json` (`flashinfer/experimental/cake_qsa_nvfp4/`): **modified** (Apache-2.0, FlashInfer contributors). Maps compute capability `(12, 1)` (GB10) to the SM120 `mma.sync` Cake QSA NVFP4 KV kernel and redirects the prebuilt `sm_120a` AOT paths so FlashInfer JIT-compiles them for `sm_121a` when `--nvfp4-kv` is passed.

## Community Patches

- `patches/qwen4-dflash2-taps.patch` and `patches/qwen4-lm-head-quant.patch`: taken from [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast) (Apache-2.0).
- The DFlash2 tap placement and speculative-method whitelist follow the community diff `patches/qwen4_dflash2_taps.diff` from [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) (Apache-2.0).
- Spark host tuning (`vm.compaction_proactiveness=0`), rootless `dd iflag=nocache` shard eviction, SM121 Cake QSA NVFP4 JIT wiring, GB10 Qwen4-35B skinny BF16 GEMM configs, and drafter-only `lm_head` quantization ideas informed by [`myllmbox/qwen4-35B-A3B-recipe`](https://github.com/myllmbox/qwen4-35B-A3B-recipe).

## Models (not redistributed)

- **Default model:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) by the Qwen team (Apache-2.0).
- **Optional abliterated alternative:** [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (Apache-2.0; enabled with `--abliterated` / `--uncensored`).
- **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk (exported via SGLang SpecForge / [z-lab/dflash](https://github.com/z-lab/dflash)).
