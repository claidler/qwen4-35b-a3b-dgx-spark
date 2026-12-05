# Notices

This repository is licensed under the Apache License 2.0 (`LICENSE`).

## vLLM

`overlay/` and `patches/` contain modified files derived from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0, copyright the vLLM contributors), targeting `vllm/vllm-openai:qwen4` (`vllm 0.1.dev26393+gf247de72b`, manifest digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`):

- `overlay/config.py` (`vllm/model_executor/models/config.py`): **modified**. Adds `"dflash"` to `Qwen4ExpForConditionalGenerationConfig`'s allowed speculative decoding methods.
- `overlay/model.py` (`vllm/models/qwen4_exp/nvidia/model.py`): **modified**. Adds `EagleModelMixin` / `SupportsEagle3` DFlash2 auxiliary hidden-state taps at `Qwen4ExpDecoderLayer`'s attention input, and passes `quant_config` through to `ParallelLMHead` so load-time `quantization_config.targets` can quantize `lm_head`.

## Community Patches

- `patches/qwen4-dflash2-taps.patch` and `patches/qwen4-lm-head-quant.patch`: taken from [`extra2byte/qwen4-fast`](https://github.com/extra2byte/qwen4-fast) (Apache-2.0).
- The DFlash2 tap placement and speculative-method whitelist follow the community diff `patches/qwen4_dflash2_taps.diff` from [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) (Apache-2.0).

## Models (not redistributed)

- **Default model:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) by the Qwen team (Apache-2.0).
- **Optional abliterated alternative:** [`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`](https://huggingface.co/slugger2333/Qwen4-35B-A3B-FP8-Abliterated) (Apache-2.0; enabled with `--abliterated` / `--uncensored`).
- **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk (exported via SGLang SpecForge / [z-lab/dflash](https://github.com/z-lab/dflash)).
