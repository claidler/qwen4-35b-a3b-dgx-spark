# SPDX-License-Identifier: Apache-2.0
"""Load-time online NVFP4 Marlin quantization for Qwen4-35B-A3B-FP8 on DGX Spark.

Transfers the vLLM ``dflash2-4bit`` / ``dflash2-fp8exp`` bandwidth optimization
to SGLang: in Qwen4-35B-A3B-FP8, ~82% of per-step decode weight reads are BF16
trunk projections (``linear_attn``, ``self_attn``, ``shared_expert``, ``lm_head``).

Controlled via ``SGLANG_QWEN4_ONLINE_QUANT``:
  - ``lossless`` (default): no-op (stock Fp8Config behavior).
  - ``fp8exp``:   NVFP4 W4A16 Marlin trunk & shared_expert + native FP8 experts.
  - ``4bit``:     NVFP4 W4A16 Marlin trunk & shared_expert + NVFP4 W4A16 Marlin experts.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Optional

import torch
from torch.nn import Module

from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_moe_nvfp4_layer_for_marlin,
    prepare_nvfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.nvfp4_online import (
    ModelOptNvFp4OnlineFusedMoEMethod,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.utils import log_info_on_rank0

_HUMMING_LOCKS: dict[torch.device, torch.Tensor] = {}
_HUMMING_DENSE_COMPUTE_CONFIG = '{"use_f16_accum": false, "gemm_type": "dense"}'


def get_dense_nvfp4_backend() -> str:
    return os.environ.get("SGLANG_QWEN4_DENSE_BACKEND", "humming").strip().lower()


def _can_use_humming_dense(n: int, k: int, device: torch.device) -> bool:
    if get_dense_nvfp4_backend() != "humming":
        return False
    if device.type != "cuda" or n % 64 != 0 or k % 64 != 0:
        return False
    try:
        cap = torch.cuda.get_device_capability(device)
        if cap[0] < 12:
            return False
        import humming  # noqa: F401
        return True
    except Exception:
        return False


def _get_humming_locks(device: torch.device) -> torch.Tensor:
    locks = _HUMMING_LOCKS.get(device)
    if locks is None:
        sm = torch.cuda.get_device_properties(device).multi_processor_count
        locks = torch.zeros(max(4096, sm * 16), dtype=torch.int32, device=device)
        _HUMMING_LOCKS[device] = locks
    return locks


def _prepare_nvfp4_layer_for_humming(
    layer: Module,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    scale_2: torch.Tensor,
    orig_n: int,
    orig_k: int,
    orig_dtype: torch.dtype,
) -> None:
    from humming.layer import HummingLayerMethod
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    h_wschema = ModeloptNvfp4WeightSchema().to_humming_schema(orig_dtype)
    layer.weight = torch.nn.Parameter(
        qweight.contiguous().view(torch.int32), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scales.contiguous(), requires_grad=False)
    layer.weight_scale_2 = torch.nn.Parameter(
        scale_2.reshape(1).to(torch.float32), requires_grad=False
    )
    layer._humming_meta = HummingLayerMethod.prepare_layer_meta(
        layer,
        shape_n=orig_n,
        shape_k=orig_k,
        weight_schema=h_wschema,
        input_schema=None,
        torch_dtype=orig_dtype,
    )
    HummingLayerMethod.transform_humming_layer(layer)
    layer._humming_locks = _get_humming_locks(layer.weight.device)
    layer.output_size_per_partition = orig_n
    layer.input_size_per_partition = orig_k
    layer.params_dtype = orig_dtype


def _apply_humming_nvfp4_linear(
    layer: Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from humming.forward import humming_forward

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if x2d.shape[0] == 0:
        return x.new_empty((*orig_shape[:-1], layer.output_size_per_partition))
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = humming_forward(
        layer._humming_meta,
        x2d,
        layer.weight,
        layer.weight_scale,
        weight_scale_2=layer.weight_scale_2,
        bias=bias,
        locks=layer._humming_locks,
        compute_config=_HUMMING_DENSE_COMPUTE_CONFIG,
    )
    return out.view(*orig_shape[:-1], out.shape[-1])

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

logger = logging.getLogger(__name__)

_TRUNK_NVFP4_PATTERNS = (
    re.compile(r".*\.linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$"),
    re.compile(r".*\.self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$"),
    re.compile(r".*\.indexer\.index_qk_proj$"),
    re.compile(r".*\.mlp\.shared_expert\.(gate_up_proj|down_proj)$"),
)


def get_online_quant_mode() -> str:
    return os.environ.get("SGLANG_QWEN4_ONLINE_QUANT", "lossless").strip().lower()


def should_quantize_linear_nvfp4(prefix: str) -> bool:
    mode = get_online_quant_mode()
    if mode not in ("4bit", "fp8exp"):
        return False
    if "visual" in prefix or "hyper_connection" in prefix:
        return False
    return any(p.match(prefix) for p in _TRUNK_NVFP4_PATTERNS)


def should_quantize_moe_nvfp4(prefix: str) -> bool:
    if get_online_quant_mode() != "4bit":
        return False
    if "visual" in prefix:
        return False
    return True


def should_quantize_lm_head_nvfp4() -> bool:
    return os.environ.get("SGLANG_QWEN4_LM_HEAD_QUANT", "").strip().lower() == "nvfp4"


def should_quantize_draft_nvfp4() -> bool:
    return os.environ.get("SGLANG_QWEN4_DRAFT_QUANT", "").strip().lower() == "nvfp4"


_DRAFT_NVFP4_PATTERNS = (
    re.compile(r".*\.mlp\.(gate_up_proj|down_proj)$"),
    re.compile(r".*\.self_attn\.o_proj$"),
    re.compile(r"(^|.*\.)fc$"),
)


class OnlineDraftNvFp4QuantConfig:
    """Load-time online NVFP4 Marlin quant_config for DFlash2DraftModel.

    Quantizes fc, o_proj, gate_up_proj, and down_proj (~90% of draft linear
    bytes read every decode step) while leaving qkv_proj BF16 so DFlash2's
    fused context KV materialization stays active.
    """

    def get_quant_method(self, layer: Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase

        if not isinstance(layer, LinearBase):
            return None
        if any(p.match(prefix) for p in _DRAFT_NVFP4_PATTERNS):
            return OnlineNvFp4MarlinLinearMethod(prefix=f"draft.{prefix}")
        return UnquantizedLinearMethod()


class OnlineNvFp4MarlinLmHeadMethod(UnquantizedEmbeddingMethod):
    """Loads BF16 ParallelLMHead normally, then converts to W4A16 NVFP4 Marlin
    during post-load processing (before target & draft CUDA graph capture)."""

    def __init__(self) -> None:
        super().__init__()
        self._quantized = False
        self._backend = "marlin"

    def process_weights_after_loading(self, layer: Module) -> None:
        w = layer.weight.data
        if (
            w.ndim != 2
            or w.dtype not in (torch.bfloat16, torch.float16)
            or w.shape[1] % 16 != 0
        ):
            super().process_weights_after_loading(layer)
            self._quantized = False
            return

        orig_dtype = w.dtype
        orig_n, orig_k = w.shape
        device = w.device
        qweight, scales, scale_2 = _quantize_2d_nvfp4(w)
        del w
        if _can_use_humming_dense(orig_n, orig_k, device):
            _prepare_nvfp4_layer_for_humming(
                layer, qweight, scales, scale_2, orig_n, orig_k, orig_dtype
            )
            self._backend = "humming"
        else:
            layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
            layer.weight_global_scale = torch.nn.Parameter(
                scale_2.reshape(()).to(torch.float32), requires_grad=False
            )
            layer.output_size_per_partition = orig_n
            layer.input_size_per_partition = orig_k
            layer.params_dtype = orig_dtype
            layer.quant_config = _DummyNvFp4QuantConfig()
            prepare_nvfp4_layer_for_marlin(layer)
            self._backend = "marlin"
        self._quantized = True
        log_info_on_rank0(
            logger,
            f"Online NVFP4 ({self._backend}) lm_head quantized at load: ({orig_n}, {orig_k})",
        )

    def apply(
        self,
        layer: Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._quantized:
            return torch.matmul(x, layer.weight.T)
        if self._backend == "humming":
            return _apply_humming_nvfp4_linear(layer, x, bias=bias)
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


def _quantize_2d_nvfp4(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return ModelOptNvFp4OnlineFusedMoEMethod._quantize_weight_nvfp4(weight_bf16)


class _DummyNvFp4QuantConfig:
    group_size = 16


_QUANTIZED_LINEAR_COUNT = 0


class OnlineNvFp4MarlinLinearMethod(UnquantizedLinearMethod):
    """Loads BF16 linear weights normally, then converts to W4A16 NVFP4 Marlin."""

    def __init__(self, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix
        self._quantized = False
        self._backend = "marlin"

    def process_weights_after_loading(self, layer: Module) -> None:
        global _QUANTIZED_LINEAR_COUNT
        w = layer.weight.data
        if (
            w.ndim != 2
            or w.dtype not in (torch.bfloat16, torch.float16)
            or w.shape[1] % 16 != 0
        ):
            super().process_weights_after_loading(layer)
            self._quantized = False
            return

        orig_dtype = w.dtype
        orig_n, orig_k = w.shape
        device = w.device
        qweight, scales, scale_2 = _quantize_2d_nvfp4(w)
        # Drop BF16 weight immediately to keep UMA peak low
        del w
        if _can_use_humming_dense(orig_n, orig_k, device):
            _prepare_nvfp4_layer_for_humming(
                layer, qweight, scales, scale_2, orig_n, orig_k, orig_dtype
            )
            self._backend = "humming"
        else:
            layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
            layer.weight_global_scale = torch.nn.Parameter(
                scale_2.reshape(()).to(torch.float32), requires_grad=False
            )
            layer.output_size_per_partition = orig_n
            layer.input_size_per_partition = orig_k
            layer.params_dtype = orig_dtype
            layer.quant_config = _DummyNvFp4QuantConfig()
            prepare_nvfp4_layer_for_marlin(layer)
            self._backend = "marlin"
        self._quantized = True
        _QUANTIZED_LINEAR_COUNT += 1
        if _QUANTIZED_LINEAR_COUNT in (1, 10, 50, 100, 150, 171, 186, 200) or self.prefix == "draft.fc":
            log_info_on_rank0(
                logger,
                f"Online NVFP4 ({self._backend}) linear count={_QUANTIZED_LINEAR_COUNT} (latest: {self.prefix})",
            )

    def apply(
        self,
        layer: Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._quantized:
            return super().apply(layer, x, bias=bias)
        if self._backend == "humming":
            return _apply_humming_nvfp4_linear(layer, x, bias=bias)
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


class OnlineNvFp4MarlinMoEMethod:
    """Loads block-FP8 MoE weights via Fp8MoEMethod, then converts to W4A16 NVFP4 Marlin."""

    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, fp8_method, prefix: str = "") -> None:
        self._fp8 = fp8_method
        self.prefix = prefix
        self.runner = None
        self.moe_runner_config = None
        self._params_dtype = torch.bfloat16

    def create_moe_runner(self, layer: Module, moe_runner_config) -> None:
        from sglang.srt.layers.moe.moe_runner import MoeRunner

        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def get_moe_runner_backend(self, layer: Module):
        return self.runner.runner_backend

    def get_moe_routing_method_type(
        self, layer: Module, requested_method: Optional[RoutingMethodType]
    ) -> Optional[RoutingMethodType]:
        return requested_method

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self._params_dtype = params_dtype
        self._fp8.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def _convert_fp8_bank_to_nvfp4(
        self,
        w_fp8: torch.Tensor,
        s_inv: torch.Tensor,
        block_size: list[int],
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        E, N, K = w_fp8.shape
        device = w_fp8.device
        q_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device=device)
        s_out = torch.empty(
            (E, N, K // 16), dtype=torch.float8_e4m3fn, device=device
        )
        g_out = torch.empty((E,), dtype=torch.float32, device=device)
        for e in range(E):
            w_bf16 = block_quant_dequant(
                w_fp8[e], s_inv[e], block_size, out_dtype
            )
            q_e, s_e, g_e = _quantize_2d_nvfp4(w_bf16)
            q_out[e].copy_(q_e)
            s_out[e].copy_(s_e)
            g_out[e] = g_e.reshape(())
            del w_bf16, q_e, s_e, g_e
        return q_out, s_out, g_out

    def process_weights_after_loading(self, layer: Module) -> None:
        block_w13 = self._fp8.weight_block_size
        block_w2 = self._fp8.w2_weight_block_size or block_w13
        assert block_w13 is not None, "OnlineNvFp4MarlinMoEMethod requires block-FP8 weights"
        param_dtype = getattr(layer, "params_dtype", self._params_dtype)

        log_info_on_rank0(
            logger,
            f"Online-quantizing FP8 MoE experts -> NVFP4 Marlin ({self.prefix}, E={layer.w13_weight.shape[0]})...",
        )

        w13_q, w13_s, w13_g = self._convert_fp8_bank_to_nvfp4(
            layer.w13_weight.data,
            layer.w13_weight_scale_inv.data,
            list(block_w13),
            param_dtype,
        )
        # Replace w13 immediately to free FP8 memory before converting w2
        del layer.w13_weight
        del layer.w13_weight_scale_inv
        layer.w13_weight = torch.nn.Parameter(w13_q, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_s, requires_grad=False)
        layer.w13_weight_scale_2 = torch.nn.Parameter(w13_g, requires_grad=False)

        w2_q, w2_s, w2_g = self._convert_fp8_bank_to_nvfp4(
            layer.w2_weight.data,
            layer.w2_weight_scale_inv.data,
            list(block_w2),
            param_dtype,
        )
        del layer.w2_weight
        del layer.w2_weight_scale_inv
        layer.w2_weight = torch.nn.Parameter(w2_q, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_s, requires_grad=False)
        layer.w2_weight_scale_2 = torch.nn.Parameter(w2_g, requires_grad=False)

        layer.params_dtype = param_dtype
        layer.moe_runner_config = self.moe_runner_config
        if not hasattr(layer, "intermediate_size_per_partition"):
            num_shards = 2 if self.moe_runner_config.is_gated else 1
            layer.intermediate_size_per_partition = w13_q.shape[1] // num_shards
        prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)

    def apply(
        self,
        layer: Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        expert_map = getattr(layer.dispatcher, "local_expert_mapping", None)
        global_num_experts = (
            layer.dispatcher.num_experts if expert_map is not None else -1
        )
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight,
            w2_qweight=layer.w2_weight,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            is_k_full=True,
            w13_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            w13_bias=getattr(layer, "w13_bias", None),
            w2_bias=getattr(layer, "w2_bias", None),
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )
        runner_output = self.runner.run(dispatch_output, quant_info=quant_info)
        return StandardCombineInput(hidden_states=runner_output.hidden_states)
