# SPDX-License-Identifier: Apache-2.0
"""SM120 sparse GQA prefill for 16 query heads, 2 KV heads, and head_dim 256."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HEAD_SHAPES = ((16, 2), (8, 1))
_HEAD_DIM = 256
# Match Triton's BLOCK_N=16 regime (>512 total query rows on non-H20 GPUs).
_MIN_PREFILL_ROWS = 513
_MAX_SEQLEN = 1 << 20

# Measured on SM120: 16 single-warp CTAs per SM, L1-cached K/V gather, 2 KB smem/warp.
_MIN_BLOCKS = 16
_AHEAD = 0
_CACHE_L1 = True
_WARPS = 1


@cache_once
def _jit_sparse_gqa_prefill_sm120_module(kv_heads: int = 2) -> Module:
    l1 = "true" if _CACHE_L1 else "false"
    return load_jit(
        "sparse_gqa_prefill_sm120",
        f"{_MIN_BLOCKS}_{_AHEAD}_{l1}_{_WARPS}_kv{kv_heads}",
        cuda_files=["attention/sparse_gqa_prefill_sm120.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sparse_gqa_prefill_sm120::run<{_MIN_BLOCKS}, {_AHEAD}, {l1}, {_WARPS}, {kv_heads}>",
            )
        ],
    )


def _is_bf16_heads(tensor: torch.Tensor, heads: int) -> bool:
    return (
        tensor.ndim == 3
        and tensor.shape[1:] == (heads, _HEAD_DIM)
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


def can_use_sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> bool:
    """Return whether the SM120 sparse GQA prefill kernel supports these operands."""
    if not (
        q.is_cuda
        and (current_arch().is_sm(12, 0) or current_arch().is_sm(12, 1))
        and not torch.compiler.is_compiling()
        and q.ndim == 3
        and k.ndim == 3
        and v.ndim == 3
        and (q.shape[1], k.shape[1]) in _SUPPORTED_HEAD_SHAPES
        and _is_bf16_heads(q, q.shape[1])
        and _is_bf16_heads(k, k.shape[1])
        and _is_bf16_heads(v, k.shape[1])
    ):
        return False
    rows = q.shape[0]
    kv_heads = k.shape[1]
    sequences = cu_seqlens.numel() - 1
    return (
        rows >= _MIN_PREFILL_ROWS
        and 0 < max_seqlen_k <= _MAX_SEQLEN
        and 0 < sequences <= (65535 // kv_heads)
        and k.shape[0] == rows
        and v.shape[0] == rows
        and indices.ndim == 2
        and indices.shape[0] == rows
        and 1 <= indices.shape[1] <= (1 << 31) - 1
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and cu_seqlens.ndim == 1
        and cu_seqlens.dtype == torch.int64
        and cu_seqlens.is_contiguous()
        and k.data_ptr() % 16 == 0
        and v.data_ptr() % 16 == 0
        and q.data_ptr() % 4 == 0
        and indices.data_ptr() % 4 == 0
        and cu_seqlens.data_ptr() % 8 == 0
        and k.device == v.device == indices.device == cu_seqlens.device == q.device
    )


def sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bit-identical SM120 drop-in for ``sparse_gqa_fwd_interface_triton`` on fresh prefills."""
    out = torch.empty_like(q)
    _jit_sparse_gqa_prefill_sm120_module(int(k.shape[1])).run(
        q, k, v, out, indices, cu_seqlens, float(scale), int(max_seqlen_k)
    )
    return out
