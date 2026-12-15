# SPDX-License-Identifier: Apache-2.0
"""SM120/SM121 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16)."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 2048
TOP_K = 8
MAX_TOKENS = 8
_MAX_ROUTES = MAX_TOKENS * TOP_K


@lru_cache(maxsize=4)
def _module(inter: int = 512) -> Module:
    return load_jit(
        f"nvfp4_moe_lowm_sm120_n{inter}",
        cuda_files=["moe/nvfp4_moe_lowm_sm120.cuh"],
        cuda_wrappers=[("run", "sglang::nvfp4_moe_lowm::run")],
        extra_cuda_cflags=[f"-DNVFP4_MOE_LOWM_INTER={inter}"],
    )


def nvfp4_moe_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert sum [M, 2048] BF16 for M <= 8 tokens (TP=1 inter=512 or TP=2 inter=256)."""
    tokens = x.shape[0]
    inter = int(w2.shape[1] * 16)
    act = torch.empty((_MAX_ROUTES, inter), dtype=torch.bfloat16, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty_like(x)
    _module(inter).run(
        x,
        topk_ids,
        topk_weights,
        w13,
        s13.view(torch.uint8),
        g13,
        w2,
        s2.view(torch.uint8),
        g2,
        act,
        routed,
        out,
        min(tokens * TOP_K, w13.shape[0]),
    )
    return out
