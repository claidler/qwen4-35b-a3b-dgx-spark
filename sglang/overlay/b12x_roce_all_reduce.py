# SPDX-License-Identifier: Apache-2.0
"""RoCEnante SGLang adapter for b12x one-shot RoCE collectives (multi-node DGX Spark TP).

Enabled with ``SGLANG_ENABLE_ROCE_ALLREDUCE=1`` for tensor-parallel groups whose
ranks span nodes; single-node groups keep their existing backends.
"""

from __future__ import annotations

import logging
import os
import re
import socket
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

REQUIRED_B12X_ROCE_API_VERSION = 1


def _parse_byte_size(value: str) -> int:
    match = re.fullmatch(r"\s*([+-]?\d+)\s*([kmgt]?i?b?)?\s*", value.lower())
    if match is None:
        raise ValueError(f"invalid byte size: {value!r}")
    mult = {
        "": 1,
        "b": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "kib": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "mib": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "gib": 1 << 30,
        "t": 1 << 40,
        "tb": 1 << 40,
        "tib": 1 << 40,
    }
    return int(match.group(1)) * mult[match.group(2) or ""]


def _roce_max() -> str:
    return os.environ.get("SGLANG_ROCE_ALLREDUCE_MAX_SIZE", "2MB")


def _gather_max() -> str:
    return os.environ.get("SGLANG_ROCE_ALLGATHER_MAX_SIZE", "16MB")


def _all_same_node(group: ProcessGroup) -> bool:
    world_size = dist.get_world_size(group=group)
    hosts: list[str | None] = [None] * world_size
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return len(set(hosts)) <= 1


class B12xRoceAllReduce:
    """Route eligible tensor-parallel all-reduces to ``b12x.comm.roce``."""

    backend_name = "B12X_ROCENANTE"

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._runtime = None
        self._plan = None
        self._plan_ready = False
        self._announced = False
        self._announced_gather = False

        if self.world_size <= 1:
            return
        if _all_same_node(group):
            logger.info("RoCEnante skipped: group is single-node.")
            return

        reason, limits = self._local_capability()
        verdict = self._exchange_vote(reason, limits)
        if verdict is not None:
            logger.warning("RoCEnante disabled on every rank: %s", verdict)
            return
        assert limits is not None
        max_size, max_gather = limits

        from b12x.comm import roce

        try:
            self._runtime = roce.AllReduce.from_exchange_group(
                exchange_group=group,
                device=device,
                max_size=max_size,
                max_gather_bytes=max_gather,
            )
        except Exception as exc:
            logger.warning("RoCEnante initialization failed: %s", exc)
            return

        try:
            hosts: list[str | None] = [None] * self.world_size
            dist.all_gather_object(hosts, socket.gethostname(), group=self.group)
            query = roce.query_from_runtime(
                self._runtime,
                surface="AllReduce.all_reduce",
                call={"dtypes": ("bfloat16", "float16", "float32")},
                topology="roce_rdma",
                peer_hosts=hosts,
            )
            self._plan = roce.plan(query, runtime=self._runtime)
        except Exception as exc:
            logger.warning("RoCEnante plan failed: %s", exc)
            self._runtime.close()
            self._runtime = None
            return

        self.disabled = False
        if self.rank == 0:
            logger.info(
                "Using RoCEnante (b12x one-shot RoCE collectives): world=%d, hcas=%s, "
                "all-reduce max=%d bytes, all-gather shard max=%d bytes.",
                self.world_size,
                ",".join(self._runtime.hca_names),
                max_size,
                max_gather,
            )

    def _local_capability(self) -> tuple[str | None, tuple[int, int] | None]:
        try:
            from b12x.comm import roce
        except ImportError as exc:
            return f"b12x.comm.roce is not importable: {exc}", None
        api = getattr(roce, "API_VERSION", None)
        if api != REQUIRED_B12X_ROCE_API_VERSION:
            needed = REQUIRED_B12X_ROCE_API_VERSION
            return f"b12x.comm.roce API version {api}, adapter needs {needed}", None
        if not roce.is_supported(self.device):
            return "needs an integrated GPU with an active RDMA device", None
        try:
            limits = (
                _parse_byte_size(_roce_max()),
                _parse_byte_size(_gather_max()),
            )
        except Exception as exc:
            return f"invalid RoCEnante size limit: {exc}", None
        return None, limits

    def _exchange_vote(
        self, reason: str | None, limits: tuple[int, int] | None
    ) -> str | None:
        votes: list[tuple[str | None, tuple[int, int] | None]] = [
            (None, None)
        ] * self.world_size
        dist.all_gather_object(votes, (reason, limits), group=self.group)
        failures = [f"rank {i}: {r}" for i, (r, _) in enumerate(votes) if r]
        if failures:
            return "; ".join(failures)
        reference = votes[0][1]
        differing = [
            f"rank {i}: {lim}" for i, (_, lim) in enumerate(votes) if lim != reference
        ]
        if differing:
            return (
                f"size limits differ across ranks (rank 0: {reference}; "
                + "; ".join(differing)
                + ")"
            )
        return None

    def _prepare_plan(self) -> None:
        if self._plan_ready:
            return
        from b12x.comm.roce._preparation import prepared_call
        from b12x.preparation import PreparationRequest, prepare_default

        probe = torch.zeros(4096, dtype=torch.bfloat16, device=self.device)
        prepare_default(
            PreparationRequest(
                name="sglang.roce.all_reduce",
                plan=self._plan,
                prepare_call=lambda state: prepared_call(state, inp=probe),
            )
        )
        self._plan_ready = True

    def check_health(self) -> None:
        if not self.disabled and self._runtime is not None:
            self._runtime.check_health()

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return not self.disabled and self._runtime.should_allreduce(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_ar(inp):
            return None
        if not self._announced:
            self._announced = True
            log = logger.info if self.rank == 0 else logger.debug
            log(
                "RoCEnante all-reduce is live: first routed all-reduce is %d bytes "
                "(%s); NCCL remains the fallback above %s.",
                inp.numel() * inp.element_size(),
                str(inp.dtype).replace("torch.", ""),
                _roce_max(),
            )
        if not self._plan_ready and not torch.cuda.is_current_stream_capturing():
            self._prepare_plan()
        return self._runtime.all_reduce(inp, plan=self._plan)

    def should_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        return not self.disabled and self._runtime.should_all_gather(inp, dim)

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        if not self._announced_gather:
            self._announced_gather = True
            log = logger.info if self.rank == 0 else logger.debug
            log(
                "RoCEnante all-gather is live: first routed shard is %s %s along dim %d.",
                tuple(inp.shape),
                str(inp.dtype).replace("torch.", ""),
                dim,
            )
        if not self._plan_ready and not torch.cuda.is_current_stream_capturing():
            self._prepare_plan()
        return self._runtime.all_gather(inp, dim=dim, plan=self._plan)

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        if self.disabled:
            yield
            return
        self._prepare_plan()
        with self._runtime.capture(stream=stream):
            yield

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self.disabled = True
