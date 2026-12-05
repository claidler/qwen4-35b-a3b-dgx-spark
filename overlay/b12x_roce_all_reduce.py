# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RoCEnante vLLM adapter (limits read from the environment).

RoCEnante: adapter for the b12x one-shot RoCE collectives (multi-node DGX Spark TP).

Thin shim: capability voting, construction, and size gating live here; the
protocol lives in ``b12x.comm.roce``.  Enabled with
``VLLM_ENABLE_ROCE_ALLREDUCE=1`` for tensor-parallel groups whose ranks span
nodes; single-node groups keep their existing backends.

Contract with the runtime (``b12x.comm.roce.API_VERSION`` ==
``REQUIRED_B12X_ROCE_API_VERSION``):

- Every rank parses the size limits and checks the API version before the
  vote; the parsed limits are exchanged and must be identical, and the
  runtime itself refuses ranks whose ABI, HCA count, slot geometry, spin
  limit or launch geometry differ.  Any rank that cannot take part disables
  the backend on every rank, at initialization only.
- Dispatch is rank-invariant: eligibility depends on dtype, shape, contiguity
  and size, never on pointer values, so all ranks route the same collective.
- Failures are fail-stop, never a fallback: a wait that times out freezes the
  runtime, later launches do nothing, and ``check_health`` (called by the
  worker after each step's host synchronization) raises so the step's output
  never leaves the worker.  Peers starve on the stalled rank and raise too.
- The runtime orders collectives across streams with an event and requires a
  single stream inside a CUDA graph capture, which is how vLLM captures.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
import os as _os
import re as _re


def _parse_byte_size(value: str) -> int:  # Parse byte sizes like 2MB / 16MB
    match = _re.fullmatch(r"\s*([+-]?\d+)\s*([kmgt]?i?b?)?\s*", value.lower())
    if match is None:
        raise ValueError(f"invalid byte size: {value!r}")
    mult = {"": 1, "b": 1, "k": 1 << 10, "kb": 1 << 10, "kib": 1 << 10, "m": 1 << 20, "mb": 1 << 20, "mib": 1 << 20,
            "g": 1 << 30, "gb": 1 << 30, "gib": 1 << 30, "t": 1 << 40, "tb": 1 << 40, "tib": 1 << 40}
    return int(match.group(1)) * mult[match.group(2) or ""]


def _roce_max() -> str:
    return _os.environ.get("VLLM_ROCE_ALLREDUCE_MAX_SIZE", "2MB")


def _gather_max() -> str:
    return _os.environ.get("VLLM_ROCE_ALLGATHER_MAX_SIZE", "16MB")
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger

logger = init_logger(__name__)


REQUIRED_B12X_ROCE_API_VERSION = 1


class B12xRoceAllReduce:
    """Route eligible tensor-parallel all-reduces to ``b12x.comm.roce``."""

    backend_name = "B12X_ROCENANTE"

    def __init__(
        self,
        group: ProcessGroup,
        device_group: ProcessGroup | None,
        device: torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device_group = device_group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._runtime = None
        self._plan = None
        self._plan_ready = False
        self._announced = False
        self._announced_gather = False

        if device_group is None:
            logger.warning("RoCEnante requires a CUDA process group.")
            return
        if all(in_the_same_node_as(group, source_rank=0)):
            logger.info("RoCEnante skipped: group is single-node.")
            return

        # Vote before the collective constructor so a rank that cannot take
        # part (missing package, wrong API version, unsupported device, or an
        # unparsable limit) disables the backend on every rank instead of
        # leaving peers in the runtime's setup exchange.  The parsed limits
        # travel with the vote and must be identical everywhere.
        reason, limits = self._local_capability()
        verdict = self._exchange_vote(reason, limits)
        if verdict is not None:
            logger.warning("RoCEnante disabled on every rank: %s", verdict)
            return
        max_size, max_gather = limits

        from b12x.comm import roce

        try:
            # Exchange setup over the CPU (gloo) group: using the torch NCCL
            # group would create a torch NCCL communicator that vLLM otherwise
            # never needs, costing ~3.4 GB of unified memory per rank on Spark.
            self._runtime = roce.AllReduce.from_exchange_group(
                exchange_group=group,
                device=device,
                max_size=max_size,
                max_gather_bytes=max_gather,
            )
        except Exception as exc:  # noqa: BLE001 - the runtime already coordinated ranks
            logger.warning("RoCEnante initialization failed: %s", exc)
            return
        # b12x >= 1.3 (flashinfer.experimental.b12x): every collective runs through a prepared plan. One plan covers the
        # all-reduce launchers for every dtype below and the all-gather launcher; it is prepared before graph capture.
        try:
            import socket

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
        except Exception as exc:  # noqa: BLE001 - deterministic on every rank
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
        """Evaluate this rank's ability to take part, without any collective.

        Returns:
            A pair of the reason this rank cannot take part (None when it can)
            and the parsed ``(max_size, max_gather)`` limits (None on failure).
        """
        try:
            from b12x.comm import roce
        except ImportError as exc:  # missing package or a broken native build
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
        except Exception as exc:  # noqa: BLE001 - reported through the vote
            return f"invalid RoCEnante size limit: {exc}", None
        return None, limits

    def _exchange_vote(
        self, reason: str | None, limits: tuple[int, int] | None
    ) -> str | None:
        """Gather every rank's capability result over the CPU group.

        Args:
            reason: This rank's reason for not taking part, or None.
            limits: This rank's parsed ``(max_size, max_gather)``, or None.

        Returns:
            None when every rank can proceed with identical limits, else the
            text naming the ranks that cannot or whose limits differ.
        """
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
        """Materialize and publish the plan (compiles the launchers, allocates scratch, primes one real
        all-reduce on every rank). Must run outside graph capture, at the same point on every rank."""
        if self._plan_ready:
            return
        from b12x.comm.roce._preparation import prepared_call
        from b12x.preparation import PreparationRequest, prepare_default

        probe = torch.zeros(4096, dtype=torch.bfloat16, device=self.device)
        prepare_default(
            PreparationRequest(
                name="vllm.roce.all_reduce",
                plan=self._plan,
                prepare_call=lambda state: prepared_call(state, inp=probe),
            )
        )
        self._plan_ready = True

    def check_health(self) -> None:
        """Fail-stop check of the runtime.

        Raises:
            RuntimeError: When a RoCEnante wait timed out or its proxy died.
        """
        if not self.disabled and self._runtime is not None:
            self._runtime.check_health()

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return not self.disabled and self._runtime.should_allreduce(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_ar(inp):
            return None
        if not self._announced:
            self._announced = True
            # One confirmation line, rank 0 only; workers keep it at debug.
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
        """Concatenate along ``dim`` (0 or last) directly in the output layout."""

        if not self._announced_gather:
            self._announced_gather = True
            log = logger.info if self.rank == 0 else logger.debug
            log(
                "RoCEnante all-gather is live: first routed shard is %s %s "
                "along dim %d.",
                tuple(inp.shape),
                str(inp.dtype).replace("torch.", ""),
                dim,
            )
        if not self._plan_ready and not torch.cuda.is_current_stream_capturing():
            self._prepare_plan()
        return self._runtime.all_gather(inp, dim=dim, plan=self._plan)

    def supports_fused_add_rms_norm(self) -> bool:
        return False

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        if self.disabled:
            yield
            return
        # Compile and allocate scratch before capture; the runtime refuses both
        # inside a graph.  vLLM's gather shards have 16-byte rows (direct
        # layout), so the padded-gather scratch is not requested here.
        self._prepare_plan()
        with self._runtime.capture(stream=stream):
            yield

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self.disabled = True
