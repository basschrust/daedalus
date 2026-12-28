"""Run-local execution contract for the frozen agent decision phase."""

from __future__ import annotations

import os
from contextvars import Context
from decimal import localcontext
from typing import Protocol

from marketsim.market.gateway.messages import Instruction
from marketsim.market.gateway.prepared_decision import PreparedDecision
from marketsim.simulator.decision_executor import ProcessDecisionBackend
from marketsim.utils.phase_timings import PhaseTimings


class AgentDecisionBackend(Protocol):
    """Trusted strategy execution, not an exchange or a settlement interface.

    The coordinator supplies a complete batch of already prepared decisions,
    in registration order. Implementations run each strategy exactly once,
    synchronize its authoritative strategy state (including RNG and IDs),
    close its gateway, and return one outbox per job in the same order.
    They must respect the decision's logical clock, actor and Decimal context.

    No instruction may be routed by a backend. Failure raises instead of
    returning a partial batch; the coordinator treats the session as failed.
    Backends are run-local resources, detached from EOD checkpoints.
    """

    def decide(
        self,
        *,
        jobs: list[tuple[Context, PreparedDecision]],
        timings: PhaseTimings,
    ) -> list[tuple[Instruction, ...]]: ...

    def close(self, *, abort: bool = False) -> None:
        """Release runtime resources; repeated calls are safe."""


class SerialDecisionBackend:
    """Execute the existing in-process strategy path without worker resources."""

    def __init__(self) -> None:
        self.workers = 1
        self._closed = False

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return ()

    @staticmethod
    def _execute(*, decision: PreparedDecision, timings: PhaseTimings) -> tuple[Instruction, ...]:
        with localcontext():
            return decision.run_strategy(timings=timings)

    def decide(
        self,
        *,
        jobs: list[tuple[Context, PreparedDecision]],
        timings: PhaseTimings,
    ) -> list[tuple[Instruction, ...]]:
        if self._closed:
            raise RuntimeError("Decision executor is closed")
        try:
            return [
                context.run(self._execute, decision=decision, timings=timings)
                for context, decision in jobs
            ]
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, *, abort: bool = False) -> None:
        self._closed = True


class AgentDecisionBackendFactory:
    """Resolve deployment settings once, when a run first needs a backend."""

    BACKEND_ENV = "DAEDALUS_AGENT_BACKEND"
    WORKERS_ENV = "DAEDALUS_AGENT_WORKERS"

    @staticmethod
    def configured_workers() -> int:
        try:
            workers = int(os.environ.get(AgentDecisionBackendFactory.WORKERS_ENV, "1"))
        except ValueError as exc:
            raise ValueError("DAEDALUS_AGENT_WORKERS must be a positive integer") from exc
        if workers < 1:
            raise ValueError("DAEDALUS_AGENT_WORKERS must be a positive integer")
        return workers

    @staticmethod
    def create(*, participant_count: int) -> AgentDecisionBackend:
        if type(participant_count) is not int or participant_count < 0:
            raise ValueError("Participant count must be a nonnegative integer")
        backend = os.environ.get(AgentDecisionBackendFactory.BACKEND_ENV, "auto").strip().lower()
        if backend not in ("auto", "serial", "process"):
            raise ValueError("DAEDALUS_AGENT_BACKEND must be auto, serial or process")
        workers = min(AgentDecisionBackendFactory.configured_workers(), max(1, participant_count))
        if backend == "serial" or (backend == "auto" and workers == 1):
            return SerialDecisionBackend()
        return ProcessDecisionBackend(workers=workers)
