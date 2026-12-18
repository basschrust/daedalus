"""Session-local execution of detached agent decisions.

Workers never receive a Simulator, market registry, observation service or
timing accumulator. Routing remains a separate coordinator barrier.
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import Context
from decimal import localcontext

from marketsim.market.gateway.messages import Instruction
from marketsim.market.gateway.router import PreparedDecision
from marketsim.utils.phase_timings import PhaseTimings


class AgentDecisionExecutor:
    ENV_VAR = "DAEDALUS_AGENT_WORKERS"

    def __init__(self, *, workers: int) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError(f"{self.ENV_VAR} must be a positive integer")
        self.workers = workers
        self._pool = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="daedalus-agent")
            if workers > 1
            else None
        )

    @staticmethod
    def configured_workers() -> int:
        try:
            workers = int(os.environ.get(AgentDecisionExecutor.ENV_VAR, "1"))
        except ValueError as exc:
            raise ValueError("DAEDALUS_AGENT_WORKERS must be a positive integer") from exc
        if workers < 1:
            raise ValueError("DAEDALUS_AGENT_WORKERS must be a positive integer")
        return workers

    @staticmethod
    def _execute(
        *, decision: PreparedDecision, timings: PhaseTimings | None = None
    ) -> tuple[Instruction, ...]:
        # Context.copy() shares referenced objects; isolate Decimal's mutable
        # precision/traps/flags rather than sharing its context across workers.
        with localcontext():
            return decision.run_strategy(timings=timings)

    def decide(
        self,
        *,
        jobs: list[tuple[Context, PreparedDecision]],
        timings: PhaseTimings,
    ) -> list[tuple[Instruction, ...]]:
        if self._pool is None:
            return [
                context.run(self._execute, decision=decision, timings=timings)
                for context, decision in jobs
            ]

        futures: list[Future[tuple[Instruction, ...]]] = []
        with timings.measure("decision.parallel_workers"):
            try:
                for context, decision in jobs:
                    futures.append(self._pool.submit(context.run, self._execute, decision=decision))
                # Completion order must never determine exchange arrival order.
                return [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                # No actor may still be mutating its state after a failed tick.
                self.close()
                raise

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
