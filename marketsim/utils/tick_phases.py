"""Logical tick barriers for the coordinator and detached decision workers.

The context is task-local and contains only logical coordinates and identity.
It is not a queue, RNG, distributed barrier, or security sandbox. Unmanaged
calls remain supported for standalone exchange and strategy tests.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import ClassVar


class TickPhase(Enum):
    PREPARATION = auto()
    DECISION = auto()
    SEAL = auto()
    EXECUTION = auto()
    PUBLICATION = auto()
    SETTLEMENT = auto()
    VALUATION = auto()


@dataclass(frozen=True, slots=True)
class TickContext:
    day: int
    tick: int
    phase: TickPhase
    agent_id: int | None = None
    asset_id: int | None = None

    _current: ClassVar[ContextVar[TickContext | None]] = ContextVar(
        "daedalus_tick_phase", default=None
    )

    @classmethod
    def current(cls) -> TickContext | None:
        return cls._current.get()

    @classmethod
    @contextmanager
    def worker_decision(cls, *, day: int, tick: int, agent_id: int) -> Iterator[None]:
        """Reconstruct only the authenticated decision coordinates in a subprocess."""
        if cls.current() is not None:
            raise RuntimeError("Cannot nest a worker decision context")
        token = cls._current.set(cls(day, tick, TickPhase.DECISION, agent_id=agent_id))
        try:
            yield
        finally:
            cls._current.reset(token)

    @classmethod
    @contextmanager
    def worker_preparation(cls, *, day: int, tick: int, asset_id: int) -> Iterator[None]:
        """Authenticate worker-local expiry before the global observation barrier."""
        if cls.current() is not None:
            raise RuntimeError("Cannot nest a worker preparation context")
        token = cls._current.set(cls(day, tick, TickPhase.PREPARATION, asset_id=asset_id))
        try:
            yield
        finally:
            cls._current.reset(token)

    @classmethod
    @contextmanager
    def worker_execution(cls, *, day: int, tick: int, asset_id: int) -> Iterator[None]:
        """Authenticate one detached, already sealed market execution job."""
        if cls.current() is not None:
            raise RuntimeError("Cannot nest a worker execution context")
        token = cls._current.set(cls(day, tick, TickPhase.EXECUTION, asset_id=asset_id))
        try:
            yield
        finally:
            cls._current.reset(token)

    @classmethod
    def require(
        cls, *phases: TickPhase, asset_id: int | None = None, tick: int | None = None
    ) -> TickContext | None:
        context = cls.current()
        if context is None:
            return None
        if context.phase not in phases:
            allowed = ", ".join(phase.name for phase in phases)
            raise RuntimeError(f"Tick phase {context.phase.name}: requires {allowed}")
        if asset_id is not None and context.asset_id is not None and asset_id != context.asset_id:
            raise RuntimeError("Exchange operation belongs to a different executing market")
        if tick is not None and tick != context.tick:
            raise RuntimeError("Exchange operation disagrees with the managed tick")
        return context

    @classmethod
    def require_coordinator_decision(cls, *, tick: int) -> TickContext:
        """Only the coordinator may assemble all owner partitions before dispatch."""
        context = cls.require(TickPhase.DECISION, tick=tick)
        if context is None or context.agent_id is not None or context.asset_id is not None:
            raise RuntimeError("Private observation batching requires the coordinator decision")
        return context

    @classmethod
    def require_owner(cls, agent_id: int, *, tick: int | None = None) -> TickContext | None:
        context = cls.require(TickPhase.DECISION, tick=tick)
        if context is not None and context.agent_id != agent_id:
            raise RuntimeError("Decision cannot act or inspect pending orders for another agent")
        return context

    @classmethod
    def require_submission(cls, event, *, asset_id: int | None = None) -> None:
        context = cls.require_owner(event.agent_id) if cls.current() is not None else None
        if context is None:
            return
        if event.day != context.day or event.time < context.tick:
            raise ValueError(
                "Submission must arrive in the current day at or after the decision tick"
            )
        if asset_id is not None and event.asset_id != asset_id:
            raise ValueError("Submission belongs to another market")


class TickController:
    """One transient controller per Simulator.step; markets keep their own queues.

    Preparation, decision and seal run once. All markets execute before the
    single global price publication barrier and any financial settlement.
    Settlement visits the same market sequence. The
    valuation barrier comes after all executed markets have settled. A failed
    phase cannot be retried on this controller: changes are not transactional.
    """

    def __init__(self, *, day: int, tick: int, asset_ids: Iterable[int] | None = None) -> None:
        self._expected = None if asset_ids is None else frozenset(asset_ids)
        self.day = day
        self.tick = tick
        self._previous: TickPhase | None = None
        self._prepared: set[int] = set()
        self._executed: list[int] = []
        self._executed_ids: set[int] = set()
        self._settled = 0
        self._failed = False

    @property
    def completed(self) -> bool:
        return not self._failed and self._previous is TickPhase.VALUATION

    @contextmanager
    def execution_input(self, *, asset_id: int) -> Iterator[None]:
        """Drain one sealed batch, but do not count it as completed execution.

        The subsequent execution phase records successful application of its
        worker result, so publication cannot pass an input-only barrier.
        """
        if (
            TickContext.current() is not None
            or self._failed
            or self._previous is not TickPhase.SEAL
            or asset_id in self._prepared
            or (self._expected is not None and asset_id not in self._expected)
        ):
            raise RuntimeError("Cannot prepare an unsealed or already prepared market batch")
        token = TickContext._current.set(
            TickContext(self.day, self.tick, TickPhase.EXECUTION, asset_id=asset_id)
        )
        try:
            yield
        except BaseException:
            self._failed = True
            raise
        else:
            self._prepared.add(asset_id)
        finally:
            TickContext._current.reset(token)

    @contextmanager
    def phase(self, phase: TickPhase, *, asset_id: int | None = None) -> Iterator[None]:
        if TickContext.current() is not None or self._failed:
            raise RuntimeError("Cannot enter a nested or failed tick phase")
        previous = self._previous
        allowed = {
            None: (TickPhase.PREPARATION,),
            TickPhase.PREPARATION: (TickPhase.DECISION,),
            TickPhase.DECISION: (TickPhase.SEAL,),
            TickPhase.SEAL: (TickPhase.EXECUTION, TickPhase.PUBLICATION),
            TickPhase.EXECUTION: (TickPhase.EXECUTION, TickPhase.PUBLICATION),
            TickPhase.PUBLICATION: (TickPhase.SETTLEMENT, TickPhase.VALUATION),
            TickPhase.SETTLEMENT: (TickPhase.SETTLEMENT, TickPhase.VALUATION),
            TickPhase.VALUATION: (),
        }
        if phase not in allowed[previous]:
            raise RuntimeError(f"Invalid tick transition: {previous} -> {phase}")
        market_phase = phase in (TickPhase.EXECUTION, TickPhase.SETTLEMENT)
        if market_phase != (asset_id is not None):
            raise RuntimeError("Execution/settlement requires exactly one market identity")
        if (
            phase is TickPhase.EXECUTION
            and self._expected is not None
            and asset_id not in self._expected
        ):
            raise RuntimeError("Market is not in the sealed execution roster")
        if (
            phase is TickPhase.PUBLICATION
            and self._expected is not None
            and self._executed_ids != self._expected
        ):
            raise RuntimeError("Price publication requires every sealed market to execute")
        if phase is TickPhase.EXECUTION and asset_id in self._executed_ids:
            raise RuntimeError("Market already executed in this tick")
        if phase is TickPhase.SETTLEMENT and (
            self._settled >= len(self._executed) or asset_id != self._executed[self._settled]
        ):
            raise RuntimeError("Settlement must follow the completed market execution order")
        if phase is TickPhase.VALUATION and self._settled != len(self._executed):
            raise RuntimeError("Valuation requires all market batches to be settled")
        token = TickContext._current.set(TickContext(self.day, self.tick, phase, asset_id=asset_id))
        try:
            yield
        except BaseException:
            self._failed = True
            raise
        else:
            self._previous = phase
            if phase is TickPhase.EXECUTION:
                self._executed.append(asset_id)
                self._executed_ids.add(asset_id)
            if phase is TickPhase.SETTLEMENT:
                self._settled += 1
        finally:
            TickContext._current.reset(token)

    @contextmanager
    def actor(self, agent_id: int):
        context = TickContext.current()
        if (
            context is None
            or context.phase is not TickPhase.DECISION
            or context.agent_id is not None
            or (context.day, context.tick) != (self.day, self.tick)
        ):
            raise RuntimeError("Agent dispatch requires an unbound decision phase")
        token = TickContext._current.set(replace(context, agent_id=agent_id))
        try:
            yield
        finally:
            TickContext._current.reset(token)
