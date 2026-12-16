"""Logical tick barriers for the single-process simulator.

The context is task-local and contains only logical coordinates and identity.
It is not a queue, RNG, distributed barrier, or security sandbox. Unmanaged
calls remain supported for standalone exchange and strategy tests.
"""

from __future__ import annotations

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

    The global preparation, decision and seal barriers run once. Execution and
    settlement then alternate per market, preserving legacy market order. The
    valuation barrier comes last. A failed phase cannot be retried on this
    controller: exchange changes are not transactional.
    """

    def __init__(self, *, day: int, tick: int) -> None:
        self.day = day
        self.tick = tick
        self._previous: TickPhase | None = None
        self._asset_id: int | None = None
        self._settled: set[int] = set()
        self._failed = False

    @contextmanager
    def phase(self, phase: TickPhase, *, asset_id: int | None = None):
        if TickContext.current() is not None or self._failed:
            raise RuntimeError("Cannot enter a nested or failed tick phase")
        previous = self._previous
        allowed = {
            None: (TickPhase.PREPARATION,),
            TickPhase.PREPARATION: (TickPhase.DECISION,),
            TickPhase.DECISION: (TickPhase.SEAL,),
            TickPhase.SEAL: (TickPhase.EXECUTION, TickPhase.VALUATION),
            TickPhase.EXECUTION: (TickPhase.SETTLEMENT,),
            TickPhase.SETTLEMENT: (TickPhase.EXECUTION, TickPhase.VALUATION),
            TickPhase.VALUATION: (),
        }
        if phase not in allowed[previous]:
            raise RuntimeError(f"Invalid tick transition: {previous} -> {phase}")
        market_phase = phase in (TickPhase.EXECUTION, TickPhase.SETTLEMENT)
        if market_phase != (asset_id is not None):
            raise RuntimeError("Execution/settlement requires exactly one market identity")
        if phase is TickPhase.EXECUTION and asset_id in self._settled:
            raise RuntimeError("Market already settled in this tick")
        if phase is TickPhase.SETTLEMENT and asset_id != self._asset_id:
            raise RuntimeError("Settlement must follow execution of the same market")
        token = TickContext._current.set(TickContext(self.day, self.tick, phase, asset_id=asset_id))
        try:
            yield
        except BaseException:
            self._failed = True
            raise
        else:
            self._previous = phase
            self._asset_id = asset_id
            if phase is TickPhase.SETTLEMENT:
                self._settled.add(asset_id)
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
