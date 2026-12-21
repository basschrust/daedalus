"""Explicit, sequential session barriers; independent of the intraday clock.

A session phase is a lifecycle operation, not a trading tick. No RNG or live
market state is kept in the context. Standalone instrument lifecycle calls are
supported outside a managed session, but cannot run during a managed tick.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum, auto
from typing import ClassVar

from marketsim.utils.tick_phases import TickContext


class SessionPhase(Enum):
    SESSION_INITIALIZATION = auto()
    INSTRUMENT_INITIALIZATION = auto()
    REFERENCE_DATA = auto()
    PARTICIPANT_INITIALIZATION = auto()
    SESSION_READY = auto()
    MARKET_CLOSE = auto()
    PRICE_FINALIZATION = auto()
    CONTRACT_SETTLEMENT = auto()
    MARKET_PERSISTENCE = auto()
    PORTFOLIO_VALUATION = auto()
    PARTICIPANT_PERSISTENCE = auto()
    RISK_CALCULATION = auto()
    SESSION_CLOSED = auto()


@dataclass(frozen=True, slots=True)
class SessionContext:
    day: int
    phase: SessionPhase

    _current: ClassVar[ContextVar[SessionContext | None]] = ContextVar(
        "daedalus_session_phase", default=None
    )

    @classmethod
    def current(cls) -> SessionContext | None:
        return cls._current.get()

    @classmethod
    def require(cls, phase: SessionPhase, *, day: int | None = None) -> None:
        if TickContext.current() is not None:
            raise RuntimeError("Session lifecycle cannot run inside a trading tick")
        context = cls.current()
        if context is not None and (
            context.phase is not phase or (day is not None and context.day != day)
        ):
            raise RuntimeError(f"Session phase {context.phase.name}: requires {phase.name}")

    @classmethod
    def require_unmanaged(cls) -> None:
        if cls.current() is not None or TickContext.current() is not None:
            raise RuntimeError("Standalone lifecycle cannot run inside a managed phase")


class SessionController:
    SOD = (
        SessionPhase.SESSION_INITIALIZATION,
        SessionPhase.INSTRUMENT_INITIALIZATION,
        SessionPhase.REFERENCE_DATA,
        SessionPhase.PARTICIPANT_INITIALIZATION,
        SessionPhase.SESSION_READY,
    )
    EOD = (
        SessionPhase.MARKET_CLOSE,
        SessionPhase.PRICE_FINALIZATION,
        SessionPhase.CONTRACT_SETTLEMENT,
        SessionPhase.MARKET_PERSISTENCE,
        SessionPhase.PORTFOLIO_VALUATION,
        SessionPhase.PARTICIPANT_PERSISTENCE,
        SessionPhase.RISK_CALCULATION,
        SessionPhase.SESSION_CLOSED,
    )

    def __init__(self, *, day: int, opening: bool) -> None:
        self.day = day
        self._phases = self.SOD if opening else self.EOD
        self._next = 0
        self._failed = False

    @property
    def completed(self) -> bool:
        return not self._failed and self._next == len(self._phases)

    @contextmanager
    def phase(self, phase: SessionPhase) -> Iterator[None]:
        SessionContext.require_unmanaged()
        if self._failed or self._next >= len(self._phases) or phase is not self._phases[self._next]:
            raise RuntimeError(f"Invalid session transition to {phase.name}")
        token = SessionContext._current.set(SessionContext(self.day, phase))
        try:
            yield
        except BaseException:
            self._failed = True
            raise
        else:
            self._next += 1
        finally:
            SessionContext._current.reset(token)


class SessionMarketOrder:
    """Stable dependency ordering for reference data and price publication.

    Preserve existing traversal when it is already topological. This is not
    the intraday matching order, which remains untouched.
    """

    @staticmethod
    def ordered(markets: Mapping[int, object]) -> tuple[int, ...]:
        result: list[int] = []
        finished: set[int] = set()
        visiting: set[int] = set()

        def visit(asset_id: int) -> None:
            if asset_id in finished:
                return
            if asset_id in visiting:
                raise ValueError(f"Cyclic instrument dependency at asset {asset_id}")
            visiting.add(asset_id)
            market = markets[asset_id]
            kind = market.instrument_class
            if kind == "index":
                dependencies = tuple(market.components)
            elif kind in ("future", "option", "etf"):
                dependencies = (market.underlying.asset_id,)
            else:
                dependencies = ()
            for dependency in dependencies:
                if dependency not in markets:
                    raise ValueError(f"Missing underlying {dependency} for asset {asset_id}")
                visit(dependency)
            visiting.remove(asset_id)
            finished.add(asset_id)
            result.append(asset_id)

        for asset_id in markets:
            visit(asset_id)
        return tuple(result)
