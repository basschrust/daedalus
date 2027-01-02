"""Run-local execution contract for independent markets at tick barriers."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol

from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.market.fourheap.order import MatchedOrder
from marketsim.simulator.market_executor import ProcessMarketExecutionBackend
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickController, TickPhase

if TYPE_CHECKING:
    from marketsim.market.instruments.security import Security


class MarketExecutionBackend(Protocol):
    """Trusted scheduler of market-local preparation and sealed matching.

    Preparation completes expiry for every active market before the coordinator
    captures observations. Execution consumes the sealed queues exactly once,
    completes the book/audit/allocator and instrument-local updates, and returns
    the matched legs for *all* active markets in the original venue order.
    Non-tradable instruments retain their local lifecycle; never dispatch them
    to a matching worker. Respect the coordinator's clock and phase contexts.

    This contract does not publish market prices/derived marks, settle accounts,
    capture agent observations, or perform EOD persistence. A failure raises,
    not a partial batch; the session must recover from a completed checkpoint.
    Runtime backend resources are detached from EOD checkpoints.
    """

    workers: int

    def prepare(
        self, *, markets: list[Security], day: int, tick: int, timings: PhaseTimings
    ) -> None: ...

    def execute_markets(
        self,
        *,
        markets: list[Security],
        controller: TickController,
        timings: PhaseTimings,
        lob_plot_interval: int | None,
    ) -> dict[int, list[MatchedOrder]]: ...

    def close(self, *, abort: bool = False) -> None:
        """Release runtime resources; repeated calls are safe."""


class SerialMarketExecutionBackend:
    """In-process instrument and matching path, including an optional native engine."""

    def __init__(self, *, matching: MatchingBackendSpec = MatchingBackendSpec()) -> None:
        self.workers = 1
        self.matching = matching
        self._session_day: int | None = None
        self._session_roster: frozenset[int] = frozenset()
        self._closed = False

    def _initialize_native_session(self, *, markets: list[Security], day: int, tick: int) -> None:
        if self.matching.name != "rust":
            return
        tradable = [market for market in markets if market.is_tradable]
        roster = frozenset(market.asset_id for market in tradable)
        if self._session_day == day:
            if roster != self._session_roster:
                raise RuntimeError("Native matching roster changed inside a session")
            return
        if not tradable:
            return
        if tick != 0 or any(any(market.order_book.resting_orders()) for market in tradable):
            raise RuntimeError("Native matching requires fresh session books")
        backend = self.matching.create()
        # Build every book before installing any, at the same barrier as
        # process-worker book initialization. Child IDs and audit stay local.
        books = [
            backend.create_book(
                asset_id=market.asset_id, child_ids=market.child_ids, audit=market._audit
            )
            for market in tradable
        ]
        for market, book in zip(tradable, books, strict=True):
            market._session_matching_backend = backend
            market.order_book = book
        self._session_day = day
        self._session_roster = roster

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return ()

    def prepare(
        self, *, markets: list[Security], day: int, tick: int, timings: PhaseTimings
    ) -> None:
        if self._closed:
            raise RuntimeError("Market executor is closed")
        try:
            self._initialize_native_session(markets=markets, day=day, tick=tick)
            for market in markets:
                market.prepare_tick(current_time=tick)
        except BaseException:
            self.close(abort=True)
            raise

    def execute_markets(
        self,
        *,
        markets: list[Security],
        controller: TickController,
        timings: PhaseTimings,
        lob_plot_interval: int | None,
    ) -> dict[int, list[MatchedOrder]]:
        if self._closed:
            raise RuntimeError("Market executor is closed")
        tick = controller.tick
        matched: dict[int, list[MatchedOrder]] = {}
        try:
            for market in markets:
                with controller.phase(TickPhase.EXECUTION, asset_id=market.asset_id):
                    if (
                        lob_plot_interval is not None
                        and tick > 0
                        and tick % lob_plot_interval == 0
                        and market.is_tradable
                    ):
                        with timings.measure("execution.lob_plot"):
                            market.plot_lob(tick)
                    with timings.measure("execution.market_step"):
                        matched[market.asset_id] = market.step(current_time=tick, timings=timings)
            return matched
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, *, abort: bool = False) -> None:
        self._closed = True


class MarketExecutionBackendFactory:
    """Resolve deployment settings for a nonempty managed tradable roster."""

    BACKEND_ENV = "DAEDALUS_MARKET_BACKEND"
    WORKERS_ENV = "DAEDALUS_MARKET_WORKERS"

    @staticmethod
    def configured_workers() -> int:
        try:
            workers = int(os.environ.get(MarketExecutionBackendFactory.WORKERS_ENV, "1"))
        except ValueError as exc:
            raise ValueError("DAEDALUS_MARKET_WORKERS must be a positive integer") from exc
        if workers < 1:
            raise ValueError("DAEDALUS_MARKET_WORKERS must be a positive integer")
        return workers

    @staticmethod
    def create(
        *, tradable_count: int, matching: MatchingBackendSpec | None = None
    ) -> MarketExecutionBackend:
        if type(tradable_count) is not int or tradable_count < 0:
            raise ValueError("Tradable market count must be a nonnegative integer")
        backend = os.environ.get(MarketExecutionBackendFactory.BACKEND_ENV, "auto").strip().lower()
        if backend not in ("auto", "serial", "process"):
            raise ValueError("DAEDALUS_MARKET_BACKEND must be auto, serial or process")
        workers = min(MarketExecutionBackendFactory.configured_workers(), max(1, tradable_count))
        matching = matching if matching is not None else MatchingBackendSpec.configured()
        if backend == "serial" or (backend == "auto" and workers == 1):
            return SerialMarketExecutionBackend(matching=matching)
        return ProcessMarketExecutionBackend(workers=workers, matching=matching)
