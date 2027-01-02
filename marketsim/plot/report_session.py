"""Bounded finalization-only report scheduling and data reuse."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextvars import ContextVar, Token
from decimal import getcontext
from multiprocessing import get_context
from typing import Any

import pandas as pd

from marketsim.database.report_data import ReportData
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.plot.option_history import OptionHistoryCache
from marketsim.plot.report_tasks import (
    AgentReport,
    ReportMarket,
    ReportRenderer,
    ReportTask,
)
from marketsim.utils.phase_timings import PhaseTimings


class ReportSession:
    """A temporary coordinator-owned scope, never stored on a simulator or checkpoint.

    Existing show_summary() hooks remain usable outside this scope (or in custom
    instruments). Inside it, standard plots can submit detached jobs. Only the
    coordinator queries the repository; Matplotlib runs in separate processes.
    """

    WORKERS_ENV = "DAEDALUS_REPORT_WORKERS"
    _current: ContextVar[ReportSession | None] = ContextVar("report_session", default=None)

    @classmethod
    def configured_workers(cls) -> int:
        raw = os.environ.get(cls.WORKERS_ENV, "auto").strip().lower()
        if raw == "auto":
            # Other pools are already closed. Avoid multiplying the number of
            # plotting processes by the number of concurrent ensemble members.
            if os.environ.get("DAEDALUS_ENSEMBLE_WORKER") == "1":
                return 1
            counts = [
                1
                if os.environ.get(f"DAEDALUS_{name}_BACKEND", "auto").strip().lower() == "serial"
                else int(os.environ.get(f"DAEDALUS_{name}_WORKERS", "1"))
                for name in ("AGENT", "MARKET")
            ]
            return min(4, os.cpu_count() or 1, max(1, *counts))
        try:
            count = int(raw)
        except ValueError as exc:
            raise ValueError(f"{cls.WORKERS_ENV} must be auto or a positive integer") from exc
        if count < 1:
            raise ValueError(f"{cls.WORKERS_ENV} must be auto or a positive integer")
        return count

    def __init__(
        self,
        *,
        repository: Any,
        agent_ids: Iterable[int],
        timings: PhaseTimings,
        workers: int | None = None,
    ) -> None:
        self.repository = repository
        self.data = ReportData(repository=repository, agent_ids=agent_ids)
        self.option_history = OptionHistoryCache()
        self.timings = timings
        self.workers = self.configured_workers() if workers is None else workers
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("Report worker count must be a positive integer")
        # ProcessPoolExecutor on Windows accepts at most 61 workers.
        if os.name == "nt":
            self.workers = min(61, self.workers)
        self._pool: ProcessPoolExecutor | None = None
        self._pending: dict[Future[PhaseTimings], Callable[[], None] | None] = {}
        self._token: Token | None = None
        self._submitted = 0
        self._on_complete: Callable[[], None] | None = None

    @classmethod
    def current(cls, *, repository: Any) -> ReportSession | None:
        session = cls._current.get()
        return session if session is not None and session.repository is repository else None

    def __enter__(self) -> ReportSession:
        if self._current.get() is not None:
            raise RuntimeError("Report sessions cannot be nested")
        self._token = self._current.set(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if exc_type is None:
                self.drain()
        finally:
            try:
                if self._pool is not None:
                    self._pool.shutdown(wait=True, cancel_futures=True)
                    self._pool = None
                self._pending.clear()
            finally:
                if self._token is not None:
                    self._current.reset(self._token)
                    self._token = None

    def _collect(self, *, block: bool) -> None:
        if not self._pending:
            return
        if block:
            wait(self._pending, return_when=FIRST_COMPLETED)
        for future in tuple(self._pending):
            if not future.done():
                continue
            callback = self._pending.pop(future)
            # Errors are propagated before finalization can mark a checkpoint
            # complete. Do not silently drop a chart or rerun a failed task.
            self.timings.merge_worker(worker=future.result())
            if callback is not None:
                callback()

    def drain(self) -> None:
        while self._pending:
            self._collect(block=True)

    def submit(self, *, task: ReportTask, prefix: str) -> None:
        self._submitted += 1
        # The worker metrics sum overlapping CPU/wall time; coordinator phase
        # timing separately measures the real end-to-end rendering barrier.
        options = {
            "task": task,
            "prefix": f"{prefix}.worker",
            "profile": self.timings.enabled,
        }
        if self.workers == 1:
            self.timings.merge_worker(worker=ReportRenderer.render(**options))
            if self._on_complete is not None:
                self._on_complete()
            return
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=get_context("spawn"),
                initializer=ReportRenderer.initialize,
            )
        # Bound outstanding frames/tasks even when population grows; no full
        # simulation graph or unbounded list of pending report inputs.
        while len(self._pending) >= 2 * self.workers:
            self._collect(block=True)
        future = self._pool.submit(ReportRenderer.render, **options)
        self._pending[future] = self._on_complete
        self._collect(block=False)

    def summarize(
        self, *, show_summary: Callable[[], None], on_complete: Callable[[], None]
    ) -> None:
        """Track real completion, including inactive/custom synchronous reports."""
        before = self._submitted
        completed = 0
        expected: int | None = None

        def task_complete() -> None:
            nonlocal completed
            completed += 1
            if completed == expected:
                on_complete()

        self._on_complete = task_complete
        try:
            show_summary()
        finally:
            self._on_complete = None
        expected = self._submitted - before
        if completed == expected:
            on_complete()

    def agent_report(
        self,
        *,
        position_history: pd.DataFrame,
        cash_history: pd.DataFrame,
        value_history: pd.DataFrame,
        output_file: str,
        title: str,
        labels_map: dict[int, str],
        markets_map: Mapping[int, Any],
        calendar_dates: list[str] | None,
        trade_activity: pd.DataFrame,
        reporting_currency: str,
        fx_rate_provider: FXRateProvider | None,
    ) -> None:
        with PhaseTimings.report_measure("prepare.detached_inputs"):
            held_assets = set(
                position_history.loc[position_history["position"].fillna(0).ne(0), "asset_id"]
            )
            traded_assets = set(trade_activity["asset_id"]) if not trade_activity.empty else set()
            relevant_assets = held_assets | traded_assets
            # Retain metadata for held and traded instruments (including expired
            # derivatives); assets irrelevant to this report do not cross IPC.
            detached = {
                asset_id: ReportMarket(
                    asset_id=asset_id,
                    instrument_class=market.instrument_class,
                    currency=market.currency,
                    multiplier=getattr(market, "multiplier", 1),
                    eod_price_history=(
                        self.data.closing_marks(asset_id=asset_id)
                        if asset_id in held_assets
                        else {}
                    ),
                )
                for asset_id, market in markets_map.items()
            }
            task = AgentReport(
                position_history=position_history,
                cash_history=cash_history,
                value_history=value_history,
                output_file=output_file,
                title=title,
                labels_map={
                    asset: label for asset, label in labels_map.items() if asset in relevant_assets
                },
                markets_map=detached,
                calendar_dates=calendar_dates,
                trade_activity=trade_activity,
                reporting_currency=reporting_currency,
                fx_rate_provider=(
                    fx_rate_provider.snapshot() if fx_rate_provider is not None else None
                ),
                decimal_context=getcontext().copy(),
            )
        self.submit(task=task, prefix="finalization.agent_reports")
