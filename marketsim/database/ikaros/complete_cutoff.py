"""Select a reproducible WIG20 cutoff when sources finish on different dates.

This adapter bounds only the existing *candidate-date discovery query*. Every
other Ikaros query retains its usual SQL, dates and validation. Consequently,
wig20.resolve() and wig20.prepare() still do all of their established checks.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from marketsim.database.ikaros.ikaros_local import CachedIkarosConnection
from marketsim.scenarios import wig20
from marketsim.scenarios.wig20_data import futures_history


class _CappedCursor:
    def __init__(self, *, cursor: Any, cutoff: date) -> None:
        self._cursor = cursor
        self._cutoff = cutoff

    def __enter__(self) -> _CappedCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        self._cursor.__exit__(*_args)

    def execute(self, sql: str, params: tuple | list = ()) -> _CappedCursor:
        # Only the named fetch_candidate_dates query is constrained. Do not
        # rewrite historical lookback queries, constituent dates or expiries.
        normalized = " ".join(sql.upper().split())
        if (
            "AS SESSION_DATE" in normalized
            and "FROM PRICES" in normalized
            and "ORDER BY SESSION_DATE DESC LIMIT 90" in normalized
        ):
            if len(params) != 1:
                raise ValueError("Unexpected WIG20 candidate-date query parameters")
            bound = min(pd.Timestamp(params[0]).date(), self._cutoff)
            params = (bound,)
        self._cursor.execute(sql, params)
        return self

    @property
    def description(self) -> Any:
        return self._cursor.description

    def fetchall(self) -> list[tuple]:
        return self._cursor.fetchall()


class CappedIkarosConnection:
    """Use ordinary Ikaros named queries, limiting candidate cutoffs only."""

    def __init__(self, *, connection: CachedIkarosConnection, cutoff: date) -> None:
        self._connection = connection
        self.cutoff = cutoff

    def cursor(self) -> _CappedCursor:
        return _CappedCursor(cursor=self._connection.cursor(), cutoff=self.cutoff)


def latest_complete_wig20_cutoff(
    *, cache_path: Path, latest_index_date: date, settings: dict
) -> tuple[date, list[str]]:
    """Find newest complete index/stock/futures close; never fabricate OHLCV.

    Stock/index calendars are checked by the established wig20.resolve().
    Each selected future must have an actual accepted price on the candidate
    cutoff, regardless of earlier historical observations. Structural problems
    still raise and are not bypassed by selecting an older date.
    """
    lookback = int(settings.get("lookback_sessions", 250))
    # Do not require any particular futures series to trade on the cutoff.
    requested_futures = int(settings.get("futures_count", 0))
    holidays = settings.get("non_trading_dates", ())
    rejected: list[str] = []
    bound = latest_index_date
    with CachedIkarosConnection(cache_path=cache_path) as source:
        for _attempt in range(90):
            candidate_source = CappedIkarosConnection(connection=source, cutoff=bound)
            try:
                cutoff, _members, _history, _level = wig20.resolve(
                    candidate_source, lookback, non_trading_dates=holidays
                )
            except ValueError as exc:
                raise ValueError(
                    "No complete WIG20 index/stock cutoff is available: " + str(exc)
                ) from exc
            if cutoff > latest_index_date:
                raise ValueError("WIG20 cutoff exceeds latest index date")
            if cutoff > bound:
                raise ValueError("WIG20 candidate-date restriction was not respected")

            try:
                contracts = wig20.futures_contracts(
                    candidate_source, cutoff, count=requested_futures
                )
                failures = []
                for contract in contracts.itertuples(index=False):
                    frame = futures_history(
                        candidate_source,
                        contract.contract_id,
                        cutoff,
                        sessions=lookback,
                    )
                    last = pd.Timestamp(frame["date"].max()).date()
                    if last != cutoff:
                        failures.append(f"{contract.symbol}: latest futures close {last}")
                if not failures:
                    return cutoff, rejected
                rejected.append(f"{cutoff}: " + ", ".join(failures))
            except ValueError as exc:
                rejected.append(f"{cutoff}: {exc}")

            bound = cutoff - timedelta(days=1)
    raise ValueError(
        "No complete WIG20 cutoff with all requested futures in the last "
        "90 candidates. " + " | ".join(rejected[:8])
    )


def freshness_only_issues(issues: list[str]) -> bool:
    """Never bypass schema, contract metadata, or unverified-source failures."""
    return bool(issues) and all(
        ": last derivative close " in issue
        or ": last close " in issue
        or issue.startswith("WIG20 futures: ")
        and "registered (requested" in issue
        for issue in issues
    )
