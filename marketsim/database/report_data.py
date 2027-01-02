"""Run-local, read-only report inputs. No queries are executed in plot workers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from marketsim.database.agent_execution_activity import COLUMNS, load_agent_daily_trade_value
from marketsim.utils.phase_timings import PhaseTimings


def closing_marks(*, frame: pd.DataFrame, asset_id: int) -> dict[int, float]:
    """Read the recorded daily closes, preserving existing validation."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"EOD prices for asset {asset_id} must be a DataFrame")
    if frame.empty:
        return {}
    if not {"day", "close"}.issubset(frame.columns):
        raise ValueError(f"EOD prices for asset {asset_id} lack day/close")
    if frame["day"].isna().any() or frame["day"].duplicated().any():
        raise ValueError(f"Duplicate or missing EOD days for asset {asset_id}")
    return {int(day): float(close) for day, close in zip(frame["day"], frame["close"])}


class ReportData:
    """Batch DuckDB reads by participant; share daily price frames across reports.

    One bounded participant batch is retained at a time. Price histories, which
    are common to all participants, are read once per report invocation. Other
    repository implementations retain their existing single-owner query contract.
    """

    BATCH_SIZE = 32
    _AGENT_TABLES = {
        "positions": ("eod_agent_positions", "day, asset_id, position"),
        "futures_positions": ("eod_agent_futures_position", "day, asset_id, position"),
        "cash": ("eod_agent_cash", "day, currency, cash"),
        "portfolio_values": ("eod_agent_portfolio_value", "day, portfolio_value"),
    }

    def __init__(self, *, repository: Any, agent_ids: Iterable[int]) -> None:
        from marketsim.database.connectors.duckdb_storage import Repository

        self._repository = repository
        # Do not bypass an extended/custom repository's query semantics.
        self._bulk = type(repository) is Repository
        ids = tuple(dict.fromkeys(agent_ids))
        self._batches: dict[int, tuple[int, ...]] = {}
        for start in range(0, len(ids), self.BATCH_SIZE):
            batch = ids[start : start + self.BATCH_SIZE]
            self._batches.update(dict.fromkeys(batch, batch))
        self._batch: tuple[int, ...] = ()
        self._agent_frames: dict[str, dict[int, pd.DataFrame]] = {}
        self._empty_agent_frames: dict[str, pd.DataFrame] = {}
        self._market_frames: dict[str, dict[int, pd.DataFrame]] = {}
        self._empty_market_frames: dict[str, pd.DataFrame] = {}
        self._closing_marks: dict[int, dict[int, float]] = {}

    @staticmethod
    def _split(*, frame: pd.DataFrame, key: str) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
        return (
            {
                int(identity): rows.drop(columns=key).reset_index(drop=True)
                for identity, rows in frame.groupby(key, sort=False)
            },
            frame.iloc[0:0].drop(columns=key).reset_index(drop=True),
        )

    def _load_batch(self, *, agent_id: int) -> None:
        batch = self._batches.get(agent_id, (agent_id,))
        if self._batch == batch:
            return
        with PhaseTimings.report_measure("db.batch"):
            connection = self._repository.connection
            placeholders = ", ".join("?" for _ in batch)
            for name, (table, fields) in self._AGENT_TABLES.items():
                frame = connection.execute(
                    f"SELECT agent_id, {fields} FROM {table} WHERE agent_id IN ({placeholders})",
                    list(batch),
                ).fetchdf()
                self._agent_frames[name], self._empty_agent_frames[name] = self._split(
                    frame=frame, key="agent_id"
                )
            # Preserve the same executed-volume * executed-price aggregation and
            # ordering as the existing single-agent query (not inventory changes).
            activity = connection.execute(
                f"""
                SELECT agent_id, day, asset_id, order_side,
                       SUM(executed_volume * executed_price) AS native_turnover
                FROM market_trades
                WHERE agent_id IN ({placeholders}) AND order_side IN (-1, 1)
                GROUP BY agent_id, day, asset_id, order_side
                ORDER BY agent_id, day, asset_id, order_side
                """,
                list(batch),
            ).fetchdf()
            self._agent_frames["trade_activity"], self._empty_agent_frames["trade_activity"] = (
                self._split(frame=activity, key="agent_id")
            )
        self._batch = batch

    def _agent_frame(self, *, name: str, agent_id: int) -> pd.DataFrame:
        if not self._bulk:
            if name == "trade_activity":
                return load_agent_daily_trade_value(repository=self._repository, agent_id=agent_id)
            return getattr(self._repository, f"get_eod_{name}")(agent_id=agent_id)
        self._load_batch(agent_id=agent_id)
        frame = self._agent_frames[name].get(agent_id, self._empty_agent_frames[name])
        if name == "trade_activity" and frame.empty:
            return pd.DataFrame(columns=COLUMNS)
        return frame.copy()

    def get_eod_positions(self, *, agent_id: int) -> pd.DataFrame:
        return self._agent_frame(name="positions", agent_id=agent_id)

    def get_eod_futures_positions(self, *, agent_id: int) -> pd.DataFrame:
        return self._agent_frame(name="futures_positions", agent_id=agent_id)

    def get_eod_cash(self, *, agent_id: int) -> pd.DataFrame:
        return self._agent_frame(name="cash", agent_id=agent_id)

    def get_eod_portfolio_values(self, *, agent_id: int) -> pd.DataFrame:
        return self._agent_frame(name="portfolio_values", agent_id=agent_id)

    def trade_activity(self, *, agent_id: int) -> pd.DataFrame:
        return self._agent_frame(name="trade_activity", agent_id=agent_id)

    def _market_frame(self, *, name: str, identity: int) -> pd.DataFrame:
        key = "asset_id" if name == "prices" else "index_id"
        if not self._bulk:
            # Cache only within this report invocation, even for a remote DB.
            # Its repository remains the source of truth for the query.
            frames = self._market_frames.setdefault(name, {})
            if identity not in frames:
                frames[identity] = getattr(self._repository, f"get_eod_{name}")(**{key: identity})
            return frames[identity].copy()
        if name not in self._market_frames:
            table = "eod_prices" if name == "prices" else "eod_index_values"
            fields = "day, open, high, low, close"
            if name == "prices":
                fields += ", volume, theoretical"
            with PhaseTimings.report_measure("db.price_batch"):
                frame = self._repository.connection.execute(
                    f"SELECT {key}, {fields} FROM {table}"
                ).fetchdf()
            self._market_frames[name], self._empty_market_frames[name] = self._split(
                frame=frame, key=key
            )
        return self._market_frames[name].get(identity, self._empty_market_frames[name]).copy()

    def get_eod_prices(self, *, asset_id: int) -> pd.DataFrame:
        return self._market_frame(name="prices", identity=asset_id)

    def get_eod_index_values(self, *, index_id: int) -> pd.DataFrame:
        return self._market_frame(name="index_values", identity=index_id)

    def closing_marks(self, *, asset_id: int) -> dict[int, float]:
        """Exactly the existing portfolio plot's EOD marks, prepared once."""
        if asset_id not in self._closing_marks:
            self._closing_marks[asset_id] = closing_marks(
                frame=self.get_eod_prices(asset_id=asset_id), asset_id=asset_id
            )
        return self._closing_marks[asset_id]
