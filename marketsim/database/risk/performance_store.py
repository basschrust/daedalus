"""EOD performance persistence, DuckDB and Snowflake compatible.

The risk application never writes SQL.  Existing position, cash, price, and
index tables remain authoritative; performance tables are derived observations.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import pandas as pd

from marketsim.risk.performance_metrics import summarise_returns

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent

DAILY_COLUMNS = (
    "day",
    "agent_id",
    "equity",
    "previous_equity",
    "apl",
    "apl_return",
    "hpl",
    "hpl_return",
    "benchmark_id",
    "benchmark_close",
    "benchmark_return",
    "status",
)
METRIC_COLUMNS = (
    "day",
    "agent_id",
    "pnl_basis",
    "observations",
    "benchmark_observations",
    "status",
    "cumulative_return",
    "annualized_return",
    "annualized_volatility",
    "sharpe",
    "max_drawdown",
    "tracking_error",
    "information_ratio",
    "beta",
    "correlation",
    "alpha_annualized",
)
DAILY_DDL = """CREATE TABLE IF NOT EXISTS eod_agent_performance (
    day INTEGER, agent_id INTEGER, equity DOUBLE, previous_equity DOUBLE,
    apl DOUBLE, apl_return DOUBLE, hpl DOUBLE, hpl_return DOUBLE,
    benchmark_id INTEGER, benchmark_close DOUBLE, benchmark_return DOUBLE,
    status VARCHAR
)"""
METRIC_DDL = """CREATE TABLE IF NOT EXISTS eod_agent_performance_metrics (
    day INTEGER, agent_id INTEGER, pnl_basis VARCHAR, observations INTEGER,
    benchmark_observations INTEGER, status VARCHAR,
    cumulative_return DOUBLE, annualized_return DOUBLE,
    annualized_volatility DOUBLE, sharpe DOUBLE, max_drawdown DOUBLE,
    tracking_error DOUBLE, information_ratio DOUBLE, beta DOUBLE,
    correlation DOUBLE, alpha_annualized DOUBLE
)"""


class PerformanceStore:
    """Scoped DB adapter; instantiated during EOD, never as a trading agent."""

    def __init__(self, repository):
        self.connection = repository.connection
        self.repository = repository
        self._mark_cache: dict[int, dict[int, Decimal]] = {}
        self._benchmark_cache: dict[int, tuple[int | None, float | None]] = {}
        self.snowflake = repository.__class__.__name__ == "SnowflakeRepository"
        self.placeholder = "%s" if self.snowflake else "?"

    def execute(self, sql: str, values: tuple = ()) -> None:
        if self.snowflake:
            with self.connection.cursor() as cursor:
                cursor.execute(sql, values)
        else:
            self.connection.execute(sql, values)

    def rows(self, sql: str, values: tuple = ()) -> list[tuple]:
        if self.snowflake:
            with self.connection.cursor() as cursor:
                cursor.execute(sql, values)
                return cursor.fetchall()
        return self.connection.execute(sql, values).fetchall()

    def prepare(self) -> None:
        if getattr(self.repository, "_performance_tables_ready", False):
            return
        self.execute(DAILY_DDL)
        self.execute(METRIC_DDL)
        self.repository._performance_tables_ready = True

    def prior_equity(self, *, day: int, agent_id: int) -> Decimal | None:
        sql = (
            "SELECT portfolio_value FROM eod_agent_portfolio_value "
            f"WHERE day={self.placeholder} AND agent_id={self.placeholder}"
        )
        records = self.rows(sql, (day - 1, agent_id))
        if len(records) > 1:
            raise ValueError(f"Duplicate EOD equity day={day - 1}, agent={agent_id}")
        return Decimal(str(records[0][0])) if records else None

    def benchmark(self, *, day: int) -> tuple[int | None, float | None]:
        if day in self._benchmark_cache:
            return self._benchmark_cache[day]
        sql = (
            "SELECT idx.index_id, v.close FROM securities_indices idx "
            "JOIN eod_index_values v ON v.index_id = idx.index_id "
            f"WHERE v.day = {self.placeholder} "
            "AND (UPPER(idx.name) = 'WIG20' OR UPPER(idx.short_name) = 'WIG20') "
            "ORDER BY idx.index_id"
        )
        records = self.rows(sql, (day,))
        if not records:
            result = (None, None)
        elif len(records) > 1:
            raise ValueError("Multiple WIG20 EOD benchmark closes")
        else:
            result = int(records[0][0]), float(records[0][1])
        self._benchmark_cache[day] = result
        return result

    def _prior_positions(self, *, day: int, agent_id: int, futures: bool) -> list[tuple]:
        table = "eod_agent_futures_position" if futures else "eod_agent_positions"
        return self.rows(
            f"SELECT asset_id, position FROM {table} "
            f"WHERE day={self.placeholder} AND agent_id={self.placeholder}",
            (day - 1, agent_id),
        )

    def _marks(self, *, day: int, asset_id: int) -> Decimal:
        if day not in self._mark_cache:
            items = self.rows(
                f"SELECT asset_id, close FROM eod_prices WHERE day={self.placeholder}",
                (day,),
            )
            marks: dict[int, Decimal] = {}
            for key, raw in items:
                key = int(key)
                if key in marks:
                    raise ValueError(f"Duplicate EOD mark for asset {key} day {day}")
                if raw is not None:
                    marks[key] = Decimal(str(raw))
            self._mark_cache[day] = marks
            for stale in list(self._mark_cache):
                if stale < day - 1:
                    del self._mark_cache[stale]
        if asset_id not in self._mark_cache[day]:
            raise ValueError(f"Missing EOD mark for asset {asset_id}, day {day}")
        price = self._mark_cache[day][asset_id]
        if not price.is_finite() or price <= 0:
            raise ValueError(f"Invalid EOD mark for asset {asset_id}, day {day}")
        return price

    def _cash_rows(self, *, day: int, agent_id: int) -> list[tuple]:
        return self.rows(
            f"SELECT currency, cash FROM eod_agent_cash WHERE day={self.placeholder} "
            f"AND agent_id={self.placeholder}",
            (day - 1, agent_id),
        )

    def _collateral_rows(self, *, day: int, agent_id: int) -> list[tuple]:
        return self.rows(
            "SELECT v.asset_id, v.collateral FROM eod_agent_futures_value v "
            f"WHERE v.day={self.placeholder} AND v.agent_id={self.placeholder}",
            (day - 1, agent_id),
        )

    def hypothetical_pnl(self, *, agent: Agent, day: int) -> float:
        """Revalue frozen day-(t-1) cash, securities, and futures positions.

        Futures use contract variation rather than full notional FX exposure.
        Returns unavailable on any missing price/FX observation, never zero.
        """
        previous = day - 1
        convert = agent.fx_rate_provider.convert
        target = agent.base_currency

        def value(amount: Decimal, currency: str, session: int) -> Decimal:
            if amount == 0:
                return Decimal(0)
            result = convert(amount, day=session, base=currency, quote=target)
            return Decimal(str(result))

        pnl = Decimal(0)
        markets = {**agent.abandoned_markets, **agent.markets}
        for currency, balance in self._cash_rows(day=day, agent_id=agent.agent_id):
            amount = Decimal(str(balance))
            pnl += value(amount, currency, day) - value(amount, currency, previous)
        # Futures collateral is frozen cash blocked at the clearing house.
        for asset_id, collateral in self._collateral_rows(day=day, agent_id=agent.agent_id):
            amount = Decimal(str(collateral))
            if amount:
                market = markets[int(asset_id)]
                pnl += value(amount, market.currency, day) - value(
                    amount, market.currency, previous
                )
        for asset_id, quantity in self._prior_positions(
            day=day, agent_id=agent.agent_id, futures=False
        ):
            quantity = int(quantity)
            if not quantity:
                continue
            market = markets[int(asset_id)]
            if market.instrument_class == "future":
                continue
            multiplier = (
                Decimal(str(market.multiplier))
                if market.instrument_class == "option"
                else Decimal(1)
            )
            p0 = self._marks(day=previous, asset_id=int(asset_id))
            p1 = self._marks(day=day, asset_id=int(asset_id))
            units = Decimal(quantity) * multiplier
            pnl += value(units * p1, market.currency, day) - value(
                units * p0, market.currency, previous
            )
        for asset_id, quantity in self._prior_positions(
            day=day, agent_id=agent.agent_id, futures=True
        ):
            quantity = int(quantity)
            if not quantity:
                continue
            market = markets[int(asset_id)]
            multiplier = Decimal(str(market.multiplier))
            change = self._marks(day=day, asset_id=int(asset_id)) - self._marks(
                day=previous, asset_id=int(asset_id)
            )
            pnl += value(Decimal(quantity) * multiplier * change, market.currency, day)
        return float(pnl)

    def history(self, *, agent_id: int) -> pd.DataFrame:
        values = self.rows(
            "SELECT " + ", ".join(DAILY_COLUMNS) + " FROM eod_agent_performance "
            f"WHERE agent_id={self.placeholder} ORDER BY day",
            (agent_id,),
        )
        return pd.DataFrame(values, columns=DAILY_COLUMNS)

    def _insert(self, table: str, columns: tuple[str, ...], item: dict) -> None:
        columns_sql = ", ".join(columns)
        slots = ", ".join([self.placeholder] * len(columns))
        self.execute(
            f"INSERT INTO {table} ({columns_sql}) VALUES ({slots})",
            tuple(item.get(column) for column in columns),
        )

    def record(self, *, agent: Agent, day: int) -> None:
        self.prepare()
        prior = self.prior_equity(day=day, agent_id=agent.agent_id)
        equity = Decimal(str(agent.portfolio_value))
        ident, bench = self.benchmark(day=day)
        _, old_bench = self.benchmark(day=day - 1) if day > 0 else (None, None)
        b_ret = (
            bench / old_bench - 1
            if bench is not None and old_bench is not None and old_bench > 0
            else None
        )
        apl = float(equity - prior) if prior is not None else None
        a_ret = (apl / float(prior)) if prior is not None and prior > 0 else None
        hpl = None
        status = "FIRST_EOD" if prior is None else "OK"
        if prior is not None:
            try:
                hpl = self.hypothetical_pnl(agent=agent, day=day)
            except (ValueError, TypeError, KeyError, ArithmeticError, LookupError) as exc:
                status = "HPL_UNAVAILABLE"
                # Missing quotes are a data-coverage issue, not zero P&L.
                agent.logger.warning(f"HPL unavailable: agent={agent.agent_id}, day={day}: {exc}")
        if prior is not None and prior <= 0:
            status = "NONPOSITIVE_EQUITY"
        if b_ret is None and status == "OK":
            status = "BENCHMARK_UNAVAILABLE"
        h_ret = (
            (hpl / float(prior)) if hpl is not None and prior is not None and prior > 0 else None
        )
        item = dict(
            day=day,
            agent_id=agent.agent_id,
            equity=float(equity),
            previous_equity=float(prior) if prior is not None else None,
            apl=apl,
            apl_return=a_ret,
            hpl=hpl,
            hpl_return=h_ret,
            benchmark_id=ident,
            benchmark_close=bench,
            benchmark_return=b_ret,
            status=status,
        )
        # Idempotence is important when an EOD step is retried.
        self.execute(
            f"DELETE FROM eod_agent_performance WHERE day={self.placeholder} "
            f"AND agent_id={self.placeholder}",
            (day, agent.agent_id),
        )
        self._insert("eod_agent_performance", DAILY_COLUMNS, item)
        history = self.history(agent_id=agent.agent_id)
        for basis in ("APL", "HPL"):
            snapshot = summarise_returns(
                agent_id=agent.agent_id, day=day, basis=basis, history=history
            )
            self.execute(
                f"DELETE FROM eod_agent_performance_metrics WHERE day={self.placeholder} "
                f"AND agent_id={self.placeholder} AND pnl_basis={self.placeholder}",
                (day, agent.agent_id, basis),
            )
            self._insert("eod_agent_performance_metrics", METRIC_COLUMNS, snapshot)


def record_performance(agent: Agent, *, day: int) -> None:
    """Agent EOD extension for native repositories only; mocks remain untouched."""
    if agent.repository.__class__.__module__ not in {
        "marketsim.database.connectors.duckdb_storage",
        "marketsim.database.connectors.snowflake_storage",
    }:
        return
    store = getattr(agent.repository, "_performance_store", None)
    if store is None:
        store = PerformanceStore(agent.repository)
        agent.repository._performance_store = store
    store.record(agent=agent, day=day)
