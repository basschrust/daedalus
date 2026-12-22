"""Read-only ledger diagnostics for counterfactual comparisons.

Reuse the v1 market fingerprint field definitions. Diagnostic ordering is
chronological, unlike the market-first canonical ordering of the hashes.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from struct import pack

import duckdb

from marketsim.database.market_fingerprint import (
    _EXECUTION_QUERY,
    _ORDER_QUERY,
    _QUERY,
)


@dataclass(frozen=True)
class Difference:
    table: str
    key: tuple
    key_columns: tuple[str, ...]
    kind: str
    columns: tuple[str, ...]
    baseline: tuple | None
    candidate: tuple | None

    def __str__(self) -> str:
        fields = ", ".join(self.columns)
        location = ", ".join(
            f"{name}={value!r}" for name, value in zip(self.key_columns, self.key, strict=True)
        )
        return (
            f"{self.table}: {self.kind} at ({location}); fields={fields}; "
            f"baseline={self.baseline!r}; candidate={self.candidate!r}"
        )


@dataclass(frozen=True)
class _Table:
    name: str
    query: str
    keys: tuple[str, ...]
    scoped: bool = False


def _chronological(query: str, keys: tuple[str, ...]) -> str:
    return query.rsplit("ORDER BY", 1)[0] + " ORDER BY " + ", ".join(keys)


def _market_table(name: str, query: str, keys: tuple[str, ...]) -> _Table:
    return _Table(name, _chronological(query, keys), keys)


MARKET_TABLES = (
    _market_table("market_prices", _QUERY, ("day", "time_tick", "asset_id")),
    _market_table(
        "market_executions", _EXECUTION_QUERY, ("day", "time_tick", "asset_id", "event_seq")
    ),
    _market_table("market_orders", _ORDER_QUERY, ("day", "time", "asset_id", "order_id")),
)


def _replay_table(name: str, keys: tuple[str, ...], values: tuple[str, ...]) -> _Table:
    fields = ", ".join((*keys, *values))
    return _Table(name, f"SELECT {fields} FROM {name} ORDER BY {fields}", keys)


# Strict replay adds observations that the public v1 traded-market hashes
# deliberately omit. Use the same binary64 equality as the other comparisons.
_OHLC = ("open", "high", "low", "close")
_OHLCV = (*_OHLC, "volume")
REPLAY_TABLES = (
    _replay_table("market_prices", ("day", "time_tick", "asset_id"), (*_OHLCV, "theoretical")),
    _replay_table("eod_prices", ("day", "asset_id"), (*_OHLCV, "theoretical")),
    _replay_table("market_index_values", ("day", "time_tick", "index_id"), _OHLC),
    _replay_table("eod_index_values", ("day", "index_id"), _OHLC),
    _replay_table(
        "market_future_rates",
        ("day", "time_tick", "contract_id"),
        (*_OHLCV, "lop", "theoretical"),
    ),
    _replay_table("eod_future_rates", ("day", "contract_id"), (*_OHLCV, "lop", "theoretical")),
    _replay_table("market_option_expiration", ("day", "asset_id"), ("exercise_price", "premium")),
    _replay_table(
        "risk_l2_instrument_statistics",
        ("calibration_id", "symbol"),
        ("mean_daily_return", "daily_sigma"),
    ),
    _replay_table(
        "risk_l2_pair_statistics",
        ("calibration_id", "symbol_1", "symbol_2"),
        ("covariance_daily",),
    ),
)


def _agent_table(name: str, keys: tuple[str, ...], values: tuple[str, ...]) -> _Table:
    fields = ", ".join((*keys, *values))
    # All identifiers here come from static definitions below, not user input.
    query = f"SELECT {fields} FROM {name} WHERE agent_id < ? ORDER BY {fields}"
    return _Table(name, query, keys, scoped=True)


# Compare original agents only. EOD cash, stock/option and futures positions,
# futures accounting and portfolio values are independent checks of persistence.
AGENT_TABLES = (
    _agent_table("eod_agent_positions", ("day", "agent_id", "asset_id"), ("position",)),
    _agent_table("eod_agent_futures_position", ("day", "agent_id", "asset_id"), ("position",)),
    _agent_table(
        "eod_agent_futures_value",
        ("day", "agent_id", "asset_id"),
        ("position", "avg_initial_price", "collateral", "unsettled_pnl", "settlement_price"),
    ),
    _agent_table("eod_agent_cash", ("day", "agent_id", "currency"), ("cash",)),
    _agent_table("eod_agent_portfolio_value", ("day", "agent_id"), ("portfolio_value",)),
)


# The hidden fundamental is an exogenous input. Market close and gap columns
# are deliberately excluded because they may legitimately change in treatment.
FUNDAMENTAL_TABLE = _Table(
    "eod_fundamental_values",
    "SELECT day, asset_id, symbol, fundamental_price, calibration_id, seed "
    "FROM eod_fundamental_values ORDER BY day, asset_id",
    ("day", "asset_id"),
)


def has_fundamentals(connection) -> bool:
    """The table is created only when the model actually records fundamentals."""
    with closing(connection.cursor()) as cursor:
        return (FUNDAMENTAL_TABLE.name,) in cursor.execute("SHOW TABLES").fetchall()


def _equal(a, b) -> bool:
    # Native DuckDB DOUBLE values are floats. Preserve the same binary64
    # equality contract as the fingerprints (including the sign of zero).
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        if not (isfinite(a) and isfinite(b)):
            raise ValueError("Nonfinite accounting or market value")
        return pack(">d", a) == pack(">d", b)
    return a == b


def _rows(cursor, batch_size: int):
    while rows := cursor.fetchmany(batch_size):
        yield from rows


def first_difference(
    baseline, candidate, table: _Table, *, original_agents: int, batch_size: int = 8192
) -> Difference | None:
    """Find the first divergent row in logical order, without loading a table.

    Orders are timestamped by submission, not the time of every lifecycle
    mutation. The result is a diagnostic location, not a causal attribution.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be positive")
    with closing(baseline.cursor()) as left, closing(candidate.cursor()) as right:
        params = (original_agents,) if table.scoped else ()
        left.execute(table.query, params)
        right.execute(table.query, params)
        columns = tuple(item[0].lower() for item in left.description)
        if columns != tuple(item[0].lower() for item in right.description):
            raise ValueError(f"Different schemas for {table.name}")
        indexes = tuple(columns.index(key) for key in table.keys)
        left_rows, right_rows = _rows(left, batch_size), _rows(right, batch_size)
        a, b = next(left_rows, None), next(right_rows, None)
        while a is not None or b is not None:
            ka = tuple(a[i] for i in indexes) if a is not None else None
            kb = tuple(b[i] for i in indexes) if b is not None else None
            if ka is not None and any(x is None for x in ka):
                raise ValueError(f"NULL logical key in {table.name}")
            if kb is not None and any(x is None for x in kb):
                raise ValueError(f"NULL logical key in {table.name}")
            if b is None or (a is not None and ka < kb):
                return Difference(
                    table.name, ka, table.keys, "missing in candidate", columns, a, None
                )
            if a is None or kb < ka:
                return Difference(
                    table.name, kb, table.keys, "extra in candidate", columns, None, b
                )
            changed = tuple(
                i for i, (x, y) in enumerate(zip(a, b, strict=True)) if not _equal(x, y)
            )
            if changed:
                return Difference(
                    table.name,
                    ka,
                    table.keys,
                    "changed",
                    tuple(columns[i] for i in changed),
                    tuple(a[i] for i in changed),
                    tuple(b[i] for i in changed),
                )
            a, b = next(left_rows, None), next(right_rows, None)
    return None


def added_agent_activity(connection, original_agents: int) -> tuple[int, int]:
    """Count original submissions and executions involving appended agents."""
    with closing(connection.cursor()) as cursor:
        orders = cursor.execute(
            "SELECT COUNT(*) FROM market_orders WHERE agent_id >= ? AND parent_id IS NULL",
            (original_agents,),
        ).fetchone()[0]
        executions = cursor.execute(
            "SELECT COUNT(*) FROM market_executions WHERE buy_agent_id >= ? OR sell_agent_id >= ?",
            (original_agents, original_agents),
        ).fetchone()[0]
    return int(orders), int(executions)


def validate_recorded_actors(
    connection, *, agent_groups: tuple[str, ...], markets: int, days: int
) -> None:
    """Guard against stale actor plans, out-of-range ledgers and missing EODs."""
    agents = len(agent_groups)
    with closing(connection.cursor()) as cursor:
        ids = cursor.execute(
            "SELECT agent_id, group_name FROM agent_definitions ORDER BY agent_id"
        ).fetchall()
        if ids != list(enumerate(agent_groups)):
            raise ValueError("Persisted agent IDs disagree with actor plan")
        ids = cursor.execute(
            "SELECT asset_id FROM securities_definition "
            "UNION ALL SELECT index_id FROM securities_indices "
            "UNION ALL SELECT contract_id FROM securities_futures ORDER BY asset_id"
        ).fetchall()
        if ids != [(i,) for i in range(markets)]:
            raise ValueError("Persisted market IDs disagree with actor plan")
        counts = cursor.execute(
            "SELECT day, COUNT(*), COUNT(DISTINCT agent_id), MIN(agent_id), MAX(agent_id), COUNT(portfolio_value) "
            "FROM eod_agent_portfolio_value GROUP BY day ORDER BY day"
        ).fetchall()
        expected = [(day, agents, agents, 0, agents - 1, agents) for day in range(days)]
        if counts != expected:
            raise ValueError("Incomplete or duplicate EOD agent valuations")
        for table in ("market_prices", "market_orders", "market_executions"):
            invalid = cursor.execute(
                f"SELECT COUNT(*) FROM {table} WHERE day IS NULL OR day < 0 OR day >= ? "
                "OR asset_id IS NULL OR asset_id < 0 OR asset_id >= ?",
                (days, markets),
            ).fetchone()[0]
            if invalid:
                raise ValueError(f"Out-of-range day or market ID in {table}")
        invalid = cursor.execute(
            "SELECT COUNT(*) FROM market_orders WHERE agent_id IS NULL OR agent_id < 0 OR agent_id >= ?",
            (agents,),
        ).fetchone()[0]
        if invalid:
            raise ValueError("Unknown agent in market_orders")
        invalid = cursor.execute(
            "SELECT COUNT(*) FROM market_executions WHERE buy_agent_id IS NULL OR sell_agent_id IS NULL "
            "OR buy_agent_id < 0 OR sell_agent_id < 0 OR buy_agent_id >= ? OR sell_agent_id >= ?",
            (agents, agents),
        ).fetchone()[0]
        if invalid:
            raise ValueError("Unknown agent in market_executions")


def open_run_database(path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open the authoritative terminal checkpoint without modifying it."""
    return duckdb.connect(str(path), read_only=True)


def recorded_worker_rosters(
    connection: duckdb.DuckDBPyConnection, *, days: int
) -> tuple[int, list[int]]:
    """Count registered agents and active tradable venues recorded each session."""
    with closing(connection.cursor()) as cursor:
        agents = int(cursor.execute("SELECT COUNT(*) FROM agent_definitions").fetchone()[0])
        counts = dict(
            cursor.execute(
                "SELECT day, COUNT(DISTINCT asset_id) FROM market_prices GROUP BY day"
            ).fetchall()
        )
    if not set(counts).issubset(range(days)):
        raise ValueError("Out-of-range market roster day")
    return agents, [int(counts.get(day, 0)) for day in range(days)]
