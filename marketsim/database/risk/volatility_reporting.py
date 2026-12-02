"""Read/write persisted underlying volatility assumptions for pricing and risk.

The simulation writes through its existing repository connection; reporting
opens the completed local DuckDB read-only in a separate process. No new DB
connection is opened during market operation.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from marketsim.database.risk.risk_queries import _connection, _placeholder

_CREATE = """
CREATE TABLE IF NOT EXISTS eod_option_pricing_volatility (
    day INTEGER, asset_id INTEGER, underlying_id INTEGER, underlying_symbol VARCHAR,
    as_of_date DATE, source VARCHAR, status VARCHAR,
    lookback_sessions INTEGER, min_returns INTEGER, annualization_days INTEGER,
    annual_sigma DOUBLE,
    PRIMARY KEY (day, asset_id)
)
"""


def record_option_pricing_volatility(
    *,
    repository: Any,
    day: int,
    asset_id: int,
    underlying_id: int,
    underlying_symbol: str,
    as_of_date: date | None,
    source: str,
    status: str,
    lookback_sessions: int,
    min_returns: int,
    annualization_days: int,
    annual_sigma: float,
) -> None:
    """Record the actual sigma used by this option's start-of-day BS mark.

    This is keyed by option and day; all options using the same index and
    configuration should carry the same sigma, rather than being averaged.
    Called after volatility has been refreshed, with no second connection.
    """
    from math import isfinite

    if source not in {"fixed", "historical"} or status not in {"fixed", "historical", "fallback"}:
        raise ValueError("Invalid option volatility source/status")
    if not isfinite(float(annual_sigma)) or float(annual_sigma) <= 0:
        raise ValueError("Invalid option pricing volatility")
    if not underlying_symbol.strip():
        raise ValueError("Option volatility underlying symbol missing")
    cursor = _connection(repository).cursor()
    try:
        # The table is shared by all options in a run; avoid thousands of
        # repeated DDL statements when the same index has many strikes.
        if not getattr(repository, "_option_volatility_table_ready", False):
            cursor.execute(_CREATE)
            repository._option_volatility_table_ready = True
        mark = _placeholder(repository)
        cursor.execute(
            f"SELECT annual_sigma, source, status, lookback_sessions, "
            f"min_returns, annualization_days FROM eod_option_pricing_volatility "
            f"WHERE day={mark} AND asset_id={mark}",
            (int(day), int(asset_id)),
        )
        existing = cursor.fetchone()
        values = (
            int(day),
            int(asset_id),
            int(underlying_id),
            underlying_symbol.upper(),
            as_of_date.isoformat() if as_of_date is not None else None,
            source,
            status,
            int(lookback_sessions),
            int(min_returns),
            int(annualization_days),
            float(annual_sigma),
        )
        if existing is not None:
            # A resumed run may repeat a SoD in exceptional recovery scenarios.
            # Never silently change a persisted price-model assumption.
            from math import isclose

            comparable = (
                float(existing[0]),
                str(existing[1]),
                str(existing[2]),
                int(existing[3]),
                int(existing[4]),
                int(existing[5]),
            )
            expected = (values[-1], source, status, values[7], values[8], values[9])
            if comparable[1:] != expected[1:] or not isclose(
                comparable[0], expected[0], rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(f"Conflicting pricing volatility on day {day}, option {asset_id}")
            return
        params = ",".join([mark] * len(values))
        cursor.execute(
            "INSERT INTO eod_option_pricing_volatility "
            "(day,asset_id,underlying_id,underlying_symbol,as_of_date,source,status,"
            "lookback_sessions,min_returns,annualization_days,annual_sigma) "
            f"VALUES ({params})",
            values,
        )
    finally:
        cursor.close()


def load_volatility_history(*, db_path: Path, symbol: str = "WIG20") -> pd.DataFrame:
    """Return every recorded pricing, VaR calibration and Greeks-input sigma.

    Historical runs made before this feature won't have pricing snapshots;
    their existing risk-calibration observations are still reported.
    Date denotes the last *observed* market close (no future look-ahead).
    """
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Simulation database not found: {path}")
    rows: list[dict] = []
    symbol = symbol.upper()
    with duckdb.connect(str(path), read_only=True) as conn:
        tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        if "eod_option_pricing_volatility" in tables:
            pricing = conn.execute(
                "SELECT day,asset_id,underlying_symbol,as_of_date,source,status,"
                "lookback_sessions,min_returns,annualization_days,annual_sigma "
                "FROM eod_option_pricing_volatility WHERE UPPER(underlying_symbol)=?",
                [symbol],
            ).fetchdf()
            for row in pricing.itertuples(index=False):
                if pd.isna(row.as_of_date):
                    # No trading-date reference: do not create misleading dates.
                    continue
                rows.append(
                    dict(
                        date=pd.Timestamp(row.as_of_date).normalize(),
                        day=int(row.day),
                        method="BS option pricing",
                        variant=f"{row.source} ({row.status})",
                        lookback_sessions=int(row.lookback_sessions),
                        min_returns=int(row.min_returns),
                        annualization_days=int(row.annualization_days),
                        annual_sigma=float(row.annual_sigma),
                        option_asset_id=int(row.asset_id),
                    )
                )
        cal_tables = {"risk_l2_instrument_statistics", "risk_calibration_history"}
        if cal_tables <= tables:
            risk = conn.execute(
                "SELECT h.day,h.as_of_date,h.lookback_sessions,s.daily_sigma "
                "FROM risk_calibration_history h "
                "JOIN risk_l2_instrument_statistics s USING (calibration_id) "
                "WHERE UPPER(s.symbol)=? ORDER BY h.day",
                [symbol],
            ).fetchdf()
            for row in risk.itertuples(index=False):
                rows.append(
                    dict(
                        date=pd.Timestamp(row.as_of_date).normalize(),
                        day=int(row.day),
                        method="VaR calibration",
                        variant="daily covariance (annualized)",
                        lookback_sessions=int(row.lookback_sessions),
                        min_returns=max(2, int(row.lookback_sessions) - 1),
                        annualization_days=252,
                        annual_sigma=float(row.daily_sigma) * (252.0**0.5),
                        option_asset_id=None,
                    )
                )
        greek_tables = {"risk_greeks_volatilities", "risk_calibration_history"}
        if greek_tables <= tables:
            greek = conn.execute(
                "SELECT h.day,h.as_of_date,h.lookback_sessions,g.annual_sigma "
                "FROM risk_calibration_history h "
                "JOIN risk_greeks_volatilities g USING (calibration_id) "
                "WHERE UPPER(g.symbol)=? ORDER BY h.day",
                [symbol],
            ).fetchdf()
            for row in greek.itertuples(index=False):
                rows.append(
                    dict(
                        date=pd.Timestamp(row.as_of_date).normalize(),
                        day=int(row.day),
                        method="EoD Greeks input",
                        variant="persisted annual sigma",
                        lookback_sessions=int(row.lookback_sessions),
                        min_returns=None,
                        annualization_days=None,
                        annual_sigma=float(row.annual_sigma),
                        option_asset_id=None,
                    )
                )
    columns = [
        "date",
        "day",
        "method",
        "variant",
        "lookback_sessions",
        "min_returns",
        "annualization_days",
        "annual_sigma",
        "option_asset_id",
    ]
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["date", "method", "variant", "option_asset_id"], na_position="last")
        .reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=columns)
    )
