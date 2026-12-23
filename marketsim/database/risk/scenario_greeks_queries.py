"""Backend-bound persistence and offline queries for EoD spot-shock Greeks.

All SQL stays in the database layer. The simulation owns the connection;
reporting opens its own read-only connection only after a run finishes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from marketsim.database.connectors.duckdb_batch import DuckDBBatch
from marketsim.utils.eod_mode import EodMode

_OPTION_COLUMNS = (
    "day",
    "asset_id",
    "underlying_id",
    "calibration_id",
    "shock_pct",
    "base_spot",
    "shocked_spot",
    "annual_sigma",
    "base_delta",
    "base_gamma",
    "shocked_delta",
    "shocked_gamma",
    "shadow_gamma",
    "price_change",
    "delta_hedged_pnl",
    "multiplier",
    "model",
)
_AGENT_COLUMNS = (
    "day",
    "agent_id",
    "asset_id",
    "underlying_id",
    "calibration_id",
    "shock_pct",
    "position",
    "multiplier",
    "shocked_gamma_equivalent",
    "shadow_gamma_equivalent",
    "scenario_pnl_equivalent",
    "delta_hedged_pnl_equivalent",
)


def _snowflake(repository: Any) -> bool:
    module = type(repository.connection).__module__.lower()
    if "snowflake" in module:
        return True
    if "duckdb" in module:
        return False
    raise TypeError(f"Unsupported scenario Greeks repository backend: {module}")


def ensure_scenario_greek_tables(*, repository: Any) -> None:
    """Create new tables without touching the existing Greeks schemas."""
    integer = "NUMBER(38,0)" if _snowflake(repository) else "INTEGER"
    option_columns = (
        f"day {integer}, asset_id {integer}, underlying_id {integer}, "
        "calibration_id VARCHAR, shock_pct DOUBLE, base_spot DOUBLE, "
        "shocked_spot DOUBLE, annual_sigma DOUBLE, base_delta DOUBLE, "
        "base_gamma DOUBLE, shocked_delta DOUBLE, shocked_gamma DOUBLE, "
        "shadow_gamma DOUBLE, price_change DOUBLE, delta_hedged_pnl DOUBLE, "
        "multiplier DOUBLE, model VARCHAR"
    )
    agent_columns = (
        f"day {integer}, agent_id {integer}, asset_id {integer}, "
        f"underlying_id {integer}, calibration_id VARCHAR, shock_pct DOUBLE, "
        f"position {integer}, multiplier DOUBLE, shocked_gamma_equivalent DOUBLE, "
        "shadow_gamma_equivalent DOUBLE, scenario_pnl_equivalent DOUBLE, "
        "delta_hedged_pnl_equivalent DOUBLE"
    )
    cursor = repository.connection.cursor()
    try:
        cursor.execute(f"CREATE TABLE IF NOT EXISTS eod_option_scenario_greeks ({option_columns})")
        cursor.execute(
            f"CREATE TABLE IF NOT EXISTS eod_agent_option_scenario_greeks ({agent_columns})"
        )
    finally:
        cursor.close()


def persist_scenario_greek_results(
    *,
    repository: Any,
    day: int,
    calibration_id: str,
    option_rows: Sequence[tuple],
    agent_rows: Sequence[tuple],
) -> None:
    """Replace one day's scenario snapshot atomically (checkpoint/resume-safe)."""
    marker = "%s" if _snowflake(repository) else "?"
    for rows, columns in ((option_rows, _OPTION_COLUMNS), (agent_rows, _AGENT_COLUMNS)):
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"Invalid scenario Greeks row: expected {len(columns)} fields")
            if row[0] != day or row[3 if columns is _OPTION_COLUMNS else 4] != calibration_id:
                raise ValueError("Scenario Greeks row does not match day/calibration")
            if not all(math.isfinite(float(value)) for value in row if isinstance(value, float)):
                raise ValueError("Non-finite scenario Greek value")
    cursor = repository.connection.cursor()
    try:
        cursor.execute("BEGIN TRANSACTION")
        try:
            for table, rows, columns in (
                ("eod_option_scenario_greeks", option_rows, _OPTION_COLUMNS),
                ("eod_agent_option_scenario_greeks", agent_rows, _AGENT_COLUMNS),
            ):
                cursor.execute(
                    f"DELETE FROM {table} WHERE day={marker} AND calibration_id={marker}",
                    (day, calibration_id),
                )
                if (
                    rows
                    and marker == "?"
                    and EodMode.optimized()
                    and DuckDBBatch.supports_rows(rows=rows)
                ):
                    DuckDBBatch.insert_rows(
                        connection=cursor, table=table, columns=columns, rows=rows
                    )
                elif rows:
                    colnames = ", ".join(columns)
                    placeholders = ", ".join([marker] * len(columns))
                    cursor.executemany(
                        f"INSERT INTO {table} ({colnames}) VALUES ({placeholders})",
                        list(rows),
                    )
            cursor.execute("COMMIT")
        except Exception:
            cursor.execute("ROLLBACK")
            raise
    finally:
        cursor.close()


def load_scenario_greek_history(*, db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gracefully handle older runs without scenario tables; never write the DB."""
    import duckdb

    with duckdb.connect(str(db_path), read_only=True) as conn:
        names = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        if "eod_option_scenario_greeks" not in names:
            return pd.DataFrame(columns=_OPTION_COLUMNS), pd.DataFrame(columns=_AGENT_COLUMNS)
        option_rows = conn.execute(
            "SELECT "
            + ", ".join(_OPTION_COLUMNS)
            + " FROM eod_option_scenario_greeks ORDER BY day, asset_id, shock_pct"
        ).df()
        if "eod_agent_option_scenario_greeks" not in names:
            return option_rows, pd.DataFrame(columns=_AGENT_COLUMNS)
        agent_rows = conn.execute(
            "SELECT "
            + ", ".join(_AGENT_COLUMNS)
            + " FROM eod_agent_option_scenario_greeks ORDER BY day, agent_id, asset_id, shock_pct"
        ).df()
    return option_rows, agent_rows
