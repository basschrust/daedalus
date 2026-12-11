"""Read-only performance queries for one completed simulation DuckDB."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marketsim.database.risk.performance_store import DAILY_COLUMNS, METRIC_COLUMNS


def load_performance_data(
    *,
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import duckdb

    if not db_path.is_file():
        raise FileNotFoundError(f"Simulation database not found: {db_path}")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        tables = {str(row[0]).lower() for row in conn.execute("SHOW TABLES").fetchall()}
        required = {"eod_agent_performance", "eod_agent_performance_metrics", "agent_definitions"}
        if required - tables:
            return (
                pd.DataFrame(columns=DAILY_COLUMNS),
                pd.DataFrame(columns=METRIC_COLUMNS),
                pd.DataFrame(columns=["agent_id", "group_name", "name"]),
            )
        daily = conn.execute(
            "SELECT "
            + ", ".join(DAILY_COLUMNS)
            + " FROM eod_agent_performance ORDER BY day, agent_id"
        ).fetchdf()
        metrics = conn.execute(
            "SELECT "
            + ", ".join(METRIC_COLUMNS)
            + " FROM eod_agent_performance_metrics ORDER BY day, agent_id, pnl_basis"
        ).fetchdf()
        agents = conn.execute("SELECT agent_id, group_name, name FROM agent_definitions").fetchdf()
    if daily.duplicated(["day", "agent_id"]).any():
        raise ValueError("Duplicate daily agent performance records")
    if metrics.duplicated(["day", "agent_id", "pnl_basis"]).any():
        raise ValueError("Duplicate EOD performance metric records")
    if agents.agent_id.duplicated().any():
        raise ValueError("Duplicate agent IDs in performance reporting")
    return daily, metrics, agents
