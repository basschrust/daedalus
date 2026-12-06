"""Readable portfolio performance overview using existing per-run EOD tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marketsim.database.risk.performance_reporting_queries import load_performance_data

plt.switch_backend("Agg")


def _fmt(value: float | None, *, percent: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{100 * value:+.1f}%" if percent else f"{value:+.2f}"


def write_performance_report(*, db_path: Path, output_dir: Path, max_agents: int = 6) -> list[Path]:
    """Export daily, latest, and group CSVs with one WIG20 comparison chart.

    Previous simulations without the new schema are supported: no backfill or
    accidental modification of their source DuckDB is attempted.
    """
    daily, metrics, agents = load_performance_data(db_path=db_path)
    if daily.empty:
        print("Performance: no EOD performance observations in this run yet.")
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = agents.copy()
    labels["group_name"] = labels["group_name"].fillna("Unclassified")
    daily = daily.merge(labels, on="agent_id", how="left", validate="many_to_one")
    metrics = metrics.merge(labels, on="agent_id", how="left", validate="many_to_one")
    daily.to_csv(output_dir / "performance_daily.csv", index=False)
    latest_day = metrics.day.max()
    latest = metrics.loc[metrics.day == latest_day].copy()
    latest = latest.sort_values(["pnl_basis", "agent_id"])
    latest.to_csv(output_dir / "performance_agents.csv", index=False)

    def safe_median(values: pd.Series) -> float:
        finite = pd.to_numeric(values, errors="coerce").dropna()
        return float(finite.median()) if not finite.empty else float("nan")

    groups = (
        latest.groupby(["group_name", "pnl_basis"], dropna=False)
        .agg(
            agents=("agent_id", "nunique"),
            median_sharpe=("sharpe", safe_median),
            median_cumulative_return=("cumulative_return", safe_median),
            median_information_ratio=("information_ratio", safe_median),
        )
        .reset_index()
    )
    # Group medians are descriptive comparisons, not a pooled group portfolio.
    groups.to_csv(output_dir / "performance_groups.csv", index=False)

    apl = latest.loc[latest.pnl_basis == "APL"].copy()
    print(f"Performance: {len(apl)} portfolios, through EOD day {latest_day} (WIG20 benchmark).")
    if not apl.empty:
        ranked = apl.sort_values("sharpe", ascending=False, na_position="last").head(8)
        for row in ranked.itertuples():
            print(
                f"  {int(row.agent_id):>4} {str(row.group_name)[:18]:18} "
                f"Sharpe {_fmt(row.sharpe):>7}  "
                f"return {_fmt(row.cumulative_return, percent=True):>8}  "
                f"vs WIG20 IR {_fmt(row.information_ratio):>6} "
                f"({int(row.observations)} days; {row.status})"
            )
    missing_hpl = int(daily.loc[daily.day > daily.day.min(), "hpl"].isna().sum())
    if missing_hpl:
        print(f"  HPL unavailable in {missing_hpl} daily observations (see status in CSV).")
    print("  Sharpe uses a zero risk-free hurdle; IR compares daily returns to WIG20.")
    print("  Sharpe/IR require at least 20 eligible days; earlier values are n/a.")

    if len(daily.day.unique()) < 2:
        return []
    # Agents with the largest number of valid return observations are most
    # informative. Do not select by unusually high early Sharpe alone.
    chosen = (
        apl.sort_values(["observations", "agent_id"], ascending=[False, True])
        .head(max_agents)
        .agent_id.astype(int)
        .tolist()
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    bench = (
        daily.loc[daily.benchmark_close.notna(), ["day", "benchmark_close"]]
        .drop_duplicates("day")
        .sort_values("day")
    )
    if len(bench) >= 2:
        base = float(bench.benchmark_close.iloc[0])
        if base > 0:
            ax.plot(
                bench.day, bench.benchmark_close / base * 100, linewidth=2.5, label="WIG20 = 100"
            )
    for agent_id in chosen:
        series = daily.loc[daily.agent_id == agent_id].sort_values("day")
        equity = pd.to_numeric(series.equity, errors="coerce")
        if equity.empty or not np.isfinite(equity.to_numpy(dtype=float)).all():
            continue
        start = float(equity.iloc[0])
        if start > 0:
            ax.plot(series.day, equity / start * 100, alpha=0.8, label=f"Agent {agent_id}")
    ax.set(
        title="Portfolio equity versus WIG20 (normalized to first EOD = 100)",
        xlabel="Simulation day",
        ylabel="Normalized level",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    path = output_dir / "performance_vs_wig20.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]
