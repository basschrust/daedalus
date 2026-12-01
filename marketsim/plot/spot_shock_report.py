"""Run-scoped risk-report CSVs and plots for finite WIG20 spot shocks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from marketsim.database.risk.scenario_greeks_queries import load_scenario_greek_history


def agent_scenario_totals(*, agent_rows: pd.DataFrame) -> pd.DataFrame:
    """Net sensitivities over options, preserving signed EoD agent positions."""
    columns = (
        "shocked_gamma_equivalent",
        "shadow_gamma_equivalent",
        "scenario_pnl_equivalent",
        "delta_hedged_pnl_equivalent",
    )
    if agent_rows.empty:
        return pd.DataFrame(columns=["day", "agent_id", "shock_pct", *columns])
    return (
        agent_rows.groupby(["day", "agent_id", "shock_pct"], as_index=False)[list(columns)]
        .sum()
        .sort_values(["day", "agent_id", "shock_pct"])
    )


def _plot_options(*, options: pd.DataFrame, out: Path, top_options: int = 8) -> Path:
    """Option-level risk remains visible even if no agent holds a position."""
    latest = options.loc[options.day == options.day.max()]
    ranked = (
        latest.groupby("asset_id")["shadow_gamma"]
        .apply(lambda x: x.abs().max())
        .sort_values(ascending=False)
        .head(top_options)
        .index.tolist()
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for asset_id in ranked:
        frame = latest.loc[latest.asset_id == asset_id].sort_values("shock_pct")
        axes[0].plot(frame.shock_pct, frame.shocked_gamma, marker="o", label=f"Option {asset_id}")
        axes[1].plot(frame.shock_pct, frame.shadow_gamma, marker="o", label=f"Option {asset_id}")
    for ax, title in zip(axes, ("Gamma at shocked spot", "Finite-move shadow gamma")):
        ax.set_title(title)
        ax.set_ylabel("Per-unit option gamma (1 / WIG20 point²)")
        ax.grid(alpha=0.25)
        ax.axhline(0, linewidth=0.8, alpha=0.5)
        ax.axvline(0, linewidth=0.8, alpha=0.5)
        ax.legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel("WIG20 spot shock (%)")
    fig.suptitle(f"WIG20 individual options — simulation day {int(latest.day.max())}")
    fig.tight_layout()
    target = out / "wig20_option_shocked_and_shadow_gamma.png"
    fig.savefig(target, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return target


def _plot_last_day(*, totals: pd.DataFrame, out: Path, top_agents: int = 8) -> Path:
    latest = totals.loc[totals.day == totals.day.max()]
    ranked = (
        latest.groupby("agent_id")["shadow_gamma_equivalent"]
        .apply(lambda x: x.abs().max())
        .sort_values(ascending=False)
        .head(top_agents)
        .index.tolist()
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for agent_id in ranked:
        frame = latest.loc[latest.agent_id == agent_id].sort_values("shock_pct")
        axes[0].plot(
            frame.shock_pct, frame.shocked_gamma_equivalent, marker="o", label=f"Agent {agent_id}"
        )
        axes[1].plot(
            frame.shock_pct, frame.shadow_gamma_equivalent, marker="o", label=f"Agent {agent_id}"
        )
    for ax, title in zip(
        axes,
        ("Gamma evaluated at shocked WIG20", "Shadow gamma: effective curvature over entire move"),
    ):
        ax.set_title(title)
        ax.set_ylabel("Net option gamma (PLN / WIG20 point²)")
        ax.axhline(0, linewidth=0.8, alpha=0.5)
        ax.axvline(0, linewidth=0.8, alpha=0.5)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8, ncol=2)
    axes[-1].set_xlabel("WIG20 spot shock (%)")
    fig.suptitle(
        f"WIG20 option risk — simulation day {int(latest.day.max())}\n"
        "Selected agents ranked by maximum |shadow gamma|; option positions only"
    )
    fig.tight_layout()
    target = out / "wig20_shocked_and_shadow_gamma.png"
    fig.savefig(target, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return target


def _plot_evolution(*, totals: pd.DataFrame, out: Path) -> Path:
    chosen = totals.loc[totals.shock_pct.isin((-20.0, -10.0, 0.0, 10.0, 20.0))]
    portfolio = chosen.groupby(["day", "shock_pct"], as_index=False)[
        ["shocked_gamma_equivalent", "shadow_gamma_equivalent"]
    ].sum()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for shock_pct, frame in portfolio.groupby("shock_pct"):
        frame = frame.sort_values("day")
        label = f"{shock_pct:+g}%"
        axes[0].plot(frame.day, frame.shocked_gamma_equivalent, label=label)
        axes[1].plot(frame.day, frame.shadow_gamma_equivalent, label=label)
    for ax, name in zip(axes, ("Shocked gamma", "Shadow gamma")):
        ax.set_ylabel(f"{name} (PLN / point²)")
        ax.grid(alpha=0.25)
        ax.legend(title="WIG20 shock", fontsize=8, ncol=5)
        ax.axhline(0, linewidth=0.8, alpha=0.5)
    axes[-1].set_xlabel("Simulation day (EoD)")
    fig.suptitle("WIG20 options: aggregate agent exposures (signed positions, no futures hedges)")
    fig.tight_layout()
    target = out / "wig20_shadow_gamma_evolution.png"
    fig.savefig(target, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return target


def write_spot_shock_report(*, db_path: Path, output_dir: Path) -> list[Path]:
    """Append scenario report to a run-specific risk_report; older runs are no-op."""
    # Old report tests and older runs may provide only an empty placeholder file.
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return []
    options, agents = load_scenario_greek_history(db_path=db_path)
    if options.empty:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    option_csv = output_dir / "wig20_option_scenario_greeks.csv"
    agent_csv = output_dir / "wig20_agent_option_scenario_greeks.csv"
    totals_csv = output_dir / "wig20_agent_shadow_gamma_totals.csv"
    options.to_csv(option_csv, index=False)
    agents.to_csv(agent_csv, index=False)
    totals = agent_scenario_totals(agent_rows=agents)
    totals.to_csv(totals_csv, index=False)
    plots: list[Path] = [_plot_options(options=options, out=output_dir)]
    if not totals.empty:
        plots.append(_plot_last_day(totals=totals, out=output_dir))
        plots.append(_plot_evolution(totals=totals, out=output_dir))
    return plots
