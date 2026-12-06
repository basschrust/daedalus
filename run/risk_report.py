"""Offline VaR plots, Greeks and one-day Kupiec APL/HPL diagnostics.

Usage:
    python -m run.risk_report
    python -m run.risk_report --run-dir output/run_20261124_123456
    python -m run.risk_report --confidence 0.95 --horizon 5 --agents 1 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import yaml

from marketsim.database.risk.risk_reporting_queries import (
    load_derivative_exposure,
    load_risk_report_data,
    load_wig20_greeks,
)
from marketsim.market.historical_prices import load_historical_prices
from marketsim.plot.performance_report import write_performance_report
from marketsim.plot.risk_report import (
    add_var_percent,
    agent_ranking_plot,
    agent_summary,
    evolution_plots,
    greeks_evolution_plots,
    group_plot,
    group_summary,
    select_var,
)
from marketsim.plot.spot_shock_report import write_spot_shock_report
from marketsim.plot.volatility_report import write_volatility_report
from marketsim.risk.backtesting_runner import write_post_run_backtests
from marketsim.risk.var_backtesting import kupiec_report, one_day_apl

ROOT = Path(__file__).resolve().parents[1]


def latest_run_db(*, root: Path = ROOT) -> Path:
    """Use latest output/run_ directory containing a simulation DuckDB."""
    candidates = sorted((root / "output").glob("run_*/daedalus.duckdb"), reverse=True)
    if not candidates:
        raise FileNotFoundError("No output/run_*/daedalus.duckdb; use --run-dir")
    return candidates[0]


def _risk_modes(db_path: Path) -> tuple[bool, bool] | None:
    """Risk settings from the immutable configuration saved with this run."""
    snapshot = db_path.parent / "market_structure.yaml"
    if not snapshot.is_file():
        return None
    with snapshot.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid saved run configuration: {snapshot}")

    def enabled(section: str) -> bool:
        settings = config.get(section)
        if settings is None:
            return False
        if not isinstance(settings, dict) or not isinstance(settings.get("enabled", False), bool):
            raise ValueError(f"Invalid {section} settings in {snapshot}")
        return settings.get("enabled", False)

    return enabled("risk_var"), enabled("risk_greeks")


def _print_completion_summary(
    *,
    output_dir: Path,
    methods: set[str],
    levels: set[float],
    horizons: set[int],
    wig20_greeks: bool,
    apl_count: int | None,
    historical_hpl: bool,
) -> None:
    """Brief, truthful end-of-command summary derived from completed outputs."""
    print(f"Risk report ready: {output_dir.resolve()}")
    if methods:
        names = {
            "parametric": "parametric (delta-normal)",
            "historical": "historical simulation",
            "montecarlo": "Gaussian Monte Carlo",
        }
        ordered = [name for name in names if name in methods]
        ordered.extend(sorted(methods - set(names)))
        described = ", ".join(names.get(name, name) for name in ordered)
        levels_text = ", ".join(f"{100 * level:g}%" for level in sorted(levels))
        horizon_text = ", ".join(str(day) for day in sorted(horizons))
        print(f"  VaR: {described}; {levels_text}; horizons {horizon_text}d.")
    else:
        print("  VaR: not generated.")
    print(
        "  Greeks: WIG20 option Delta/Gamma (Black-Scholes, agent EoD exposure)."
        if wig20_greeks
        else "  Greeks: no WIG20 option Delta/Gamma available."
    )
    if apl_count is None:
        backtesting = "not performed (VaR unavailable)"
    elif apl_count:
        backtesting = f"Kupiec 1d APL ({apl_count} observations)"
        if historical_hpl:
            backtesting += (
                "; Christoffersen 1d APL; synthetic historical HPL (Kupiec, Christoffersen)"
            )
    else:
        backtesting = "not performed (no eligible one-day APL observations)"
        if historical_hpl:
            backtesting += "; synthetic historical HPL (Kupiec, Christoffersen)"
    print(f"  Backtesting: {backtesting}.")


def _greeks_only_report(*, db_path: Path, output_dir: Path) -> list[Path]:
    """Generate WIG20 option Greeks when VaR itself is not requested."""
    greeks = load_wig20_greeks(db_path)
    if greeks.empty:
        reason = greeks.attrs.get("diagnostic", "no WIG20 option Greeks recorded")
        print(f"Greeks: no plots ({reason}).")
        return []
    exposure = load_derivative_exposure(db_path)
    option_agents = sorted(
        exposure.loc[exposure["options_any_eod"] > 0, "agent_id"].astype(int).tolist()
    )
    greeks = greeks.loc[greeks["agent_id"].isin(option_agents)].copy()
    if greeks.empty:
        print("Greeks: no agents held WIG20 options at EoD; no plots.")
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    greeks.to_csv(output_dir / "greeks_wig20.csv", index=False)
    plots = greeks_evolution_plots(greeks, out=output_dir, agent_ids=option_agents)
    _print_completion_summary(
        output_dir=output_dir,
        methods=set(),
        levels=set(),
        horizons=set(),
        wig20_greeks=True,
        apl_count=None,
        historical_hpl=False,
    )
    return plots


def _historical_reporting_if_enabled(*, db_path: Path, output_dir: Path) -> bool:
    """Invoke the historical walk-forward model from the existing report command.

    Read the run's saved configuration, not the current, possibly modified YAML.
    Never fetch fresh Ikaros prices here: historical reports must be reproducible.
    """
    saved = db_path.parent / "market_structure.yaml"
    if not saved.is_file():
        return False
    with saved.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid saved run configuration: {saved}")
    settings = config.get("risk_backtesting") or {}
    if not isinstance(settings, dict):
        raise ValueError("Invalid risk_backtesting settings in run configuration")
    if not settings.get("enabled", False):
        return False
    # Checkpointed runs carry their own immutable historical input for portability.
    local = db_path.parent / "inputs" / "historical_ohlcv.csv"
    config_dir = db_path.parent if local.is_file() else ROOT / "input"
    historical = load_historical_prices(config=config, config_dir=config_dir)
    write_post_run_backtests(
        db_path=db_path,
        output_dir=output_dir,
        historical=historical,
        risk_config=config.get("risk_var") or {},
        settings=settings,
    )

    return True


def _performance_report_if_available(*, db_path: Path, output_dir: Path) -> list[Path]:
    """Export optional performance only when a real run database exists.

    Older mock-only risk reports have no database on disk, and tests for mode
    routing may deliberately use an empty placeholder file. Neither should
    trigger an unrelated DuckDB connection. A nonempty, invalid/locked run DB
    still raises normally: genuine database failures must not be hidden.
    """
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return []
    return write_performance_report(db_path=db_path, output_dir=output_dir)


def generate_report(
    *,
    db_path: Path,
    output_dir: Path,
    horizon: int = 1,
    confidence: float = 0.99,
    top_agents: int = 6,
    agents: list[int] | None = None,
    max_ranked: int = 25,
) -> list[Path]:
    """Read simulation only; save figures/CSVs under output_dir."""
    if horizon < 1 or not 0.5 < confidence < 1 or top_agents < 1 or max_ranked < 1:
        raise ValueError("Invalid horizon, confidence, top-agents or max-ranked value")

    modes = _risk_modes(db_path)
    if modes is not None and not modes[0]:
        print("VaR: not enabled in this scenario; skipping VaR plots and Kupiec test.")
        if modes[1]:
            plots = _greeks_only_report(db_path=db_path, output_dir=output_dir)
        else:
            print("Greeks: not enabled in this scenario; skipping Greeks plots.")
            plots = []
        scenario_plots = write_spot_shock_report(db_path=db_path, output_dir=output_dir)
        plots.extend(scenario_plots)
        if scenario_plots:
            print(f"  WIG20 shocked/shadow gamma: {len(scenario_plots)} charts")
        volatility_plot = write_volatility_report(db_path=db_path, output_dir=output_dir)
        if volatility_plot is not None:
            plots.append(volatility_plot)
            print(f"Volatility history: {volatility_plot}")
        plots.extend(_performance_report_if_available(db_path=db_path, output_dir=output_dir))
        if not plots:
            print("Risk report: nothing to generate.")
        return plots

    risk, equity = load_risk_report_data(db_path)
    exposure = load_derivative_exposure(db_path)
    greeks = load_wig20_greeks(db_path)
    greeks_diagnostic = greeks.attrs.get("diagnostic")
    risk = add_var_percent(risk)
    chosen = select_var(risk, horizon=horizon, confidence=confidence)
    summary = agent_summary(chosen)
    groups = group_summary(summary)
    summary = summary.merge(exposure, on="agent_id", how="left", validate="many_to_one")
    if summary["last_eod_day"].isna().any():
        unmatched = sorted(summary.loc[summary["last_eod_day"].isna(), "agent_id"].unique())
        raise ValueError(f"Derivative inventory unavailable for agent IDs: {unmatched}")
    derivative_columns = (
        "options_last_eod",
        "futures_last_eod",
        "options_any_eod",
        "futures_any_eod",
    )
    for column in derivative_columns:
        summary[column] = summary[column].fillna(0).astype(int)

    if agents is None:
        montecarlo = summary.loc[summary.method == "montecarlo"].sort_values(
            ["median_var_pct", "agent_id"], ascending=[False, True]
        )
        agents = montecarlo.agent_id.head(top_agents).astype(int).tolist()
        if not agents:
            agents = summary.agent_id.drop_duplicates().head(top_agents).astype(int).tolist()
    else:
        if unknown := set(agents) - set(chosen.agent_id):
            raise ValueError(f"Unknown agent IDs: {sorted(unknown)}")

    observations = one_day_apl(risk, equity)
    kupiec = kupiec_report(observations)

    option_agents = sorted(
        exposure.loc[exposure["options_any_eod"] > 0, "agent_id"].astype(int).tolist()
    )
    greeks = greeks.loc[greeks["agent_id"].isin(option_agents)].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "var_agents_summary.csv", index=False)
    groups.to_csv(output_dir / "var_groups_summary.csv", index=False)
    observations.to_csv(output_dir / "kupiec_observations_apl.csv", index=False)
    kupiec.to_csv(output_dir / "kupiec_1d_apl.csv", index=False)
    greeks.to_csv(output_dir / "greeks_wig20.csv", index=False)

    images = evolution_plots(
        chosen,
        out=output_dir,
        agent_ids=agents,
        horizon=horizon,
        confidence=confidence,
    )
    images.append(group_plot(groups, out=output_dir, horizon=horizon, confidence=confidence))
    images.append(
        agent_ranking_plot(
            summary,
            out=output_dir,
            horizon=horizon,
            confidence=confidence,
            max_agents=max_ranked,
        )
    )
    images.extend(greeks_evolution_plots(greeks, out=output_dir, agent_ids=option_agents))
    if greeks_diagnostic:
        print(f"Greeks note: {greeks_diagnostic}")
    if not kupiec.empty:
        low = int((kupiec.assessment == "LOW_POWER").sum())
        if low:
            print(f"Backtesting note: {low}/{len(kupiec)} Kupiec APL series have low power.")
    historical_done = _historical_reporting_if_enabled(db_path=db_path, output_dir=output_dir)
    scenario_plots = write_spot_shock_report(db_path=db_path, output_dir=output_dir)
    images.extend(scenario_plots)
    if scenario_plots:
        print(f"  WIG20 shocked/shadow gamma: {len(scenario_plots)} charts")
    volatility_plot = write_volatility_report(db_path=db_path, output_dir=output_dir)
    if volatility_plot is not None:
        images.append(volatility_plot)
        print(f"Volatility history: {volatility_plot}")
    images.extend(_performance_report_if_available(db_path=db_path, output_dir=output_dir))
    _print_completion_summary(
        output_dir=output_dir,
        methods=set(risk["method"].dropna().astype(str)),
        levels=set(float(x) for x in risk["confidence_level"].dropna()),
        horizons=set(int(x) for x in risk["horizon_days"].dropna()),
        wig20_greeks=not greeks.empty and bool(option_agents),
        apl_count=len(observations),
        historical_hpl=historical_done,
    )
    return images


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-dir", type=Path, help="Existing output/run_... directory")
    source.add_argument("--db", type=Path, help="Explicit local daedalus.duckdb")
    parser.add_argument("--output-dir", type=Path, help="Default <run-dir>/risk_report")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--top-agents", type=int, default=6)
    parser.add_argument("--agents", type=int, nargs="+", help="Agents for time-series plots")
    parser.add_argument("--max-ranked", type=int, default=25)
    opts = parser.parse_args(argv)
    try:
        db = opts.db or (opts.run_dir / "daedalus.duckdb" if opts.run_dir else latest_run_db())
        generate_report(
            db_path=db,
            output_dir=opts.output_dir or db.parent / "risk_report",
            horizon=opts.horizon,
            confidence=opts.confidence,
            top_agents=opts.top_agents,
            agents=opts.agents,
            max_ranked=opts.max_ranked,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Risk report failed: {exc}\n")
    except duckdb.IOException as exc:
        detail = str(exc)
        detail_lower = detail.lower()
        lock_signatures = (
            "being used by another process",
            "already open in",
            "used by another process",
            "file is locked",
            "database is locked",
        )
        if any(signature in detail_lower for signature in lock_signatures):
            parser.exit(
                2,
                f"Risk report failed: simulation database is locked: {db.resolve()}\n"
                "Close or disconnect that DuckDB connection in DBeaver (or the "
                "other process holding it), then rerun the report.\n"
                "No simulation rerun is necessary.\n",
            )
        parser.exit(2, f"Risk report failed: DuckDB I/O error reading {db}: {detail}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
