"""Post-simulation report orchestration; DB access stays in marketsim/database."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

_PROCESS_STARTED = perf_counter()


def _source_scenario_from_command_line() -> str | None:
    """Use the selected source YAML rather than the frozen run-file name."""
    if Path(sys.argv[0]).name != "simulation_main.py":
        return None
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config", nargs="?")
    parser.add_argument("--dataset")
    parser.add_argument("--continue", dest="continue_run")
    parser.add_argument("--source")
    parser.add_argument("--ikaros-db")
    parser.add_argument("--stop-after-day")
    parser.add_argument("--extend-days")
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.continue_run:
        return None
    if args.dataset:
        return f"{args.dataset}_auto.yaml"
    return Path(args.config).name if args.config else "market_structure.yaml"


def report_after_completion(*, run_dir: Path) -> list[Path]:
    """Produce reports and register a completed stage (best-effort metadata)."""
    run_dir = Path(run_dir)
    db_path = run_dir / "daedalus.duckdb"
    if not db_path.is_file():
        print(f"Risk report skipped: no local simulation DuckDB in {run_dir}.")
        return []

    if "reports" not in run_dir.parts:
        try:
            from marketsim.database.run_registry import observe_stage, repair_scenario_names

            root = Path(__file__).resolve().parents[1]
            run_id, stage_id = observe_stage(
                root=root,
                stage_dir=run_dir,
                status="completed",
                elapsed_seconds=max(0.0, perf_counter() - _PROCESS_STARTED),
                scenario_name=_source_scenario_from_command_line(),
            )
            repair_scenario_names(root)
            print(f"Simulation registry: run_id={run_id}, stage_id={stage_id}")
        except Exception as exc:
            print(f"WARNING: Could not update master simulation registry: {exc}")

    try:
        from run.risk_report import generate_report

        paths = generate_report(db_path=db_path, output_dir=run_dir / "risk_report")
    except Exception as exc:
        print(f"WARNING: Simulation completed, but risk reporting failed: {exc}")
        print(f"Regenerate separately: python -m run.risk_report --run-dir {run_dir}")
        return []

    if paths:
        print(f"Complete risk report: {len(paths)} chart(s) in {run_dir / 'risk_report'}")
    return paths
