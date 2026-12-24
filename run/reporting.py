"""Post-simulation report orchestration; DB access stays in marketsim/database."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

from marketsim.database.registry_metadata import (
    dataset_from_config,
    git_commit,
    utc_now,
    write_timing,
)


def _is_simulation_entrypoint() -> bool:
    """Recognize the package CLI both during import and during execution."""
    entry = Path(sys.argv[0])
    if entry.name == "simulation_main.py" or (
        entry.name == "__main__.py" and entry.parent.name == "simulation_main"
    ):
        return True
    # runpy imports the package before setting argv[0] to its __main__.py.
    return sys.argv[0] == "-m" and any(
        flag == "-m" and module == "run.simulation_main"
        for flag, module in zip(sys.orig_argv, sys.orig_argv[1:])
    )


_PROCESS_STARTED = perf_counter()
_PROCESS_STARTED_AT = utc_now()
_ROOT = Path(__file__).resolve().parents[1]
# Capture the executing checkout before simulation starts, never when repairing
# an old run. Ensemble workers use their parent's durable timing record instead.
_SOURCE_COMMIT = (
    git_commit(_ROOT)
    if _is_simulation_entrypoint()
    and "DAEDALUS_ENSEMBLE_WORKER" not in os.environ
    and "DAEDALUS_BENCHMARK_WORKER" not in os.environ
    and "PYTEST_CURRENT_TEST" not in os.environ
    else None
)


def _source_scenario_from_command_line() -> str | None:
    """Use the selected source YAML rather than the frozen run-file name."""
    if not _is_simulation_entrypoint():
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


def _should_register_simulation() -> bool:
    """Private test, ensemble and benchmark runs must not write the shared registry."""
    return not any(
        flag in os.environ
        for flag in ("PYTEST_CURRENT_TEST", "DAEDALUS_ENSEMBLE_WORKER", "DAEDALUS_BENCHMARK_WORKER")
    )


def _record_standalone_timing(run_dir: Path, scenario: str | None) -> None:
    """Fresh runs and newly created extensions have a measured invocation span.

    A manually resumed legacy run has no earlier invocation timing; do not
    report just its final attempt as the full stage duration.
    """
    path = run_dir / "stage_timing.json"
    if path.exists() or "--report-only" in sys.argv or "--agent-report-only" in sys.argv:
        return
    resumed = "--continue" in sys.argv and "--extend-days" not in sys.argv
    write_timing(
        path,
        {
            "started_at": None if resumed else _PROCESS_STARTED_AT.isoformat(),
            "finished_at": utc_now().isoformat(),
            "elapsed_seconds": None if resumed else max(0.0, perf_counter() - _PROCESS_STARTED),
            "source_commit": None if resumed else _SOURCE_COMMIT,
            "dataset_id": dataset_from_config({}, scenario),
            "exit_code": 0,
        },
    )


def report_after_completion(*, run_dir: Path) -> list[Path]:
    """Produce reports; register only non-test completed stages (best effort)."""
    run_dir = Path(run_dir)
    db_path = run_dir / "daedalus.duckdb"
    if not db_path.is_file():
        print(f"\nRisk report skipped: no local simulation DuckDB in {run_dir}.")
        return []

    if "reports" not in run_dir.parts and _should_register_simulation():
        try:
            from marketsim.database.run_registry import observe_stage, repair_scenario_names

            scenario = _source_scenario_from_command_line()
            _record_standalone_timing(run_dir, scenario)
            run_id, stage_id = observe_stage(
                root=_ROOT,
                stage_dir=run_dir,
                status="completed",
                scenario_name=scenario,
            )
            repair_scenario_names(_ROOT)
            print(f"Simulation registry: run_id={run_id}, stage_id={stage_id}")
        except Exception as exc:
            print(f"\nWARNING: Could not update master simulation registry: {exc}")

    try:
        from run.risk_report import generate_report

        paths = generate_report(db_path=db_path, output_dir=run_dir / "risk_report")
    except Exception as exc:
        print(f"\nWARNING: Simulation completed, but risk reporting failed: {exc}")
        print(f"Regenerate separately: python -m run.risk_report --run-dir {run_dir}")
        return []

    if paths:
        print(f"\nComplete risk report: {len(paths)} chart(s) in {run_dir / 'risk_report'}")
    return paths
