"""Post-simulation report orchestration; DB access stays in marketsim/database."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

_PROCESS_STARTED = perf_counter()


def report_after_completion(*, run_dir: Path) -> list[Path]:
    """Produce reports and register a completed stage (best-effort metadata)."""
    run_dir = Path(run_dir)
    db_path = run_dir / "daedalus.duckdb"
    if not db_path.is_file():
        print(f"Risk report skipped: no local simulation DuckDB in {run_dir}.")
        return []

    # Report rebuilds are not new simulations and must not create stages.
    if "reports" not in run_dir.parts:
        try:
            from marketsim.database.run_registry import observe_stage

            root = Path(__file__).resolve().parents[1]
            run_id, stage_id = observe_stage(
                root=root,
                stage_dir=run_dir,
                status="completed",
                elapsed_seconds=max(0.0, perf_counter() - _PROCESS_STARTED),
            )
            print(f"Simulation registry: run_id={run_id}, stage_id={stage_id}")
        except Exception as exc:
            # A registry failure must never mark a successful simulation failed.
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
