"""Post-simulation report orchestration; no risk report code belongs in the simulator.

The simulator is responsible for EoD observations, not for rendering reports.
The standalone ``python -m run.risk_report`` and this hook call the same
``run.risk_report.generate_report`` implementation.
"""

from __future__ import annotations

from pathlib import Path


def report_after_completion(*, run_dir: Path) -> list[Path]:
    """Produce the complete offline report after a completed, closed simulation.

    This is a best-effort *post-processing* hook. A failed report must never
    change the success status of a completed simulation or prevent rerunning
    the exact report later with its standalone command.
    """
    run_dir = Path(run_dir)
    db_path = run_dir / "daedalus.duckdb"
    if not db_path.is_file():
        # Snowflake-backed runs, and test doubles without a local DB, cannot
        # be processed by the current DuckDB-only offline reporting engine.
        print(f"Risk report skipped: no local simulation DuckDB in {run_dir}.")
        return []

    # Import lazily: importing/running the simulator does not initialize its
    # reporting libraries, and there is no parallel/second report path.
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
