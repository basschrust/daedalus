"""Central DuckDB registry for Daedalus simulations and their continuation stages.

Only metadata belongs here. Per-run trading data remain in run directories.
IDs are database-generated BIGINTs, never string keys.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import yaml

RUN_STATUSES = frozenset({"running", "paused", "completed", "failed"})


def master_path(root: Path) -> Path:
    return Path(root) / "output" / "daedalus_master.duckdb"


def initialize_registry(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotent initialization. DuckDB sequences provide integer auto IDs."""
    conn.execute("CREATE SEQUENCE IF NOT EXISTS simulation_run_id_seq START 1")
    conn.execute("CREATE SEQUENCE IF NOT EXISTS simulation_stage_id_seq START 1")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS simulation_runs (
            run_id INTEGER PRIMARY KEY DEFAULT nextval('simulation_run_id_seq'),
            run_directory VARCHAR NOT NULL UNIQUE,
            dataset_id VARCHAR,
            scenario_name VARCHAR NOT NULL,
            config_sha256 VARCHAR,
            historical_cutoff DATE,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            status VARCHAR NOT NULL CHECK (status IN ('running','paused','completed','failed')),
            days_planned INTEGER,
            days_completed INTEGER NOT NULL DEFAULT 0,
            steps_per_day INTEGER,
            steps_completed BIGINT NOT NULL DEFAULT 0,
            assets_count INTEGER,
            agents_count INTEGER,
            elapsed_seconds DOUBLE,
            seed BIGINT,
            source_commit VARCHAR,
            python_version VARCHAR,
            duckdb_version VARCHAR
        )
    """)
    # Upgrade existing registries without recreating runs or changing integer IDs.
    columns = {
        row[1].lower() for row in conn.execute("PRAGMA table_info('simulation_runs')").fetchall()
    }
    if "seed" not in columns:
        conn.execute("ALTER TABLE simulation_runs ADD COLUMN seed BIGINT")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS simulation_stages (
            stage_id INTEGER PRIMARY KEY DEFAULT nextval('simulation_stage_id_seq'),
            run_id INTEGER NOT NULL REFERENCES simulation_runs(run_id),
            stage_directory VARCHAR NOT NULL UNIQUE,
            from_day INTEGER NOT NULL DEFAULT 0,
            through_day INTEGER NOT NULL DEFAULT 0,
            status VARCHAR NOT NULL CHECK (status IN ('running','paused','completed','failed')),
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            elapsed_seconds DOUBLE,
            CHECK (through_day >= from_day)
        )
    """)


def _get_connection(root: Path) -> duckdb.DuckDBPyConnection:
    path = master_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(path))
    initialize_registry(conn)
    return conn


def _read_config(stage_dir: Path, original_dir: Path) -> tuple[dict, str | None]:
    for directory in (stage_dir, original_dir):
        path = directory / "market_structure.yaml"
        if path.is_file():
            raw = path.read_bytes()
            config = yaml.safe_load(raw) or {}
            if isinstance(config, dict):
                return config, hashlib.sha256(raw).hexdigest()
    return {}, None


def _identify_original_scenario(config: dict, root: Path) -> str | None:
    """Recover a source YAML only when one input file matches the frozen run.

    Compare complete resolved configurations, permitting only the subsequently
    resolved Greek calibration ID to differ. Never assume a frozen file named
    market_structure.yaml is evidence of the original source filename.
    """
    from input.config import _load_yaml

    def comparable(value: dict) -> dict:
        result = dict(value)
        result.pop("output_dir", None)
        result.pop("scenario_name", None)
        greeks = result.get("risk_greeks")
        if isinstance(greeks, dict):
            greeks = dict(greeks)
            greeks.pop("calibration_id", None)
            result["risk_greeks"] = greeks
        return result

    desired = comparable(config)
    matches = []
    for path in sorted((root / "input").glob("*.yaml")):
        try:
            candidate = _load_yaml(path)
        except Exception:
            # Missing inputs and malformed/unsupported configurations cannot
            # provide trustworthy provenance.
            continue
        if isinstance(candidate, dict) and comparable(candidate) == desired:
            matches.append(path.name)
    return matches[0] if len(matches) == 1 else None


def _scenario_source(config: dict, root: Path, explicit: str | None) -> str:
    if explicit:
        name = Path(explicit).name
        if name != explicit or not name.endswith(".yaml"):
            raise ValueError("scenario_name must be a YAML filename in input/")
        return name
    recorded = config.get("scenario_name")
    if isinstance(recorded, str) and recorded.strip():
        return Path(recorded).name
    return _identify_original_scenario(config, root) or "unknown"


def repair_scenario_names(root: Path) -> int:
    """Correct legacy registry names only when the original YAML is provable.

    Never overwrite a non-default name or guess when multiple source files
    could explain the frozen run. Existing integer identifiers are retained.
    """
    path = master_path(root)
    if not path.is_file():
        return 0
    repaired = 0
    with _get_connection(root) as conn:
        rows = conn.execute(
            "SELECT run_id, run_directory FROM simulation_runs "
            "WHERE scenario_name='market_structure.yaml' OR scenario_name='unknown'"
        ).fetchall()
        for run_id, directory in rows:
            config, _ = _read_config(Path(directory), Path(directory))
            if not config:
                continue
            name = _identify_original_scenario(config, Path(root))
            if name and name != "market_structure.yaml":
                conn.execute(
                    "UPDATE simulation_runs SET scenario_name=? WHERE run_id=?",
                    [name, run_id],
                )
                repaired += 1
    return repaired


def _parent_run_dir(stage: Path, root: Path) -> Path:
    """Treat nested extension folders as stages of the original run."""
    output = (root / "output").resolve()
    resolved = stage.resolve()
    try:
        relative = resolved.relative_to(output)
    except ValueError:
        return resolved
    if not relative.parts or not relative.parts[0].startswith("run_"):
        return resolved
    return output / relative.parts[0]


def observe_stage(
    *,
    root: Path,
    stage_dir: Path,
    status: str,
    days_completed: int | None = None,
    assets_count: int | None = None,
    agents_count: int | None = None,
    elapsed_seconds: float | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    source_commit: str | None = None,
    scenario_name: str | None = None,
) -> tuple[int, int]:
    """Upsert a stage, returning integer (run_id, stage_id).

    This is also safe to call again after regenerating reports. Explicit metrics
    are preferred; missing fields are kept NULL rather than guessed. 'Completed'
    is terminal for a stage; no report operation downgrades it to running.
    """
    if status not in RUN_STATUSES:
        raise ValueError(f"Unknown simulation status: {status}")
    if days_completed is not None and days_completed < 0:
        raise ValueError("days_completed must not be negative")
    stage = Path(stage_dir).resolve()
    original = _parent_run_dir(stage, Path(root))
    config, sha = _read_config(stage, original)
    scenario = str(config.get("dataset") or config.get("scenario") or "")
    if not scenario:
        csv_name = str((config.get("historical_prices") or {}).get("path") or "")
        for candidate in ("wig20", "gpw", "newconnect"):
            if Path(csv_name).name == f"{candidate}_auto.ohlcv.csv":
                scenario = candidate
                break
    scenario_name = _scenario_source(config, Path(root), scenario_name)
    dataset = scenario or None
    if dataset is None:
        # Generated scenarios deliberately remove the 'dataset' field; infer
        # only when the caller supplied a name or the run config says so.
        dataset = None
    markets = config.get("markets") or {}
    agents = config.get("agents") or {}
    if assets_count is None and isinstance(markets, dict):
        assets_count = len(markets) if markets else None
    if agents_count is None and isinstance(agents, dict):
        try:
            agents_count = sum(int(group.get("number", 0)) for group in agents.values())
        except (TypeError, ValueError, AttributeError):
            agents_count = None
    planned = config.get("days")
    steps = config.get("sim_time")
    if days_completed is None:
        # A completed stage may use its planned number of days. For an extension,
        # its stage name captures the actual terminal day, not the initial plan.
        if status == "completed" and stage.name.startswith("through_day_"):
            try:
                days_completed = int(stage.name[len("through_day_") :])
            except ValueError:
                pass
        if days_completed is None and status == "completed" and planned is not None:
            days_completed = int(planned)
    raw_seed = config.get("seed", 67)  # Same default as input.config.load_config.
    if type(raw_seed) is not int or not 0 <= raw_seed < 2**32:
        raise ValueError("Simulation seed must be an integer from 0 to 4294967295")
    seed = raw_seed
    cutoff = (config.get("historical_prices") or {}).get("cutoff_date")
    now = datetime.now(timezone.utc)
    started_at = started_at or now
    if status in {"completed", "failed"}:
        finished_at = finished_at or now
    with _get_connection(root) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            row = conn.execute(
                "SELECT run_id, status, seed, scenario_name FROM simulation_runs WHERE run_directory=?",
                [str(original)],
            ).fetchone()
            if row is None:
                run_id = int(
                    conn.execute(
                        """
                    INSERT INTO simulation_runs
                    (run_directory, dataset_id, scenario_name, config_sha256, historical_cutoff,
                     started_at, status, days_planned, steps_per_day, assets_count, agents_count,
                     seed, source_commit, python_version, duckdb_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    RETURNING run_id
                """,
                        [
                            str(original),
                            dataset,
                            scenario_name,
                            sha,
                            cutoff,
                            started_at,
                            status,
                            planned,
                            steps,
                            assets_count,
                            agents_count,
                            seed,
                            source_commit,
                            __import__("sys").version.split()[0],
                            duckdb.__version__,
                        ],
                    ).fetchone()[0]
                )
            else:
                run_id = int(row[0])
                if row[2] is not None and int(row[2]) != seed:
                    raise ValueError(
                        f"Run {run_id} already has seed {row[2]}, cannot change it to {seed}"
                    )
                if row[2] is None:
                    conn.execute("UPDATE simulation_runs SET seed=? WHERE run_id=?", [seed, run_id])
                # Preserve the source filename recorded by the original run.
                # A continuation has no authority to replace known provenance.
                if row[3] in ("unknown", "market_structure.yaml") and scenario_name not in (
                    "unknown",
                    "market_structure.yaml",
                ):
                    conn.execute(
                        "UPDATE simulation_runs SET scenario_name=? WHERE run_id=?",
                        [scenario_name, run_id],
                    )
            existing_stage = conn.execute(
                "SELECT stage_id, status, started_at FROM simulation_stages WHERE stage_directory=?",
                [str(stage)],
            ).fetchone()
            if existing_stage is None:
                stage_id = int(
                    conn.execute(
                        """
                    INSERT INTO simulation_stages
                    (run_id, stage_directory, through_day, status, started_at, finished_at, elapsed_seconds)
                    VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING stage_id
                """,
                        [
                            run_id,
                            str(stage),
                            days_completed or 0,
                            status,
                            started_at,
                            finished_at,
                            elapsed_seconds,
                        ],
                    ).fetchone()[0]
                )
            else:
                stage_id = int(existing_stage[0])
                new_status = "completed" if existing_stage[1] == "completed" else status
                conn.execute(
                    """
                    UPDATE simulation_stages
                    SET status=?, through_day=GREATEST(through_day, ?),
                        finished_at=COALESCE(?, finished_at),
                        elapsed_seconds=COALESCE(?, elapsed_seconds)
                    WHERE stage_id=?
                """,
                    [new_status, days_completed or 0, finished_at, elapsed_seconds, stage_id],
                )
            current = conn.execute(
                """
                SELECT MAX(through_day), SUM(elapsed_seconds)
                FROM simulation_stages WHERE run_id=?
            """,
                [run_id],
            ).fetchone()
            max_days = int(current[0] or 0)
            status_to_store = status
            if row is not None and row[1] == "completed" and status != "failed":
                status_to_store = "completed"
            conn.execute(
                """
                UPDATE simulation_runs
                SET status=?, days_completed=GREATEST(days_completed, ?),
                    steps_completed=GREATEST(steps_completed, ?),
                    elapsed_seconds=COALESCE(?, elapsed_seconds),
                    finished_at=COALESCE(?, finished_at),
                    assets_count=COALESCE(?, assets_count),
                    agents_count=COALESCE(?, agents_count)
                WHERE run_id=?
            """,
                [
                    status_to_store,
                    max_days,
                    max_days * int(steps or 0),
                    current[1],
                    finished_at,
                    assets_count,
                    agents_count,
                    run_id,
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return run_id, stage_id


def list_runs(root: Path) -> list[tuple[Any, ...]]:
    path = master_path(root)
    if not path.is_file():
        return []
    with duckdb.connect(str(path), read_only=True) as conn:
        return conn.execute("""
            SELECT run_id, scenario_name, status, days_completed, assets_count,
                   agents_count, elapsed_seconds, run_directory
            FROM simulation_runs ORDER BY run_id DESC
        """).fetchall()
