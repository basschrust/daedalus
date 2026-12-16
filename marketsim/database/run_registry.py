"""Central DuckDB registry for Daedalus simulations and their continuation stages.

Only metadata belongs here. Per-run trading data remain in run directories.
IDs are database-generated integers, never string keys.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import yaml

from marketsim.database.registry_metadata import (
    dataset_from_config,
    ensemble_provenance,
    read_json,
    stage_timing,
    utc_now,
)

RUN_STATUSES = frozenset({"running", "paused", "completed", "failed"})
HASH_COLUMNS = ("ohlcv_sha256", "executions_sha256", "orders_sha256")


def master_path(root: Path) -> Path:
    return Path(root) / "output" / "daedalus_master.duckdb"


def initialize_registry(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotent schema migration without replacing either table or its IDs."""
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
    _migrate_columns(conn, "simulation_runs")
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
    _migrate_columns(conn, "simulation_stages")


def _migrate_columns(conn: duckdb.DuckDBPyConnection, table: str) -> None:
    columns = {row[1].lower() for row in conn.execute(f"PRAGMA table_info('{table}')").fetchall()}
    if table == "simulation_runs" and "seed" not in columns:
        conn.execute("ALTER TABLE simulation_runs ADD COLUMN seed BIGINT")
    for column in HASH_COLUMNS:
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} VARCHAR")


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
    """Recover a source YAML only when one input file matches the frozen run."""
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
    """Correct legacy registry names only when the original YAML is provable."""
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
                    "UPDATE simulation_runs SET scenario_name=? WHERE run_id=?", [name, run_id]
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


def _completed_checkpoint_db(stage: Path) -> Path | None:
    """Use a terminal snapshot, not mutable state from an interrupted simulation."""
    pointer_path = stage / "checkpoints" / "checkpoint_latest.json"
    pointer = read_json(pointer_path)
    if not pointer:
        if pointer_path.exists():
            raise ValueError(f"Invalid checkpoint pointer in {stage}")
        # Legacy, pre-checkpoint completed runs may have only the main database.
        database = stage / "daedalus.duckdb"
        return database if database.is_file() else None
    if pointer.get("status") != "complete":
        return None
    name = pointer.get("checkpoint")
    if not isinstance(name, str) or Path(name).name != name or not name.startswith("day_"):
        raise ValueError(f"Invalid checkpoint pointer in {stage}")
    directory = stage / "checkpoints" / name
    manifest = read_json(directory / "manifest.json")
    if not manifest or not (
        pointer.get("next_day") == manifest.get("next_day") == manifest.get("total_days")
    ):
        raise ValueError(f"No consistent terminal checkpoint in {stage}")
    database = directory / "daedalus.duckdb"
    if not database.is_file():
        raise FileNotFoundError(database)
    return database


def _read_hashes(stage: Path) -> tuple[str | None, str | None, str | None]:
    """Reuse the v1 economic fingerprint algorithms on a completed database.

    Very old run schemas may lack one or more ledgers; only available hashes
    are populated. Never hash the database file itself as a market fingerprint.
    """
    from marketsim.database.market_fingerprint import (
        fingerprint_market_executions,
        fingerprint_market_orders,
        fingerprint_market_prices,
    )

    database = _completed_checkpoint_db(stage)
    if database is None:
        return None, None, None
    with duckdb.connect(str(database), read_only=True) as conn:
        tables = {row[0].lower() for row in conn.execute("SHOW TABLES").fetchall()}
        hashes = []
        for table, function in (
            ("market_prices", fingerprint_market_prices),
            ("market_executions", fingerprint_market_executions),
            ("market_orders", fingerprint_market_orders),
        ):
            if table not in tables:
                hashes.append(None)
                continue
            try:
                hashes.append(function(conn).sha256)
            except duckdb.BinderException as exc:
                # A legacy table can predate the required v1 columns.
                print(f"WARNING: Cannot fingerprint {stage.name}/{table}: {exc}")
                hashes.append(None)
    return tuple(hashes)


def _stage_times(
    *,
    existing: tuple | None,
    started_at: datetime | None,
    finished_at: datetime | None,
    elapsed_seconds: float | None,
    status: str,
) -> tuple[datetime | None, datetime | None, float | None]:
    """Keep first execution times on repeated reports, but repair legacy placeholders."""
    if elapsed_seconds is not None and elapsed_seconds < 0:
        raise ValueError("elapsed_seconds must be nonnegative")
    if existing is not None:
        old_status, old_start, old_finish, old_elapsed = existing
        placeholder = old_start is not None and old_start == old_finish
        if old_status == "completed" and not placeholder:
            return (
                old_start if old_start is not None else started_at,
                old_finish if old_finish is not None else finished_at,
                old_elapsed if old_elapsed is not None else elapsed_seconds,
            )
        if elapsed_seconds is None:
            elapsed_seconds = old_elapsed
        if placeholder and started_at is None and old_elapsed is not None:
            # Legacy standalone reporting measured elapsed but recorded both
            # timestamps at registration. Approximate start from that boundary.
            started_at = old_finish - timedelta(seconds=old_elapsed)
            finished_at = old_finish if finished_at is None else finished_at
        if not placeholder:
            started_at = started_at if started_at is not None else old_start
            finished_at = finished_at if finished_at is not None else old_finish
    if status in {"completed", "failed"} and finished_at is None and elapsed_seconds is not None:
        # Explicit runtime supplied by the caller at completion, not a repair guess.
        finished_at = utc_now()
    if started_at is None and finished_at is not None and elapsed_seconds is not None:
        started_at = finished_at - timedelta(seconds=elapsed_seconds)
    if started_at is not None and finished_at is not None and started_at > finished_at:
        raise ValueError("Stage started_at is after finished_at")
    return started_at, finished_at, elapsed_seconds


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
    dataset_id: str | None = None,
) -> tuple[int, int]:
    """Upsert a stage, using persisted timing and provenance when available.

    Completed stages retain their timestamps and hashes on report regeneration.
    Run-level hashes describe the latest completed cumulative stage, not a hash
    of the collection of stages. Missing historical facts remain NULL.
    """
    if status not in RUN_STATUSES:
        raise ValueError(f"Unknown simulation status: {status}")
    if days_completed is not None and days_completed < 0:
        raise ValueError("days_completed must not be negative")
    stage = Path(stage_dir).resolve()
    root = Path(root)
    original = _parent_run_dir(stage, root)
    config, sha = _read_config(stage, original)
    provenance = ensemble_provenance(stage)
    timing = stage_timing(stage)
    scenario_name = _scenario_source(config, root, scenario_name or provenance.get("scenario_name"))
    dataset = (
        dataset_id
        or timing.get("dataset_id")
        or provenance.get("dataset_id")
        or dataset_from_config(config, scenario_name)
    )
    source_commit = source_commit or timing.get("source_commit")
    started_at = started_at if started_at is not None else timing.get("started_at")
    finished_at = finished_at if finished_at is not None else timing.get("finished_at")
    if elapsed_seconds is None:
        elapsed_seconds = timing.get("elapsed_seconds")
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
        pointer = read_json(stage / "checkpoints" / "checkpoint_latest.json")
        if type(pointer.get("next_day")) is int:
            days_completed = pointer["next_day"]
        elif status == "completed" and stage.name.startswith("through_day_"):
            try:
                days_completed = int(stage.name[len("through_day_") :])
            except ValueError:
                pass
        if days_completed is None and status == "completed" and planned is not None:
            days_completed = int(planned)
    seed = config.get("seed", 67)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Simulation seed must be an integer from 0 to 4294967295")
    cutoff = (config.get("historical_prices") or {}).get("cutoff_date")
    with _get_connection(root) as conn:
        existing_stage = conn.execute(
            "SELECT stage_id, status, started_at, finished_at, elapsed_seconds, "
            "ohlcv_sha256, executions_sha256, orders_sha256 "
            "FROM simulation_stages WHERE stage_directory=?",
            [str(stage)],
        ).fetchone()
        hashes = existing_stage[5:] if existing_stage else (None, None, None)
        if status == "completed" and any(value is None for value in hashes):
            calculated = _read_hashes(stage)
            # Never mix incompatible hashes from two snapshots of the same stage.
            if any(
                old is not None and new is not None and old != new
                for old, new in zip(hashes, calculated)
            ):
                raise ValueError(f"Previously registered market fingerprint changed in {stage}")
            hashes = tuple(old if old is not None else new for old, new in zip(hashes, calculated))
        started_at, finished_at, elapsed_seconds = _stage_times(
            existing=existing_stage[1:5] if existing_stage else None,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_seconds=elapsed_seconds,
            status=status,
        )
        conn.execute("BEGIN TRANSACTION")
        try:
            row = conn.execute(
                "SELECT run_id, status, seed, scenario_name "
                "FROM simulation_runs WHERE run_directory=?",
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING run_id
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
                            source_commit if stage == original else None,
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
                # An extension must not claim its later source commit for the original run.
                conn.execute(
                    "UPDATE simulation_runs SET seed=COALESCE(seed, ?), "
                    "dataset_id=COALESCE(dataset_id, ?), source_commit=COALESCE(source_commit, ?) "
                    "WHERE run_id=?",
                    [seed, dataset, source_commit if stage == original else None, run_id],
                )
                if row[3] in ("unknown", "market_structure.yaml") and scenario_name not in (
                    "unknown",
                    "market_structure.yaml",
                ):
                    conn.execute(
                        "UPDATE simulation_runs SET scenario_name=? WHERE run_id=?",
                        [scenario_name, run_id],
                    )
            if existing_stage is None:
                stage_id = int(
                    conn.execute(
                        """
                    INSERT INTO simulation_stages
                    (run_id, stage_directory, through_day, status, started_at, finished_at,
                     elapsed_seconds, ohlcv_sha256, executions_sha256, orders_sha256)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING stage_id
                    """,
                        [
                            run_id,
                            str(stage),
                            days_completed or 0,
                            status,
                            started_at,
                            finished_at,
                            elapsed_seconds,
                            *hashes,
                        ],
                    ).fetchone()[0]
                )
            else:
                stage_id = int(existing_stage[0])
                new_status = "completed" if existing_stage[1] == "completed" else status
                conn.execute(
                    """
                    UPDATE simulation_stages SET status=?, through_day=GREATEST(through_day, ?),
                    started_at=?, finished_at=?, elapsed_seconds=?,
                    ohlcv_sha256=?, executions_sha256=?, orders_sha256=? WHERE stage_id=?
                    """,
                    [
                        new_status,
                        days_completed or 0,
                        started_at,
                        finished_at,
                        elapsed_seconds,
                        *hashes,
                        stage_id,
                    ],
                )
            current = conn.execute(
                """
                SELECT MAX(through_day),
                    CASE WHEN COUNT(elapsed_seconds)=COUNT(*) THEN SUM(elapsed_seconds) END,
                    MIN(started_at), MAX(finished_at)
                FROM simulation_stages WHERE run_id=?
                """,
                [run_id],
            ).fetchone()
            latest = conn.execute(
                """
                SELECT ohlcv_sha256, executions_sha256, orders_sha256
                FROM simulation_stages WHERE run_id=? AND status='completed'
                ORDER BY through_day DESC, stage_id DESC LIMIT 1
                """,
                [run_id],
            ).fetchone() or (None, None, None)
            max_days = int(current[0] or 0)
            status_to_store = status
            if row is not None and row[1] == "completed" and status != "failed":
                status_to_store = "completed"
            conn.execute(
                """
                UPDATE simulation_runs SET status=?, days_completed=GREATEST(days_completed, ?),
                    steps_completed=GREATEST(steps_completed, ?), elapsed_seconds=?,
                    started_at=?, finished_at=?, assets_count=COALESCE(?, assets_count),
                    agents_count=COALESCE(?, agents_count),
                    ohlcv_sha256=?, executions_sha256=?, orders_sha256=? WHERE run_id=?
                """,
                [
                    status_to_store,
                    max_days,
                    max_days * int(steps or 0),
                    current[1],
                    current[2],
                    current[3],
                    assets_count,
                    agents_count,
                    *latest,
                    run_id,
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return run_id, stage_id


def repair_registry_metadata(root: Path) -> dict:
    """Explicit, repeatable backfill of existing completed stages, without rerunning trading.

    No historical commit is inferred from today's repository. Missing directories
    and incompatible databases are reported per stage, not silently replaced.
    """
    root = Path(root)
    if not master_path(root).is_file():
        return {"processed": 0, "errors": {}}
    with _get_connection(root) as conn:
        rows = conn.execute(
            "SELECT s.stage_directory, s.through_day, r.scenario_name "
            "FROM simulation_stages s JOIN simulation_runs r ON r.run_id=s.run_id "
            "WHERE s.status='completed' ORDER BY s.run_id, s.through_day, s.stage_id"
        ).fetchall()
    processed = 0
    errors = {}
    for directory, days, name in rows:
        stage = Path(directory)
        if not stage.is_dir():
            errors[directory] = "Run directory missing"
            continue
        try:
            observe_stage(
                root=root,
                stage_dir=stage,
                status="completed",
                days_completed=days,
                scenario_name=name if name.endswith(".yaml") else None,
            )
            processed += 1
        except Exception as exc:
            errors[directory] = f"{type(exc).__name__}: {exc}"
    return {"processed": processed, "errors": errors}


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
