"""Run metadata must describe execution, not the later registry observation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from marketsim.database.registry_metadata import (
    dataset_from_config,
    ensemble_provenance,
    stage_timing,
)

START = datetime(2026, 12, 16, 5, 11, tzinfo=timezone.utc)
FINISH = START + timedelta(seconds=123)
COMMIT = "a" * 40


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _worker_timing(stage: Path, **overrides) -> None:
    payload = {
        "started_at": START.isoformat(),
        "finished_at": FINISH.isoformat(),
        "wall_seconds": 123.0,
        "elapsed_seconds": 123.0,
        "exit_code": 0,
        "source_commit": COMMIT,
    }
    _write(stage / "worker_timing.json", payload | overrides)


def test_exact_worker_times_are_not_observation_time(tmp_path):
    _worker_timing(tmp_path)
    data = stage_timing(tmp_path)
    assert (data["started_at"], data["finished_at"], data["elapsed_seconds"]) == (
        START,
        FINISH,
        123.0,
    )
    assert data["source_commit"] == COMMIT


def test_legacy_worker_time_recoverable_without_inventing_commit(tmp_path):
    path = tmp_path / "worker_timing.json"
    _write(path, {"wall_seconds": 123.0, "exit_code": 0})
    os.utime(path, (FINISH.timestamp(), FINISH.timestamp()))
    data = stage_timing(tmp_path)
    assert data["started_at"] == START
    assert data["finished_at"] == FINISH
    assert data["elapsed_seconds"] == 123.0
    assert data["source_commit"] is None


def test_recovered_attempt_does_not_claim_missing_total_duration(tmp_path):
    _worker_timing(tmp_path, started_at=None, elapsed_seconds=None, wall_seconds=12.0)
    data = stage_timing(tmp_path)
    assert data["elapsed_seconds"] is None
    assert data["started_at"] is None
    assert data["finished_at"] == FINISH


@pytest.mark.parametrize("code", [None, 1, 126])
def test_incomplete_worker_is_not_a_completed_stage(tmp_path, code):
    _worker_timing(tmp_path, exit_code=code)
    assert stage_timing(tmp_path) == {}


@pytest.mark.parametrize(
    "config,name,expected",
    [
        ({"dataset": "gpw"}, None, "gpw"),
        ({"historical_prices": {"path": "market_data/wig20_auto.ohlcv.csv"}}, None, "wig20"),
        ({}, "templates/ensembles/wig20_counterfactual.yaml", "wig20"),
        ({}, "newconnect_auto.yaml", "newconnect"),
        ({"historical_prices": {"path": "inputs/historical_ohlcv.csv"}}, "custom.yaml", None),
    ],
)
def test_dataset_provenance(config, name, expected):
    assert dataset_from_config(config, name) == expected


def test_ensemble_dataset_recovered_from_exact_manifest(tmp_path):
    stage = tmp_path / "member_000003"
    stage.mkdir()
    _write(
        tmp_path / "manifest.json",
        {
            "source_config": "templates/ensembles/wig20_counterfactual.yaml",
            "members": [{"member": stage.name, "run_dir": str(stage)}],
        },
    )
    assert ensemble_provenance(stage) == {
        "scenario_name": "wig20_counterfactual.yaml",
        "dataset_id": "wig20",
    }
    assert ensemble_provenance(tmp_path / "member_000004") == {}


def test_ensemble_worker_records_measured_timing(tmp_path, monkeypatch):
    from marketsim.ensemble import runner

    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    member = {
        "member": "member_000001",
        "config": "scenario.yaml",
        "run_dir": str(tmp_path),
        "_source_commit": COMMIT,
    }
    assert runner._execute_member(root=tmp_path, member=member, python="python") == (
        "member_000001",
        0,
    )
    metadata = stage_timing(tmp_path)
    assert metadata["started_at"] <= metadata["finished_at"]
    assert metadata["elapsed_seconds"] >= 0
    assert metadata["source_commit"] == COMMIT


def _scenario(stage: Path, *, days: int = 2) -> None:
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "market_structure.yaml").write_text(
        yaml.safe_dump(
            {
                "days": days,
                "seed": 67,
                "sim_time": 5,
                "historical_prices": {"path": "inputs/historical_ohlcv.csv"},
            }
        ),
        encoding="utf-8",
    )


def _ledger(stage: Path, price: float = 100.0):
    duckdb = pytest.importorskip("duckdb")
    from marketsim.database.market_fingerprint import fingerprint_market_outcomes

    with duckdb.connect(str(stage / "daedalus.duckdb")) as conn:
        conn.execute("""CREATE TABLE market_prices (asset_id BIGINT, day INTEGER, time_tick INTEGER,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)""")
        conn.execute("INSERT INTO market_prices VALUES (0,0,0,?,?,?,?,1)", [price] * 4)
        conn.execute("""CREATE TABLE market_executions (asset_id BIGINT, day INTEGER,
            event_seq BIGINT, time_tick INTEGER, quantity BIGINT, buy_order_id BIGINT,
            sell_order_id BIGINT, buy_agent_id INTEGER, sell_agent_id INTEGER, price DOUBLE,
            arrival_seq BIGINT, aggressor_side VARCHAR, trading_phase VARCHAR)""")
        conn.execute(
            "INSERT INTO market_executions VALUES (0,0,0,0,1,1,2,0,1,?,0,'BUY','continuous')",
            [price],
        )
        conn.execute("""CREATE TABLE market_orders (asset_id BIGINT, day INTEGER, order_id BIGINT,
            time INTEGER, agent_id INTEGER, order_type INTEGER, quantity BIGINT, price DOUBLE,
            executed_price DOUBLE, executed_mode VARCHAR, parent_id BIGINT, root_order_id BIGINT,
            seq_num BIGINT, matched_with BIGINT, valid_until INTEGER, status VARCHAR,
            cancel_reason VARCHAR, cancel_time INTEGER, executed_quantity BIGINT)""")
        conn.execute(
            "INSERT INTO market_orders VALUES (0,0,1,0,0,1,1,?,?,NULL,NULL,1,0,2,1,'filled',NULL,NULL,1)",
            [price, price],
        )
        return tuple(item.sha256 for item in fingerprint_market_outcomes(conn))


def _legacy_registry(root: Path, stage: Path) -> tuple[int, int]:
    """Construct the pre-fingerprint schema with its original constraints.

    Do not downgrade a modern schema with DROP COLUMN: DuckDB disallows
    that operation on the parent table once the stage FK exists.
    """
    import duckdb

    from marketsim.database.run_registry import master_path

    with duckdb.connect(str(master_path(root))) as conn:
        conn.execute("CREATE SEQUENCE simulation_run_id_seq START 1")
        conn.execute("CREATE SEQUENCE simulation_stage_id_seq START 1")
        conn.execute("""
            CREATE TABLE simulation_runs (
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
        conn.execute("""
            CREATE TABLE simulation_stages (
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
        run_id = conn.execute(
            """INSERT INTO simulation_runs
                (run_directory, scenario_name, started_at, finished_at, status,
                 days_planned, days_completed, steps_per_day, steps_completed, seed)
                VALUES (?, 'unknown', ?, ?, 'completed', 2, 2, 5, 10, 67)
                RETURNING run_id""",
            [str(stage.resolve()), FINISH, FINISH],
        ).fetchone()[0]
        stage_id = conn.execute(
            """INSERT INTO simulation_stages
                (run_id, stage_directory, through_day, status, started_at, finished_at)
                VALUES (?, ?, 2, 'completed', ?, ?) RETURNING stage_id""",
            [run_id, str(stage.resolve()), FINISH, FINISH],
        ).fetchone()[0]
        for table in ("simulation_runs", "simulation_stages"):
            columns = {row[1] for row in conn.execute(f"PRAGMA table_info('{table}')").fetchall()}
            assert not columns.intersection({"ohlcv_sha256", "executions_sha256", "orders_sha256"})
    return run_id, stage_id


def test_registry_backfill_migrates_in_place_and_keeps_real_times(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    from marketsim.database.run_registry import master_path, repair_registry_metadata

    stage = tmp_path / "output" / "run_0001"
    _scenario(stage)
    expected = _ledger(stage)
    run_id, stage_id = _legacy_registry(tmp_path, stage)
    _worker_timing(stage, dataset_id="wig20")
    assert repair_registry_metadata(tmp_path) == {"processed": 1, "errors": {}}
    assert repair_registry_metadata(tmp_path) == {"processed": 1, "errors": {}}
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert (
            conn.execute("""SELECT run_id, dataset_id, source_commit, started_at, finished_at,
            elapsed_seconds, ohlcv_sha256, executions_sha256, orders_sha256 FROM simulation_runs""").fetchone()
            == (run_id, "wig20", COMMIT, START, FINISH, 123.0, *expected)
        )
        assert (
            conn.execute("""SELECT stage_id, started_at, finished_at, elapsed_seconds,
            ohlcv_sha256, executions_sha256, orders_sha256 FROM simulation_stages""").fetchone()
            == (stage_id, START, FINISH, 123.0, *expected)
        )
        assert conn.execute("SELECT run_id, stage_id FROM simulation_stages").fetchall() == [
            (run_id, stage_id)
        ]
        assert conn.execute("SELECT COUNT(*) FROM simulation_runs").fetchone() == (1,)
    # The migration must not weaken the original referential integrity.
    with duckdb.connect(str(master_path(tmp_path))) as conn:
        with pytest.raises(duckdb.ConstraintException):
            conn.execute(
                "INSERT INTO simulation_stages (run_id, stage_directory, status) "
                "VALUES (?, ?, 'completed')",
                [run_id + 1000, str(stage / "orphan")],
            )


def test_latest_stage_hashes_and_repeated_report(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    from marketsim.database.run_registry import master_path, observe_stage

    stage = tmp_path / "output" / "run_0001"
    extension = stage / "extensions" / "through_day_0004"
    _scenario(stage)
    _scenario(extension, days=4)
    initial = _ledger(stage)
    latest = _ledger(extension, price=101.0)
    first = observe_stage(
        root=tmp_path,
        stage_dir=stage,
        status="completed",
        started_at=START,
        finished_at=FINISH,
        elapsed_seconds=123.0,
        source_commit=COMMIT,
    )
    second = observe_stage(
        root=tmp_path,
        stage_dir=extension,
        status="completed",
        started_at=FINISH,
        finished_at=FINISH + timedelta(seconds=10),
        elapsed_seconds=10.0,
        source_commit="b" * 40,
    )
    assert first[0] == second[0]
    observe_stage(
        root=tmp_path,
        stage_dir=stage,
        status="completed",
        finished_at=FINISH + timedelta(days=1),
        elapsed_seconds=999.0,
    )
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("""SELECT elapsed_seconds, started_at, finished_at, source_commit,
            ohlcv_sha256, executions_sha256, orders_sha256 FROM simulation_runs""").fetchone() == (
            133.0,
            START,
            FINISH + timedelta(seconds=10),
            COMMIT,
            *latest,
        )
        assert conn.execute("""SELECT ohlcv_sha256, executions_sha256, orders_sha256
            FROM simulation_stages ORDER BY through_day""").fetchall() == [initial, latest]


def test_standalone_reporting_records_first_completion_only(tmp_path, monkeypatch):
    import sys

    from run import reporting

    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py", "--dataset", "wig20"])
    monkeypatch.setattr(reporting, "_PROCESS_STARTED_AT", START)
    monkeypatch.setattr(reporting, "_PROCESS_STARTED", 0.0)
    monkeypatch.setattr(reporting, "_SOURCE_COMMIT", COMMIT)
    monkeypatch.setattr(reporting, "utc_now", lambda: FINISH)
    monkeypatch.setattr(reporting, "perf_counter", lambda: 123.0)
    reporting._record_standalone_timing(tmp_path, "wig20_auto.yaml")
    original = (tmp_path / "stage_timing.json").read_bytes()
    metadata = stage_timing(tmp_path)
    assert metadata["started_at"] == START
    assert metadata["finished_at"] == FINISH
    assert metadata["elapsed_seconds"] == 123.0
    assert metadata["source_commit"] == COMMIT
    assert metadata["dataset_id"] == "wig20"
    monkeypatch.setattr(reporting, "utc_now", lambda: FINISH + timedelta(days=1))
    reporting._record_standalone_timing(tmp_path, "wig20_auto.yaml")
    assert (tmp_path / "stage_timing.json").read_bytes() == original


def test_resume_with_missing_start_does_not_invent_full_elapsed(tmp_path, monkeypatch):
    import sys

    from run import reporting

    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py", "--continue", "run_0001"])
    monkeypatch.setattr(reporting, "_SOURCE_COMMIT", COMMIT)
    reporting._record_standalone_timing(tmp_path, None)
    data = stage_timing(tmp_path)
    assert data["started_at"] is None
    assert data["elapsed_seconds"] is None
    assert data["source_commit"] is None
    assert data["finished_at"] is not None


def test_unknown_legacy_timing_not_replaced_by_observation(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    from marketsim.database.run_registry import master_path, observe_stage, repair_registry_metadata

    stage = tmp_path / "output" / "run_0001"
    _scenario(stage)
    observe_stage(
        root=tmp_path, stage_dir=stage, status="completed", started_at=FINISH, finished_at=FINISH
    )
    assert repair_registry_metadata(tmp_path) == {"processed": 1, "errors": {}}
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute(
            "SELECT started_at, finished_at, elapsed_seconds, source_commit FROM simulation_runs"
        ).fetchone() == (None, None, None, None)
