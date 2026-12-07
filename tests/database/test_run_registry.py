"""Registry identity, stage and metadata integration tests."""

from pathlib import Path

import duckdb
import yaml

from marketsim.database.run_registry import (
    initialize_registry,
    list_runs,
    master_path,
    observe_stage,
)


def _scenario(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "market_structure.yaml").write_text(
        yaml.safe_dump(
            {
                "days": 5,
                "seed": 123456789,
                "sim_time": 10,
                "markets": {"pzu": {"instrument_class": "stock"}},
                "agents": {"noise": {"number": 3}},
                "historical_prices": {
                    "cutoff_date": "2026-12-01",
                    "path": "market_data/wig20_auto.ohlcv.csv",
                },
            }
        ),
        encoding="utf-8",
    )


def test_ids_are_auto_incrementing_integers(tmp_path):
    one = tmp_path / "output" / "run_0001"
    two = tmp_path / "output" / "run_0002"
    _scenario(one)
    _scenario(two)
    first, first_stage = observe_stage(
        root=tmp_path, stage_dir=one, status="completed", elapsed_seconds=1.5
    )
    second, second_stage = observe_stage(
        root=tmp_path, stage_dir=two, status="completed", elapsed_seconds=2.5
    )
    assert (first, second) == (1, 2)
    assert (first_stage, second_stage) == (1, 2)
    assert master_path(tmp_path).exists()
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        row = conn.execute(
            "SELECT run_id, dataset_id, assets_count, agents_count, steps_completed FROM simulation_runs WHERE run_id=1"
        ).fetchone()
    assert row == (1, "wig20", 1, 3, 50)
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT seed FROM simulation_runs WHERE run_id=1").fetchone() == (
            123456789,
        )
    assert len(list_runs(tmp_path)) == 2


def test_repeated_completion_is_idempotent(tmp_path):
    root = tmp_path / "output" / "run_0001"
    _scenario(root)
    assert observe_stage(root=tmp_path, stage_dir=root, status="completed") == (1, 1)
    assert observe_stage(root=tmp_path, stage_dir=root, status="completed") == (1, 1)
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM simulation_runs").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM simulation_stages").fetchone()[0] == 1


def test_extension_preserves_original_integer_run_id(tmp_path):
    original = tmp_path / "output" / "run_0001"
    _scenario(original)
    extension = original / "extensions" / "through_day_0010"
    extension.mkdir(parents=True)
    assert observe_stage(root=tmp_path, stage_dir=original, status="completed") == (1, 1)
    assert observe_stage(root=tmp_path, stage_dir=extension, status="completed") == (1, 2)
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        days = conn.execute(
            "SELECT days_completed, steps_completed FROM simulation_runs"
        ).fetchone()
    assert days == (10, 100)


def test_invalid_status_does_not_create_registry(tmp_path):
    try:
        observe_stage(
            root=tmp_path, stage_dir=tmp_path / "output" / "run_invalid", status="nonsense"
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
    assert not master_path(tmp_path).exists()


def test_extension_preserves_original_seed(tmp_path):
    original = tmp_path / "output" / "run_0001"
    _scenario(original)
    extension = original / "extensions" / "through_day_0010"
    extension.mkdir(parents=True)
    observe_stage(root=tmp_path, stage_dir=original, status="completed")
    observe_stage(root=tmp_path, stage_dir=extension, status="completed")
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT seed FROM simulation_runs").fetchone() == (123456789,)
        assert conn.execute("SELECT COUNT(*) FROM simulation_runs").fetchone() == (1,)


def test_existing_registry_migrates_seed_column(tmp_path):
    path = master_path(tmp_path)
    path.parent.mkdir(parents=True)
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE SEQUENCE simulation_run_id_seq START 1")
        conn.execute("""CREATE TABLE simulation_runs (
            run_id INTEGER PRIMARY KEY DEFAULT nextval('simulation_run_id_seq'),
            run_directory VARCHAR NOT NULL UNIQUE,
            dataset_id VARCHAR, scenario_name VARCHAR NOT NULL,
            config_sha256 VARCHAR, historical_cutoff DATE,
            started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ,
            status VARCHAR NOT NULL, days_planned INTEGER,
            days_completed INTEGER DEFAULT 0, steps_per_day INTEGER,
            steps_completed BIGINT DEFAULT 0, assets_count INTEGER,
            agents_count INTEGER, elapsed_seconds DOUBLE,
            source_commit VARCHAR, python_version VARCHAR, duckdb_version VARCHAR
        )""")
    with duckdb.connect(str(path)) as conn:
        initialize_registry(conn)
        initialize_registry(conn)
        assert "seed" in {
            row[1] for row in conn.execute("PRAGMA table_info('simulation_runs')").fetchall()
        }
    run = tmp_path / "output" / "run_0001"
    _scenario(run)
    observe_stage(root=tmp_path, stage_dir=run, status="completed")
    with duckdb.connect(str(path), read_only=True) as conn:
        assert conn.execute("SELECT run_id, seed FROM simulation_runs").fetchone() == (1, 123456789)


def test_existing_run_cannot_change_seed(tmp_path):
    import pytest

    run = tmp_path / "output" / "run_0001"
    _scenario(run)
    observe_stage(root=tmp_path, stage_dir=run, status="completed")
    scenario_path = run / "market_structure.yaml"
    config = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    config["seed"] = 987654321
    scenario_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot change"):
        observe_stage(root=tmp_path, stage_dir=run, status="completed")
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT seed FROM simulation_runs").fetchone() == (123456789,)


def test_original_scenario_name_is_not_frozen_filename(tmp_path):
    root = tmp_path / "output" / "run_0001"
    _scenario(root)
    observe_stage(root=tmp_path, stage_dir=root, status="completed", scenario_name="custom_5.yaml")
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT scenario_name FROM simulation_runs").fetchone() == (
            "custom_5.yaml",
        )


def test_existing_default_name_is_corrected_by_explicit_provenance(tmp_path):
    root = tmp_path / "output" / "run_0001"
    _scenario(root)
    observe_stage(root=tmp_path, stage_dir=root, status="completed")
    observe_stage(
        root=tmp_path, stage_dir=root, status="completed", scenario_name="real_source.yaml"
    )
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT run_id, scenario_name FROM simulation_runs").fetchone() == (
            1,
            "real_source.yaml",
        )


def test_extension_cannot_replace_known_scenario_name(tmp_path):
    root = tmp_path / "output" / "run_0001"
    _scenario(root)
    observe_stage(root=tmp_path, stage_dir=root, status="completed", scenario_name="source.yaml")
    ext = root / "extensions" / "through_day_0010"
    ext.mkdir(parents=True)
    observe_stage(root=tmp_path, stage_dir=ext, status="completed")
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT scenario_name FROM simulation_runs").fetchone() == (
            "source.yaml",
        )


def test_ambiguous_source_is_never_assumed_to_be_market_structure(tmp_path):
    root = tmp_path / "output" / "run_0001"
    _scenario(root)
    observe_stage(root=tmp_path, stage_dir=root, status="completed")
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT scenario_name FROM simulation_runs").fetchone() == ("unknown",)


def test_legacy_rows_recovered_from_unique_matching_source(tmp_path):
    from marketsim.database.run_registry import repair_scenario_names

    run = tmp_path / "output" / "run_0001"
    _scenario(run)
    source = tmp_path / "input" / "my_experiment.yaml"
    source.parent.mkdir(parents=True)
    source.write_bytes((run / "market_structure.yaml").read_bytes())
    observe_stage(root=tmp_path, stage_dir=run, status="completed")
    with duckdb.connect(str(master_path(tmp_path))) as conn:
        conn.execute("UPDATE simulation_runs SET scenario_name='market_structure.yaml'")
    assert repair_scenario_names(tmp_path) == 1
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT run_id, scenario_name FROM simulation_runs").fetchone() == (
            1,
            "my_experiment.yaml",
        )


def test_ambiguous_legacy_source_is_not_guessed(tmp_path):
    from marketsim.database.run_registry import repair_scenario_names

    run = tmp_path / "output" / "run_0001"
    _scenario(run)
    for name in ("one.yaml", "two.yaml"):
        source = tmp_path / "input" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes((run / "market_structure.yaml").read_bytes())
    observe_stage(root=tmp_path, stage_dir=run, status="completed")
    assert repair_scenario_names(tmp_path) == 0
    with duckdb.connect(str(master_path(tmp_path)), read_only=True) as conn:
        assert conn.execute("SELECT scenario_name FROM simulation_runs").fetchone() == ("unknown",)
