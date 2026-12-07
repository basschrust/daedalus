"""Registry identity, stage and metadata integration tests."""

from pathlib import Path

import duckdb
import yaml

from marketsim.database.run_registry import (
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
