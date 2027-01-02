"""Fresh interpreter matrix, checkpoint replay, and fail-closed acceptance."""

import csv
import hashlib
import json
from pathlib import Path

import duckdb
import pytest
import yaml

from marketsim.analysis.counterfactual import compare_runs
from marketsim.settlement.accounting_checks import AccountingMismatch
from run.benchmark_workers import ROOT, WorkerBenchmark, WorkerCounts


def source_snapshot(path: Path) -> Path:
    path.mkdir()
    config = {
        "seed": 67,
        "days": 2,
        "sim_time": 8,
        "lob_plot_interval": 1000,
        "markets": {
            "A": {"name": "A", "symbol": "A", "reference_price": 100, "market_type": "continuous"},
            "B": {"name": "B", "symbol": "B", "reference_price": 120, "market_type": "discrete"},
            "I": {
                "name": "I",
                "symbol": "I",
                "instrument_class": "index",
                "components": [{"security": "A", "weight": 0.5}, {"security": "B", "weight": 0.5}],
            },
            "F": {
                "name": "F",
                "instrument_class": "future",
                "underlying": "I",
                "expiration": 0,
                "multiplier": 20,
                "margin_rate": 0.1,
            },
        },
        "agents": {
            "noise": {
                "agent_class": "NoiseAgent",
                "number": 6,
                "markets": "ALL",
                "config": {
                    "lam": 1.0,
                    "mean_volume": 3.0,
                    "stock_coverage_fraction": 1.0,
                    "mean_spread": 0.0,
                    "initial_cash": {"PLN": 100000},
                },
            },
        },
    }
    (path / "market_structure.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return path


def test_worker_matrix_real_commands_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_snapshot(tmp_path / "source")
    source_bytes = (source / "market_structure.yaml").read_bytes()
    target = tmp_path / "matrix"
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "999")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "999")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "false")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "false")
    benchmark = WorkerBenchmark(
        root=ROOT,
        source_run=source,
        output_dir=target,
        pairs=(WorkerCounts(1, 1), WorkerCounts(3, 5)),
    )
    benchmark.run()
    assert (source / "market_structure.yaml").read_bytes() == source_bytes
    manifest = json.loads((target / "benchmark_manifest.json").read_text())
    assert manifest["status"] == "PASS"
    assert manifest["matching_backend"] == "python"
    with (target / "worker_matrix.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["REFERENCE", "PASS", "PASS"]
    assert [row["matching_backend_by_day"] for row in rows] == ["python/python"] * 3
    # Market workers capped to 3 initially, persist after the future expires.
    assert [row["market_workers_by_day"] for row in rows] == ["1/1", "3/3", "3/1"]
    assert [row["agent_workers_by_day"] for row in rows] == ["1/1", "3/3", "3/1"]
    for field in (
        "ohlcv_sha256",
        "executions_sha256",
        "orders_sha256",
        "accounting_sha256",
        "risk_sha256",
    ):
        assert len({row[field] for row in rows}) == 1
        assert len(rows[0][field]) == 64
    assert [row["risk_status"] for row in rows] == ["REFERENCE", "MATCH", "MATCH"]
    assert all(int(row["risk_rows"]) == 36 for row in rows)
    assert float(rows[0]["tick_speedup"]) == 1.0
    base = target / rows[0]["case"]
    candidate = target / rows[1]["case"]
    assert (target / "checkpoint_replay" / "resume_console.log").is_file()
    assert compare_runs(base, candidate, mode="replay", require_full_replay=True).passed

    # A missing full audit cannot silently pass. The original validator remains
    # available for unaudited legacy counterfactuals.
    audit = candidate / "accounting_reconciliation.csv"
    original = audit.read_bytes()
    audit.unlink()
    with pytest.raises(OSError):
        compare_runs(base, candidate, mode="replay", require_full_replay=True)
    audit.write_bytes(original)
    with audit.open(newline="", encoding="utf-8") as stream:
        reports = list(csv.DictReader(stream))
    reports[1]["trajectory_sha256"] = "0" * 64
    with audit.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    with pytest.raises(AccountingMismatch, match="trajectory_sha256"):
        compare_runs(base, candidate, mode="replay", require_full_replay=True)
    audit.write_bytes(original)

    # A derived-mark divergence is invisible to the traded-market v1 hashes.
    checkpoint = candidate / "checkpoints" / "day_0002"
    database = checkpoint / "daedalus.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute(
            "UPDATE market_index_values SET close = close + 1 WHERE day=0 AND time_tick=0"
        )
    manifest = checkpoint / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["db_sha256"] = hashlib.sha256(database.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert compare_runs(base, candidate, mode="replay").passed
    result = compare_runs(base, candidate, mode="replay", require_full_replay=True)
    assert not result.passed and all(result.matches)
    assert result.differences[0].table == "market_index_values"

    # Risk-only divergence: neither prices, orders, nor accounting detect it.
    with duckdb.connect(
        str(base / "checkpoints" / "day_0002" / "daedalus.duckdb"), read_only=True
    ) as connection:
        original_mark = connection.execute(
            "SELECT close FROM market_index_values WHERE day=0 AND time_tick=0"
        ).fetchone()[0]
    with duckdb.connect(str(database)) as connection:
        connection.execute(
            "UPDATE market_index_values SET close = ? WHERE day=0 AND time_tick=0",
            (original_mark,),
        )
        connection.execute(
            "UPDATE eod_agent_performance_metrics SET sharpe=1.0 WHERE day=0 AND agent_id=0 AND pnl_basis='APL'"
        )
    payload["db_sha256"] = hashlib.sha256(database.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert compare_runs(base, candidate, mode="replay").passed
    result = compare_runs(base, candidate, mode="replay", require_full_replay=True)
    assert not result.passed and all(result.matches)
    assert result.risk is not None and not result.risk.matches
    assert result.accounting_sha256 == rows[0]["accounting_sha256"]
    assert result.differences[0].table == "eod_agent_performance_metrics"
    assert result.differences[0].columns == ("sharpe",)
    invalid_row = {}
    with pytest.raises(ValueError, match="risk replay differs"):
        benchmark._validate_replay(row=invalid_row, directory=candidate, baseline=base, days=2)
    assert invalid_row["risk_status"] == "DIFFERENT"
    assert invalid_row["accounting_sha256"] == rows[0]["accounting_sha256"]


def test_matrix_freezes_history_and_refuses_overwrite(tmp_path: Path) -> None:
    source = source_snapshot(tmp_path / "source")
    history = source / "inputs" / "historical_ohlcv.csv"
    history.parent.mkdir()
    history.write_text("symbol,date,open,high,low,close,volume\n", encoding="utf-8")
    config_path = source / "market_structure.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["historical_prices"] = {"enabled": True, "path": "inputs/historical_ohlcv.csv"}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    benchmark = WorkerBenchmark(
        root=ROOT,
        source_run=source,
        output_dir=tmp_path / "matrix",
        pairs=(WorkerCounts(1, 1), WorkerCounts(2, 3)),
    )
    settings, digests = benchmark.freeze_inputs()
    frozen = Path(settings["historical_prices"]["path"])
    assert frozen.read_bytes() == history.read_bytes() and frozen != history
    history.write_text("changed original", encoding="utf-8")
    benchmark.verify_inputs(digests=digests)
    frozen.write_text("changed snapshot", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        benchmark.verify_inputs(digests=digests)
    with pytest.raises(FileExistsError):
        benchmark.freeze_inputs()


def test_matrix_rejects_missing_baseline_or_duplicate_pairs(tmp_path: Path) -> None:
    for pairs in (
        (WorkerCounts(2, 2), WorkerCounts(1, 1)),
        (WorkerCounts(1, 1), WorkerCounts(1, 1)),
        (WorkerCounts(1, 1),),
    ):
        with pytest.raises(ValueError, match="starting with 1/1"):
            WorkerBenchmark(
                root=ROOT, source_run=tmp_path, output_dir=tmp_path / "matrix", pairs=pairs
            )


def test_failed_case_preserves_manifest_and_pending_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_snapshot(tmp_path / "source")
    target = tmp_path / "matrix"
    benchmark = WorkerBenchmark(
        root=ROOT,
        source_run=source,
        output_dir=target,
        pairs=(WorkerCounts(1, 1), WorkerCounts(2, 2)),
    )

    def fail(**kwargs: object) -> float:
        raise RuntimeError("intentional child process failure")

    monkeypatch.setattr(benchmark, "_launch", fail)
    with pytest.raises(RuntimeError, match="intentional child"):
        benchmark.run()
    assert json.loads((target / "benchmark_manifest.json").read_text())["status"] == "FAIL"
    with (target / "worker_matrix.csv").open(newline="", encoding="utf-8") as stream:
        assert [row["status"] for row in csv.DictReader(stream)] == ["FAIL", "PENDING", "PENDING"]


def test_cross_engine_matrix_plan_and_checkpoint_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_MATCHING_BACKEND", "rust")
    pairs = (WorkerCounts(1, 1), WorkerCounts(3, 5))
    settings = dict(root=ROOT, source_run=tmp_path, output_dir=tmp_path / "matrix", pairs=pairs)
    normal = WorkerBenchmark(**settings)
    assert all(case.matching_history(days=3) == ["rust"] * 3 for case in normal.cases)
    matrix = WorkerBenchmark(**settings, cross_engine_replay=True)
    assert {case.name: case.matching_history(days=3) for case in matrix.cases} == {
        "agents_1_markets_1": ["python"] * 3,
        "agents_3_markets_5": ["python"] * 3,
        "checkpoint_replay": ["python"] * 3,
        "rust_uninterrupted": ["rust"] * 3,
        "checkpoint_python_to_rust": ["python", "rust", "rust"],
        "checkpoint_rust_to_python": ["rust", "python", "python"],
    }
    assert (matrix.cases[-2].opening, matrix.cases[-2].resumed) == pairs
    assert (matrix.cases[-1].opening, matrix.cases[-1].resumed) == pairs[::-1]
    with pytest.raises(ValueError, match="requires checkpoint replay"):
        WorkerBenchmark(**settings, cross_engine_replay=True, checkpoint_replay=False)

    # A launcher cannot receive credit for cross-engine replay merely because
    # hashes agree; the checkpoint must prove the requested segment selection.
    manifest_path = tmp_path / "checkpoints" / "day_0003" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "next_day": 3,
                "matching_backend_by_day": ["rust", "python", "python"],
            }
        )
    )
    assert WorkerBenchmark._validate_matching_history(
        directory=tmp_path, expected=["rust", "python", "python"]
    ) == ["rust", "python", "python"]
    with pytest.raises(ValueError, match="selection disagrees"):
        WorkerBenchmark._validate_matching_history(
            directory=tmp_path, expected=["rust", "rust", "rust"]
        )
