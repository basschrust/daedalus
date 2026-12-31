"""Population identities, truthful performance diagnostics and real economic replay."""

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from marketsim.utils.distributed_ids import StableIdPlan, agent_actor_key
from run import benchmark_diagnostics
from run.benchmark_diagnostics import ProcessTreeMemory, SessionDiagnostics
from run.benchmark_scalability import PopulationScale, ScalabilityBenchmark
from run.benchmark_workers import ROOT, WorkerBenchmark, WorkerCounts
from tests.run.test_worker_benchmark import source_snapshot


def test_population_clones_preserve_configs_and_identity_order() -> None:
    config = {
        "markets": {"A": {}},
        "agents": {
            "noise": {"number": 2, "agent_class": "NoiseAgent", "config": {"cash": {"PLN": 1}}},
            "other": {"number": 1, "agent_class": "PassiveAgent"},
        },
    }
    scaled = PopulationScale.config(original=config, multiplier=3)
    assert list(scaled["agents"]) == [
        "noise",
        "other",
        "noise__scale_2",
        "other__scale_2",
        "noise__scale_3",
        "other__scale_3",
    ]
    assert sum(group["number"] for group in scaled["agents"].values()) == 9
    scaled["agents"]["noise__scale_2"]["config"]["cash"]["PLN"] = 2
    assert config["agents"]["noise"]["config"]["cash"]["PLN"] == 1
    assert scaled["agents"]["noise__scale_3"]["config"]["cash"]["PLN"] == 1
    reference = StableIdPlan.build(
        markets=["A"], agents=[agent_actor_key("noise", 0), agent_actor_key("other", 0)]
    )
    candidate = reference.extended(
        agents=[agent_actor_key("noise__scale_2", 0), agent_actor_key("other__scale_2", 0)]
    )
    PopulationScale.validate(reference=reference, candidate=candidate, multiplier=2)
    with pytest.raises(ValueError, match="identity prefix"):
        PopulationScale.validate(reference=reference, candidate=reference, multiplier=2)
    config["markets"]["A"]["agent_groups"] = {"local": {"number": 1}}
    with pytest.raises(ValueError, match="exclusively global"):
        PopulationScale.config(original=config, multiplier=2)
    config["markets"]["A"].clear()
    config["agents"]["noise__scale_2"] = config["agents"]["noise"]
    with pytest.raises(ValueError, match="collision"):
        PopulationScale.config(original=config, multiplier=2)


def test_anomalies_do_not_remove_sessions_or_certify_speedup() -> None:
    rows = [
        {"case": "reference", "tick_speedup": 1.0, "finalization_seconds": 10.0},
        {"case": "candidate", "tick_speedup": 1.5, "finalization_seconds": 100.0},
    ]
    sessions = []
    for case in rows:
        day_rows = [
            {
                "case": case["case"],
                "day": day,
                "tick_seconds": tick,
                "eod_seconds": 2.0,
                "strategy_cpu_seconds": 1.0,
                "anomaly": "",
            }
            for day, tick in enumerate(
                [10.0, 10.0, 10.0, 90.0] if case["case"] == "candidate" else [10.0] * 4
            )
        ]
        SessionDiagnostics.flag_anomalies(day_rows)
        sessions.extend(day_rows)
    ScalabilityBenchmark._flag_performance(rows=rows, sessions=sessions, days=4)
    assert len(sessions) == 8
    assert rows[0]["performance_status"] == "OK"
    assert rows[1]["performance_status"] == "FLAGGED"
    assert rows[1]["flagged_sessions"] == 1 and rows[1]["finalization_flag"] == "SLOW"
    assert rows[1]["tick_speedup"] == 1.5 and rows[1]["comparable_tick_speedup"] is None
    assert sessions[-1]["tick_seconds"] == 90.0


def test_uniform_strategy_cpu_slowdown_flagged_across_cases() -> None:
    rows = [
        {"case": "ref", "tick_speedup": 1.0, "finalization_seconds": None},
        {"case": "slow", "tick_speedup": 0.1, "finalization_seconds": None},
    ]
    sessions = [
        {"case": row["case"], "day": day, "strategy_cpu_seconds": cpu, "anomaly": ""}
        for row, cpu in zip(rows, [1.0, 12.0], strict=True)
        for day in range(4)
    ]
    ScalabilityBenchmark._flag_performance(rows=rows, sessions=sessions, days=4)
    assert rows[1]["flagged_sessions"] == 4
    assert rows[1]["performance_status"] == "FLAGGED"


def test_explicit_worker_matrix_pins_reference_and_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_MATCHING_BACKEND", "rust")
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE", "true")
    benchmark = WorkerBenchmark(
        root=ROOT,
        source_run=tmp_path,
        output_dir=tmp_path / "out",
        pairs=(WorkerCounts(1, 1), WorkerCounts(2, 3)),
        checkpoint_replay=False,
        matching_engines=("python", "rust"),
        repetitions=2,
    )
    assert len(benchmark.cases) == len({case.name for case in benchmark.cases}) == 8
    assert benchmark.cases[0].opening_matching == "python"
    assert benchmark.cases[0].opening == WorkerCounts(1, 1)
    assert benchmark.environment["DAEDALUS_PROFILE_NATIVE"] == "false"
    assert not any(case.resumed for case in benchmark.cases)
    assert [(case.opening_matching, case.opening) for case in benchmark.cases[:4]] == [
        (case.opening_matching, case.opening) for case in reversed(benchmark.cases[4:])
    ]


def test_population_matrix_real_python_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_snapshot(tmp_path / "source")
    cfg_path = source / "market_structure.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["days"] = 1
    cfg["sim_time"] = 3
    cfg["agents"]["passive"] = {
        "number": 1,
        "agent_class": "PassiveAgent",
        "config": {"initial_cash": {"PLN": 100000}},
    }
    # This group is skipped by the actual simulator because there are no options.
    cfg["agents"]["ineligible"] = {
        "number": 2,
        "agent_class": "PassiveAgent",
        "instrument_classes": ["option"],
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    original = cfg_path.read_bytes()
    target = tmp_path / "matrix"
    monkeypatch.setenv("DAEDALUS_MATCHING_BACKEND", "rust")  # no native wheel required
    benchmark = ScalabilityBenchmark(
        root=ROOT,
        source_run=source,
        output_dir=target,
        multipliers=(1, 2),
        pairs=(WorkerCounts(1, 1), WorkerCounts(2, 2)),
        engines=("python",),
        sample_memory=False,
    )
    benchmark.run()
    assert cfg_path.read_bytes() == original
    manifest = json.loads((target / "scalability_manifest.json").read_text())
    assert manifest["status"] == manifest["economic_status"] == "PASS"
    assert manifest["performance_status"] in ("INSUFFICIENT_SESSIONS", "FLAGGED")
    assert [item["agents"] for item in manifest["populations"]] == [7, 14]
    with (target / "scalability_matrix.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["agent_count"] for row in rows] == ["7", "7", "14", "14"]
    assert [row["status"] for row in rows] == ["REFERENCE", "PASS"] * 2
    for a, b in ((rows[0], rows[1]), (rows[2], rows[3])):
        for field in (
            "ohlcv_sha256",
            "executions_sha256",
            "orders_sha256",
            "accounting_sha256",
            "risk_sha256",
        ):
            assert a[field] == b[field] and len(a[field]) == 64
        assert a["tick_speedup"] == "1.0" and a["decision_speedup"] == "1.0"
        assert a["agent_request_bytes"] == "0" and int(b["agent_request_bytes"]) > 0
        assert int(a["strategy_calls.NoiseAgent"]) == int(b["strategy_calls.NoiseAgent"])
        assert float(b["agent_request_encode_worker_seconds"]) > 0
        assert a["memory_status"] == b["memory_status"] == "DISABLED"
        assert b["comparable_tick_speedup"] == ""
    assert len(benchmark.sessions) == 4
    for population in manifest["populations"]:
        assert len(population["input_sha256"]["market_structure.yaml"]) == 64
    directory = target / "population_0002x/matrix/python_agents_2_markets_2_r01"
    broken = tmp_path / "incomplete"
    broken.mkdir()
    for name in ("phase_timings.csv", "worker_tick_timings.csv", "market_ipc_timings.csv"):
        shutil.copy2(directory / name, broken / name)
    with pytest.raises(ValueError, match="decision IPC diagnostics"):
        SessionDiagnostics.read(directory=broken, days=1, ticks=3, agents=14, agent_workers=[2])


def test_failure_cannot_certify_unexecuted_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_snapshot(tmp_path / "source")
    benchmark = ScalabilityBenchmark(
        root=ROOT,
        source_run=source,
        output_dir=tmp_path / "output",
        multipliers=(1, 2),
        pairs=(WorkerCounts(1, 1), WorkerCounts(2, 2)),
        engines=("python",),
        sample_memory=False,
    )

    def fail(self: WorkerBenchmark) -> None:
        raise ValueError("economic replay mismatch")

    monkeypatch.setattr(WorkerBenchmark, "run", fail)
    with pytest.raises(ValueError, match="economic replay mismatch"):
        benchmark.run()
    manifest = json.loads((benchmark.output_dir / "scalability_manifest.json").read_text())
    assert manifest["status"] == "FAIL"
    assert manifest["economic_status"] == "NOT_ACCEPTED"
    assert manifest["performance_status"] == "INCOMPLETE"
    assert len(manifest["populations"]) == 1


def test_optional_memory_sampler_does_not_require_psutil(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark_diagnostics, "psutil", None)
    log = tmp_path / "console.txt"
    with log.open("w", encoding="utf-8") as stream:
        returncode, memory = ProcessTreeMemory.run(
            command=[sys.executable, "-c", "print('ok')"],
            cwd=tmp_path,
            environment=dict(os.environ),
            stream=stream,
        )
    assert returncode == 0
    assert memory == {"status": "UNAVAILABLE", "samples": 0}
    assert log.read_text().strip() == "ok"
