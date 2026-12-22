import csv
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.utils.phase_timings import PhaseTimings


def test_nested_timings_distinguish_inclusive_and_exclusive(monkeypatch):
    clock = iter([0, 10, 30, 50, 90, 100])
    monkeypatch.setattr("marketsim.utils.phase_timings.perf_counter_ns", lambda: next(clock))
    cpu_clock = iter([0, 3, 9, 11, 16, 20])
    monkeypatch.setattr("marketsim.utils.phase_timings.process_time_ns", lambda: next(cpu_clock))
    profiler = PhaseTimings(enabled=True)
    profiler.begin_day(0)
    with profiler.measure("tick.total"):
        with profiler.measure("decision"):
            pass
        with profiler.measure("decision"):
            pass
    stats = {row["stage"]: row for row in profiler.rows()}
    assert stats["tick.total"]["inclusive_seconds"] == "0.000000100"
    assert stats["tick.total"]["exclusive_seconds"] == "0.000000040"
    assert stats["decision"]["calls"] == 2
    assert stats["decision"]["inclusive_seconds"] == "0.000000060"
    assert stats["decision"]["max_ms"] == "0.000040"
    assert stats["tick.total"]["cpu_inclusive_seconds"] == "0.000000020"
    assert stats["tick.total"]["cpu_exclusive_seconds"] == "0.000000009"


def test_disabled_mode_neither_reads_clock_nor_writes(monkeypatch, tmp_path):
    clock = Mock(side_effect=AssertionError("disabled timing read clock"))
    monkeypatch.setattr("marketsim.utils.phase_timings.perf_counter_ns", clock)
    monkeypatch.setattr("marketsim.utils.phase_timings.process_time_ns", clock)
    profiler = PhaseTimings()
    profiler.begin_day(0)
    with profiler.measure("decision"):
        pass
    profiler.flush(tmp_path)
    assert profiler.rows() == []
    assert not list(tmp_path.iterdir())
    clock.assert_not_called()


def test_flush_preserves_previous_days_and_replaces_replayed_day(tmp_path):
    profiler = PhaseTimings(enabled=True)
    for day, stage in [(0, "old"), (1, "seal"), (0, "new"), (-1, "finalization.base")]:
        profiler.begin_day(day)
        with profiler.measure(stage):
            pass
        profiler.flush(tmp_path)
    with (tmp_path / profiler.FILENAME).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["day"], row["stage"]) for row in rows] == [
        ("0", "new"),
        ("1", "seal"),
        ("-1", "finalization.base"),
    ]
    assert not (tmp_path / "phase_timings.csv.tmp").exists()


def test_exception_unwinds_timing_stack_and_checkpoint_is_serializable():
    profiler = PhaseTimings(enabled=True)
    profiler.begin_day(7)
    with pytest.raises(RuntimeError, match="test failure"), profiler.measure("tick.total"):
        with profiler.measure("decision"):
            raise RuntimeError("test failure")
    restored = pickle.loads(pickle.dumps(profiler))
    assert restored.rows() == profiler.rows()
    restored.begin_day(8)
    assert restored.rows() == []


def test_env_switch_is_simulator_local_and_refreshes_at_session_boundary(monkeypatch):
    monkeypatch.delenv(PhaseTimings.ENV_VAR, raising=False)
    first, second = SimpleNamespace(), SimpleNamespace()
    assert not PhaseTimings.for_simulator(first).enabled
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    assert PhaseTimings.for_simulator(second).enabled
    assert not PhaseTimings.for_simulator(first).enabled
    assert PhaseTimings.for_simulator(first, refresh=True).enabled
    assert first._phase_timings is not second._phase_timings
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "typo")
    with pytest.raises(ValueError, match=PhaseTimings.ENV_VAR):
        PhaseTimings.for_simulator(first, refresh=True)


def test_locked_diagnostics_report_does_not_abort_simulation(monkeypatch, tmp_path):
    profiler = PhaseTimings(enabled=True)
    profiler.begin_day(0)
    with profiler.measure("tick.total"):
        pass
    simulator = SimpleNamespace(output_dir=tmp_path, logger=Mock())
    monkeypatch.setattr(
        "marketsim.utils.phase_timings.os.replace", Mock(side_effect=PermissionError("locked"))
    )
    profiler.persist(simulator)
    simulator.logger.warning.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_legacy_csv_preserves_unknown_cpu_time(tmp_path):
    profiler = PhaseTimings(enabled=True)
    path = tmp_path / profiler.FILENAME
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=profiler.LEGACY_COLUMNS)
        writer.writeheader()
        writer.writerow(dict.fromkeys(profiler.LEGACY_COLUMNS, "0") | {"stage": "old"})
    profiler.begin_day(1)
    with profiler.measure("new"):
        pass
    profiler.flush(tmp_path)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["cpu_inclusive_seconds"] == ""
    assert float(rows[1]["cpu_inclusive_seconds"]) >= 0


def test_report_scope_is_local_and_unwinds_on_failure() -> None:
    profiler = PhaseTimings(enabled=True)
    profiler.begin_day(-1)
    with pytest.raises(RuntimeError, match="report failure"):
        with profiler.reporting("finalization.agent_reports"):
            with PhaseTimings.report_measure("plot"):
                raise RuntimeError("report failure")
    with PhaseTimings.report_measure("unscoped"):
        pass
    assert [row["stage"] for row in profiler.rows()] == ["finalization.agent_reports.plot"]


def test_worker_files_replace_replayed_days_and_do_not_enter_checkpoint(tmp_path) -> None:
    master = PhaseTimings(enabled=True)
    for day, pid in [(0, 7), (1, 7), (0, 8)]:
        master.begin_day(day)
        worker = PhaseTimings(enabled=True)
        worker.begin_day(day)
        worker.add_sample(stage="decision.strategy", elapsed_ns=100, cpu_ns=70)
        master.merge_worker(worker=worker)
        master.record_worker(
            worker_id=0,
            pid=pid,
            members=((42, "NoiseAgent"),),
            worker=worker,
            tick_row={"day": day, "tick": 0, "worker_id": 0, "pid": pid},
        )
        master.flush(tmp_path)
    for name in (master.WORKER_FILENAME, master.WORKER_TICK_FILENAME):
        with (tmp_path / name).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert [(row["day"], row["pid"]) for row in rows] == [("0", "8"), ("1", "7")]
    restored = pickle.loads(pickle.dumps(master))
    assert restored.rows() == master.rows()
    assert restored.worker_rows() == []
    assert restored._worker_ticks == []
    # Replaying as a sequential profiled session must not leave stale shard rows.
    master.begin_day(0)
    with master.measure("decision"):
        pass
    master.flush(tmp_path)
    # Finalization must not remove worker data from any trading day.
    master.begin_day(-1)
    with master.measure("finalization.base"):
        pass
    master.flush(tmp_path)
    for name in (master.WORKER_FILENAME, master.WORKER_TICK_FILENAME):
        with (tmp_path / name).open(newline="", encoding="utf-8") as file:
            assert [row["day"] for row in csv.DictReader(file)] == ["1"]


def test_market_traffic_aggregates_replaces_replayed_days_and_excludes_checkpoints(
    tmp_path: Path,
) -> None:
    profiler = PhaseTimings(enabled=True)
    for day, size in ((0, 100), (1, 200), (0, 300)):
        profiler.begin_day(day)
        with profiler.measure("execution"):
            for _ in range(2):
                profiler.record_market_traffic(
                    stage="execution",
                    requests=4,
                    request_bytes=size,
                    responses=4,
                    response_bytes=size * 2,
                    market_replies=7,
                    full_order_records=100,
                    upsert_records=8,
                    removed_ids=3,
                    unchanged_replies=2,
                )
        profiler.flush(tmp_path)
    path = tmp_path / profiler.MARKET_IPC_FILENAME
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(r["day"], r["barriers"], r["request_bytes"]) for r in rows] == [
        ("0", "2", "600"),
        ("1", "2", "400"),
    ]
    assert rows[0]["upsert_records"] == "16"
    restored = pickle.loads(pickle.dumps(profiler))
    assert restored.market_traffic_rows() == []
    profiler.begin_day(0)
    with profiler.measure("execution"):
        pass
    profiler.flush(tmp_path)
    profiler.begin_day(-1)
    with profiler.measure("finalization.base"):
        pass
    profiler.flush(tmp_path)
    with path.open(newline="", encoding="utf-8") as file:
        assert [row["day"] for row in csv.DictReader(file)] == ["1"]


def test_decision_traffic_counts_transport_and_replaces_replayed_days(tmp_path: Path) -> None:
    profiler = PhaseTimings(enabled=True)
    for day, transport in ((0, "pipe"), (1, "shared"), (0, "shared")):
        profiler.begin_day(day)
        with profiler.measure("decision"):
            for size, capacity in ((100, 65536), (250, 131072)):
                profiler.record_decision_traffic(
                    transport=transport,
                    requests=4,
                    public_payload_bytes=size,
                    request_bytes=4000,
                    shared_capacity_bytes=capacity if transport == "shared" else 0,
                )
        profiler.flush(tmp_path)
    path = tmp_path / profiler.DECISION_IPC_FILENAME
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(r["day"], r["transport"]) for r in rows] == [("0", "shared"), ("1", "shared")]
    assert rows[0] == {
        "day": "0",
        "transport": "shared",
        "barriers": "2",
        "requests": "8",
        "public_payload_bytes": "350",
        "pipe_public_payload_bytes": "0",
        "shared_public_payload_bytes": "350",
        "avoided_pipe_public_payload_bytes": "1400",
        "request_bytes": "8000",
        "shared_capacity_peak_bytes": "131072",
    }
    restored = pickle.loads(pickle.dumps(profiler))
    assert restored.decision_traffic_rows() == []
    profiler.begin_day(0)
    with profiler.measure("decision"):
        pass
    profiler.flush(tmp_path)
    profiler.begin_day(-1)
    with profiler.measure("finalization.base"):
        pass
    profiler.flush(tmp_path)
    with path.open(newline="", encoding="utf-8") as file:
        assert [row["day"] for row in csv.DictReader(file)] == ["1"]
