"""Profile collection is optional, transportable, and separate from economics."""

import cProfile
import csv
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.utils.native_component_profile import NativeComponentProfile
from marketsim.utils.phase_timings import PhaseTimings
from run.profile_native import NativeProfileReport


def test_native_profile_requires_phase_timings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "false")
    with pytest.raises(ValueError, match="requires DAEDALUS_PROFILE_PHASES"):
        PhaseTimings.for_simulator(SimpleNamespace())


def test_disabled_native_profile_writes_only_phase_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "false")
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    timings = PhaseTimings.for_simulator(SimpleNamespace())
    timings.begin_day(0)
    with timings.measure("tick.total"), timings.profile_native(scope="coordinator.tick", tick=0):
        sum(range(100))
    timings.flush(tmp_path)
    assert (tmp_path / PhaseTimings.FILENAME).exists()
    assert not (tmp_path / NativeComponentProfile.FILENAME).exists()
    assert not (tmp_path / NativeComponentProfile.COVERAGE_FILENAME).exists()
    report = NativeProfileReport.build(source=tmp_path)
    assert report["function_scopes"] == {}


def test_native_profiles_are_merged_after_worker_transport_and_replace_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    master = PhaseTimings.for_simulator(SimpleNamespace())
    for day in (0, 1, 1):
        master.begin_day(day)
        worker = PhaseTimings(enabled=True, native_settings=master.native_settings)
        worker.begin_day(day)
        with (
            worker.measure("execution.market_worker.matching"),
            worker.profile_native(scope="market_worker.match", tick=0),
        ):
            sum(range(100))
        restored = pickle.loads(pickle.dumps(worker))
        master.merge_worker(worker=restored)
        master.merge_worker(worker=restored)
        with master.measure("tick.total"), master.profile_native(scope="coordinator.tick", tick=0):
            sum(range(200))
        master.flush(tmp_path)
    with (tmp_path / NativeComponentProfile.FILENAME).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    identities = {
        (row["day"], row["scope"], row["module"], row["function"], row["line"]) for row in rows
    }
    assert len(identities) == len(rows)
    sums = [
        row
        for row in rows
        if row["scope"] == "market_worker.match"
        and row["function"] == "<built-in method builtins.sum>"
    ]
    assert len(sums) == 2
    assert all(int(row["calls"]) == 2 for row in sums)
    report = NativeProfileReport.build(source=tmp_path, limit=100)
    assert report["days"] == [0, 1]
    assert set(report["function_scopes"]) == {"coordinator.tick", "market_worker.match"}
    assert report["function_scopes"]["market_worker.match"]["days"] == [0, 1]
    assert report["cpu_candidates"]["execution.market_worker.matching"]["calls"] == 4


def test_legacy_phase_cpu_is_unknown_not_zero(tmp_path: Path) -> None:
    phase_path = tmp_path / PhaseTimings.FILENAME
    with phase_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(PhaseTimings.LEGACY_COLUMNS)
        writer.writerow([0, "decision.strategy.CustomAgent", 2, 1.5, 1.5, 750, 900])
    report = NativeProfileReport.build(source=phase_path)
    assert report["cpu_candidates"]["decision.strategy.CustomAgent"]["cpu_seconds"] is None


def test_sampling_counts_logical_ticks_across_fresh_worker_accumulators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.EVERY_ENV_VAR, "3")
    monkeypatch.setenv(
        NativeComponentProfile.SCOPES_ENV_VAR,
        "coordinator.tick, market_worker.match, coordinator.eod",
    )
    master = PhaseTimings.for_simulator(SimpleNamespace())
    master.begin_day(0)
    profiler = Mock(wraps=cProfile.Profile)
    monkeypatch.setattr(cProfile, "Profile", profiler)
    with master.measure("start_of_day"), master.profile_native(scope="coordinator.sod"):
        sum(range(10))
    for tick in range(8):
        with (
            master.measure("tick.total"),
            master.profile_native(scope="coordinator.tick", tick=tick),
        ):
            sum(range(10))
        for _ in range(2):
            # Exactly like a market worker: a fresh accumulator each request.
            worker = PhaseTimings(enabled=True, native_settings=master.native_settings)
            worker.begin_day(0)
            with worker.profile_native(scope="market_worker.prepare", tick=tick):
                sum(range(10))
            with (
                worker.measure("execution.market_worker.matching"),
                worker.profile_native(scope="market_worker.match", tick=tick),
            ):
                sum(range(10))
            master.merge_worker(worker=pickle.loads(pickle.dumps(worker)))
    with master.measure("end_of_day.total"), master.profile_native(scope="coordinator.eod"):
        sum(range(10))
    master.flush(tmp_path)
    # No profiler is even constructed for skipped ticks or excluded scopes.
    assert profiler.call_count == 3 + 2 * 3 + 1
    report = NativeProfileReport.build(source=tmp_path, limit=100)
    coverage = report["function_coverage"]
    assert {
        scope: (data["sampled_invocations"], data["total_invocations"])
        for scope, data in coverage.items()
    } == {
        "coordinator.tick": (3, 8),
        "coordinator.sod": (0, 1),
        "coordinator.eod": (1, 1),
        "market_worker.prepare": (0, 16),
        "market_worker.match": (6, 16),
    }
    assert coverage["coordinator.eod"]["days"][0]["sample_every"] == 1
    assert not coverage["market_worker.prepare"]["days"][0]["selected"]
    assert set(report["function_scopes"]) == {
        "coordinator.tick",
        "coordinator.eod",
        "market_worker.match",
    }
    for scope, count in (("coordinator.tick", 3), ("market_worker.match", 6)):
        sums = [
            item
            for item in report["function_scopes"][scope]["top_functions"]
            if item["function"] == "<built-in method builtins.sum>"
        ]
        assert len(sums) == 1 and sums[0]["calls"] == count
    assert report["cpu_candidates"]["execution.market_worker.matching"]["calls"] == 16


@pytest.mark.parametrize(
    "variable,value",
    [
        (NativeComponentProfile.EVERY_ENV_VAR, "0"),
        (NativeComponentProfile.EVERY_ENV_VAR, "-2"),
        (NativeComponentProfile.EVERY_ENV_VAR, "2.5"),
        (NativeComponentProfile.EVERY_ENV_VAR, ""),
        (NativeComponentProfile.SCOPES_ENV_VAR, ""),
        (NativeComponentProfile.SCOPES_ENV_VAR, "coordinator.typo"),
        (NativeComponentProfile.SCOPES_ENV_VAR, "all,coordinator.tick"),
        (NativeComponentProfile.SCOPES_ENV_VAR, "coordinator.tick,"),
    ],
)
def test_native_settings_fail_early_only_when_enabled(
    variable: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    monkeypatch.setenv(variable, value)
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "false")
    assert PhaseTimings.for_simulator(SimpleNamespace()).native_settings is None
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    with pytest.raises(ValueError, match=variable):
        PhaseTimings.for_simulator(SimpleNamespace())


def test_coverage_supports_legacy_days_and_replaces_disabled_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    simulator = SimpleNamespace()
    master = PhaseTimings.for_simulator(simulator)
    for day in (0, 1):
        master.begin_day(day)
        with master.measure("tick.total"), master.profile_native(scope="coordinator.tick", tick=0):
            sum(range(10))
        master.flush(tmp_path)
        if day == 0:
            # A pre-sampling run has the same function CSV but no coverage file.
            (tmp_path / NativeComponentProfile.COVERAGE_FILENAME).unlink()
    report = NativeProfileReport.build(source=tmp_path)
    coverage = report["function_coverage"]["coordinator.tick"]
    assert coverage["sampled_invocations"] == coverage["total_invocations"] == 1
    assert coverage["function_days_without_coverage"] == [0]
    assert report["function_scopes"]["coordinator.tick"]["days"] == [0, 1]
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "false")
    master = PhaseTimings.for_simulator(simulator, refresh=True)
    master.begin_day(1)
    with master.measure("tick.total"):
        pass
    master.flush(tmp_path)
    report = NativeProfileReport.build(source=tmp_path)
    assert report["function_scopes"]["coordinator.tick"]["days"] == [0]
    assert report["function_coverage"]["coordinator.tick"]["days"] == []


def test_profile_all_excluded_scopes_has_coverage_but_no_functions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.SCOPES_ENV_VAR, "agent_worker.decision")
    timings = PhaseTimings.for_simulator(SimpleNamespace())
    timings.begin_day(0)
    with timings.measure("tick.total"), timings.profile_native(scope="coordinator.tick", tick=0):
        pass
    timings.flush(tmp_path)
    assert not (tmp_path / NativeComponentProfile.FILENAME).exists()
    report = NativeProfileReport.build(source=tmp_path)
    assert report["function_scopes"] == {}
    assert report["function_coverage"]["coordinator.tick"]["sampled_invocations"] == 0


def test_report_rejects_inconsistent_sampling_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PhaseTimings.ENV_VAR, "true")
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    timings = PhaseTimings.for_simulator(SimpleNamespace())
    timings.begin_day(0)
    with timings.measure("tick.total"), timings.profile_native(scope="coordinator.tick", tick=0):
        pass
    timings.flush(tmp_path)
    (tmp_path / NativeComponentProfile.FILENAME).unlink()
    with pytest.raises(ValueError, match="function data and coverage disagree"):
        NativeProfileReport.build(source=tmp_path)
