"""Profile collection is optional, transportable, and separate from economics."""

import csv
import pickle
from pathlib import Path
from types import SimpleNamespace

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
    timings = PhaseTimings(enabled=True)
    timings.begin_day(0)
    with timings.measure("tick.total"), timings.profile_native(scope="coordinator.tick"):
        sum(range(100))
    timings.flush(tmp_path)
    assert (tmp_path / PhaseTimings.FILENAME).exists()
    assert not (tmp_path / NativeComponentProfile.FILENAME).exists()
    report = NativeProfileReport.build(source=tmp_path)
    assert report["function_scopes"] == {}


def test_native_profiles_are_merged_after_worker_transport_and_replace_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NativeComponentProfile.ENV_VAR, "true")
    master = PhaseTimings(enabled=True)
    for day in (0, 1, 1):
        master.begin_day(day)
        worker = PhaseTimings(enabled=True)
        worker.begin_day(day)
        with (
            worker.measure("execution.market_worker.matching"),
            worker.profile_native(scope="market_worker.match"),
        ):
            sum(range(100))
        restored = pickle.loads(pickle.dumps(worker))
        master.merge_worker(worker=restored)
        master.merge_worker(worker=restored)
        with master.measure("tick.total"), master.profile_native(scope="coordinator.tick"):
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
