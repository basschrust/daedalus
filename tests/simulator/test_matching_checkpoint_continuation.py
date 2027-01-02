"""Portable EoD boundaries: exact economics across engines and worker schedules."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from marketsim.agent.agent import Agent
from marketsim.analysis.counterfactual import compare_runs
from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.market.instruments.security import Security
from marketsim.native.numeric import NativeNumericBridge
from marketsim.risk.daily_calibration import DailyCalibratedSimulator
from marketsim.simulator import checkpoint, simulator as simulator_module
from tests.reference_snapshot import ReferenceSnapshot
from tests.run.test_worker_benchmark import source_snapshot
from tests.simulator.test_eod_scalability import run_mixed
from tests.simulator.test_market_workers import scenario


@pytest.fixture(scope="module")
def mixed_reference(tmp_path_factory: pytest.TempPathFactory) -> ReferenceSnapshot[tuple]:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    with pytest.MonkeyPatch.context() as settings:
        settings.setenv(MatchingBackendSpec.ENV, "python")
        result = run_mixed(
            root=tmp_path_factory.mktemp("mixed_python_reference"),
            mode="optimized",
            workers=1,
            audited=True,
            resume=False,
            monkeypatch=settings,
        )
    return ReferenceSnapshot.capture(result=result)


@pytest.mark.parametrize(
    ("opening", "resumed", "opening_workers", "resumed_workers"),
    [
        ("python", "rust", 1, 2),
        ("python", "rust", 2, 1),
        ("rust", "python", 1, 2),
        ("rust", "python", 2, 1),
        ("rust", "rust", 2, 1),
    ],
)
def test_mixed_cross_engine_checkpoint_exact_economics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opening: str,
    resumed: str,
    opening_workers: int,
    resumed_workers: int,
    mixed_reference: ReferenceSnapshot[tuple],
) -> None:
    monkeypatch.setenv(MatchingBackendSpec.ENV, opening)
    # This fixture compares every database table, including nonempty VaR
    # horizons, Greeks, derived marks, accounting, and agent ID/RNG streams.
    assert (
        run_mixed(
            root=tmp_path,
            mode="optimized",
            workers=opening_workers,
            audited=True,
            resume=True,
            monkeypatch=monkeypatch,
            resume_matching=resumed,
            resume_workers=resumed_workers,
        )
        == mixed_reference.restore()
    )


def test_periodic_checkpoint_keeps_live_matching_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MatchingBackendSpec.ENV, "python")
    sim = scenario(root=tmp_path)
    sim.days = 2
    sim.sim_time = 1
    try:
        sim.sod(day=0)
        sim.step()
        sim.eod(day=0)
        executor = sim._market_execution_executor
        spec = sim._matching_backend_spec
        first = checkpoint.save_checkpoint(simulator=sim, next_day=1)
        assert sim._market_execution_executor is executor
        assert sim._matching_backend_spec is spec

        # A periodic snapshot is not a new process or a resume boundary.
        # Deliberately make a new Rust selection impossible in this interpreter.
        monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
        monkeypatch.setattr(NativeNumericBridge, "load_optional", staticmethod(lambda: None))
        checkpoint._reopen_periodic_repository(sim)
        sim.sod(day=1)
        sim.step()
        sim.eod(day=1)
        final = checkpoint.save_checkpoint(simulator=sim, next_day=2)
        assert json.loads((first / "manifest.json").read_text())["matching_backend_by_day"] == [
            "python"
        ]
        assert json.loads((final / "manifest.json").read_text())["matching_backend_by_day"] == [
            "python",
            "python",
        ]
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()

    # Reporting does not resolve a new deployment or require the native wheel.
    restored, next_day = checkpoint.load_checkpoint(run_dir=tmp_path, allow_complete=True)
    try:
        assert next_day == 2
        assert restored._matching_backend_spec is None
        assert restored._matching_backend_history == ["python", "python"]
    finally:
        checkpoint._close_checkpoint_runtime(simulator=restored)


def test_failed_rust_resume_does_not_replace_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MatchingBackendSpec.ENV, "python")
    sim = scenario(root=tmp_path)
    sim.days = 2
    sim.sim_time = 1
    assert not checkpoint.run_days(simulator=sim, stop_after_day=1)
    pointer = tmp_path / "checkpoints" / "checkpoint_latest.json"
    manifest = tmp_path / "checkpoints" / "day_0001" / "manifest.json"
    saved = pointer.read_bytes(), manifest.read_bytes()
    monkeypatch.setenv(MatchingBackendSpec.ENV, "rust")
    monkeypatch.setattr(NativeNumericBridge, "load_optional", staticmethod(lambda: None))
    with pytest.raises(RuntimeError, match="daedalus_native extension is not installed"):
        checkpoint.resume_run(run_dir=tmp_path)
    assert saved == (pointer.read_bytes(), manifest.read_bytes())
    assert not (tmp_path / "checkpoints" / "day_0002").exists()
    # Explicit recovery restores the previously accepted database, including
    # any SoD writes from the failed attempt. No implicit engine fallback.
    monkeypatch.setenv(MatchingBackendSpec.ENV, "python")
    assert checkpoint.resume_run(run_dir=tmp_path, recover=True)
    final = tmp_path / "checkpoints" / "day_0002" / "manifest.json"
    assert json.loads(final.read_text())["matching_backend_by_day"] == ["python", "python"]


def test_history_tampering_is_rejected_on_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MatchingBackendSpec.ENV, "python")
    sim = scenario(root=tmp_path)
    sim.days = 2
    sim.sim_time = 1
    assert not checkpoint.run_days(simulator=sim, stop_after_day=1)
    manifest = tmp_path / "checkpoints" / "day_0001" / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["matching_backend_by_day"] = ["rust"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError, match="history disagrees"):
        checkpoint.load_checkpoint(run_dir=tmp_path)


@pytest.mark.parametrize(("opening", "resumed"), [("python", "rust"), ("rust", "python")])
def test_completed_run_extension_across_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opening: str,
    resumed: str,
) -> None:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    # Keep real checkpoint/report completion and accounting; omit only plots.
    monkeypatch.setattr(Agent, "show_summary", lambda self: None)
    monkeypatch.setattr(Security, "show_summary", lambda self: None)
    monkeypatch.setattr(simulator_module, "plot_execution_volumes_by_asset", lambda *a, **k: None)
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "serial")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    monkeypatch.setenv(MatchingBackendSpec.ENV, "python")
    baseline = source_snapshot(tmp_path / "baseline")
    cfg = yaml.safe_load((baseline / "market_structure.yaml").read_text(encoding="utf-8"))
    assert checkpoint.run_days(simulator=DailyCalibratedSimulator(output_dir=baseline, **cfg))

    original = source_snapshot(tmp_path / "original")
    cfg["days"] = 1
    (original / "market_structure.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setenv(MatchingBackendSpec.ENV, opening)
    assert checkpoint.run_days(simulator=DailyCalibratedSimulator(output_dir=original, **cfg))
    source_files = (
        original / "daedalus.duckdb",
        original / "checkpoints" / "checkpoint_latest.json",
        original / "checkpoints" / "day_0001" / "manifest.json",
        original / "checkpoints" / "day_0001" / "state.pickle",
        original / "checkpoints" / "day_0001" / "daedalus.duckdb",
    )
    before = tuple(path.read_bytes() for path in source_files)
    monkeypatch.setenv(MatchingBackendSpec.ENV, resumed)
    if resumed == "python":
        # The completed Rust graph must load even if the native module is
        # subsequently unavailable to the Python interpreter.
        monkeypatch.setitem(sys.modules, "daedalus_native", None)
        assert NativeNumericBridge.load_optional() is None
    target = checkpoint.extend_run(run_dir=original, additional_days=1)
    assert before == tuple(path.read_bytes() for path in source_files)
    manifest = json.loads((target / "checkpoints" / "day_0002" / "manifest.json").read_text())
    assert manifest["matching_backend_by_day"] == [opening, resumed]
    assert compare_runs(baseline, target, mode="replay", require_full_replay=True).passed
