"""Checkpoint contract: terminal EOD, deterministic continuation and immutable reports."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from marketsim.simulator import checkpoint
from marketsim.utils.id_generator import id_generator


class FakeConnection:
    def __init__(self) -> None:
        self.closed = False
        self.checkpointed = False

    def execute(self, query: str):
        assert query == "CHECKPOINT"
        self.checkpointed = True
        return self

    def close(self) -> None:
        self.closed = True


class FakeRepo:
    def __init__(self, *, output_dir: Path):
        self.connection = FakeConnection()
        self.output_dir = output_dir


class FakeMarket:
    def __init__(self, *, directory: Path) -> None:
        self.asset_id = 1
        self.short_name = "TEST"
        self.currency = "PLN"
        self.output_dir = directory
        self.status = "active"
        self.eod_status = "closed"
        self.current_day = 0
        self.order_book = object()
        self.event_queue = object()
        self.repository = FakeRepo(output_dir=directory)
        self.logger = object()
        self.simulation_dates = None

    def sod(self) -> None:
        assert self.eod_status == "closed"
        self.eod_status = "open"
        self.order_book = object()
        self.event_queue = object()

    def eod(self) -> None:
        assert self.eod_status == "open"
        self.eod_status = "closed"
        self.current_day += 1


class FakeAgent:
    def __init__(self, *, market: FakeMarket, directory: Path) -> None:
        self.agent_id = 2
        self.group = "TEST"
        self.base_currency = "PLN"
        self.cash = {"PLN": 5}
        self.fx_rate_provider = None
        self.output_dir = directory
        self.repository = FakeRepo(output_dir=directory)
        self.logger = object()
        self.markets = {market.asset_id: market}
        self.abandoned_markets: dict = {}
        self.current_day = 0
        self.eod_status = "closed"
        self.summary_count = 0

    def sod(self) -> None:
        assert self.eod_status == "closed"
        self.eod_status = "open"

    def eod(self) -> None:
        assert self.eod_status == "open"
        self.eod_status = "closed"
        self.current_day += 1

    def show_summary(self) -> None:
        self.summary_count += 1
        out = Path(self.output_dir) / "agents_multimarket"
        out.mkdir(parents=True, exist_ok=True)
        (out / "agent.png").write_text(f"through {self.current_day}")


class FakeSimulator:
    def __init__(self, *, output_dir: Path, days: int = 4) -> None:
        market = FakeMarket(directory=output_dir)
        agent = FakeAgent(market=market, directory=output_dir)
        self.output_dir = output_dir
        self.days = days
        self.sim_time = 3
        self.current_time = 0
        self.repository = FakeRepo(output_dir=output_dir)
        self.logger = SimpleNamespace(info=lambda *args: None)
        self.markets = {market.asset_id: market}
        self.agents = {agent.agent_id: agent}
        self.daily_risk_calibration = None
        self.market_realism_report = None
        self.risk_greeks = {}
        self.simulation_dates = None
        self.observed: list[tuple[int, float, float]] = []
        self.finished = False

    def sod(self, *, day: int) -> None:
        self.current_time = 0
        for market in self.markets.values():
            market.sod()
        for agent in self.agents.values():
            agent.sod()

    def step(self) -> None:
        self.observed.append((self.current_time, random.random(), float(np.random.random())))
        self.current_time += 1

    def show_progress_bar(self, step: int) -> None:
        pass

    def eod(self, *, day: int) -> None:
        for market in self.markets.values():
            market.eod()
        for agent in self.agents.values():
            agent.eod()

    def _close_agent_decisions(self) -> None:
        pass

    def end_sim(self) -> None:
        self.finished = True
        for agent in self.agents.values():
            agent.show_summary()


@pytest.fixture
def fake_io(*, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        checkpoint,
        "create_repository",
        lambda *, driver, output_dir: FakeRepo(output_dir=output_dir),
    )
    monkeypatch.setattr(checkpoint, "setup_market_logger", lambda **kw: object())
    monkeypatch.setattr(checkpoint, "setup_agent_logger", lambda **kw: object())
    monkeypatch.setattr(checkpoint, "_source_digest", lambda: "test-source")
    monkeypatch.setattr(checkpoint, "_versions", lambda: {"duckdb": "test-version"})


def _new_run(*, directory: Path, days: int = 4) -> FakeSimulator:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "daedalus.duckdb").write_bytes(b"valid-database-for-fake-connection")
    (directory / "market_structure.yaml").write_text(
        yaml.safe_dump({"days": days, "sim_time": 3, "start_date": "2026-12-01"})
    )
    return FakeSimulator(output_dir=directory, days=days)


def _pointer(directory: Path) -> dict:
    return json.loads((directory / "checkpoints" / "checkpoint_latest.json").read_text())


def test_terminal_eod_is_checkpointed_before_reports(tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    assert checkpoint.run_days(simulator=sim)
    assert _pointer(tmp_path / "run") == {
        "checkpoint": "day_0004",
        "next_day": 4,
        "status": "complete",
    }
    assert sim.repository.connection.checkpointed
    assert sim.repository.connection.closed
    assert (tmp_path / "run" / "agents_multimarket" / "agent.png").read_text() == "through 4"
    state = tmp_path / "run" / "checkpoints" / "day_0004"
    assert (state / "state.pickle").exists()
    assert (state / "manifest.json").exists()
    assert (state / "daedalus.duckdb").read_bytes() == b"valid-database-for-fake-connection"
    with pytest.raises(checkpoint.CheckpointError, match="already complete"):
        checkpoint.load_checkpoint(run_dir=tmp_path / "run")


def test_pause_resume_matches_uninterrupted_trading(tmp_path: Path, fake_io: None) -> None:
    random.seed(554433)
    np.random.seed(123456)
    id_generator.restore_next_id(100)
    uninterrupted = _new_run(directory=tmp_path / "straight")
    assert checkpoint.run_days(simulator=uninterrupted)
    expected = uninterrupted.observed

    random.seed(554433)
    np.random.seed(123456)
    id_generator.restore_next_id(100)
    paused = _new_run(directory=tmp_path / "portable")
    assert not checkpoint.run_days(simulator=paused, stop_after_day=2)
    assert _pointer(tmp_path / "portable") == {
        "checkpoint": "day_0002",
        "next_day": 2,
        "status": "paused",
    }
    assert not (tmp_path / "portable" / "agents_multimarket").exists()

    relocated = tmp_path / "another_machine" / "run_123"
    relocated.parent.mkdir()
    (tmp_path / "portable").rename(relocated)
    random.seed(8)
    np.random.seed(8)
    resumed, next_day = checkpoint.load_checkpoint(run_dir=relocated)
    assert next_day == 2
    assert resumed.agents[2].markets[1] is resumed.markets[1]
    assert checkpoint.run_days(simulator=resumed, start_day=next_day)
    assert resumed.observed == expected
    assert _pointer(relocated)["status"] == "complete"
    assert (relocated / "agents_multimarket" / "agent.png").read_text() == "through 4"


def test_extension_preserves_original_reports_and_rng(tmp_path: Path, fake_io: None) -> None:
    random.seed(111)
    np.random.seed(222)
    id_generator.restore_next_id(100)
    straight = _new_run(directory=tmp_path / "straight", days=5)
    assert checkpoint.run_days(simulator=straight)
    expected = straight.observed

    random.seed(111)
    np.random.seed(222)
    id_generator.restore_next_id(100)
    original_dir = tmp_path / "original"
    sim = _new_run(directory=original_dir, days=3)
    assert checkpoint.run_days(simulator=sim)
    old_png = (original_dir / "agents_multimarket" / "agent.png").read_bytes()
    old_db = (original_dir / "daedalus.duckdb").read_bytes()
    original_pointer = _pointer(original_dir)

    stage = checkpoint.extend_run(run_dir=original_dir, additional_days=2)
    assert stage == original_dir / "extensions" / "through_day_0005"
    assert _pointer(stage) == {"checkpoint": "day_0005", "next_day": 5, "status": "complete"}
    assert (original_dir / "agents_multimarket" / "agent.png").read_bytes() == old_png
    assert (original_dir / "daedalus.duckdb").read_bytes() == old_db
    assert _pointer(original_dir) == original_pointer
    assert (stage / "agents_multimarket" / "agent.png").read_text() == "through 5"
    # The second segment continues the same PRNG stream and agent object graph.
    # The EoD checkpoint contains complete history through day five.
    import pickle

    with (stage / "checkpoints" / "day_0005" / "state.pickle").open("rb") as file:
        stored = pickle.load(file)["simulator"]
    assert stored.observed == expected


def test_report_only_can_use_paused_checkpoint_without_resuming(
    tmp_path: Path, fake_io: None
) -> None:
    root = tmp_path / "paused"
    sim = _new_run(directory=root)
    assert not checkpoint.run_days(simulator=sim, stop_after_day=2)
    source_pointer = _pointer(root)
    reports = checkpoint.report_from_checkpoint(run_dir=root, agent_only=True)
    assert reports == root / "reports" / "rebuild_0001"
    assert (reports / "agents_multimarket" / "agent.png").read_text() == "through 2"
    assert _pointer(root) == source_pointer
    assert _pointer(reports)["status"] == "paused"
    assert (reports / "report_snapshot.json").exists()
    with pytest.raises(checkpoint.CheckpointError, match="cannot be resumed"):
        checkpoint.resume_run(run_dir=reports)
    reports2 = checkpoint.report_from_checkpoint(run_dir=root, agent_only=True)
    assert reports2 == root / "reports" / "rebuild_0002"
    assert not (root / "agents_multimarket").exists()


def test_changed_database_rejected_unless_recovery_explicit(tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    assert not checkpoint.run_days(simulator=sim, stop_after_day=1)
    db = tmp_path / "run" / "daedalus.duckdb"
    db.write_bytes(b"modified-database")
    with pytest.raises(checkpoint.CheckpointError, match="has changed"):
        checkpoint.load_checkpoint(run_dir=tmp_path / "run")
    restored, next_day = checkpoint.load_checkpoint(run_dir=tmp_path / "run", recover=True)
    assert next_day == 1
    assert restored.markets[1].current_day == 1
    assert db.read_bytes() == b"valid-database-for-fake-connection"


def test_corrupt_state_rejected_before_unpickling(tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    assert not checkpoint.run_days(simulator=sim, stop_after_day=1)
    state = tmp_path / "run" / "checkpoints" / "day_0001" / "state.pickle"
    state.write_bytes(b"corrupt")
    with pytest.raises(checkpoint.CheckpointError, match="checksum mismatch"):
        checkpoint.load_checkpoint(run_dir=tmp_path / "run")


def test_legacy_nonterminal_checkpoint_cannot_be_extended(tmp_path: Path, fake_io: None) -> None:
    run = tmp_path / "run"
    sim = _new_run(directory=run)
    assert not checkpoint.run_days(simulator=sim, stop_after_day=2)
    latest = _pointer(run)
    latest["status"] = "complete"
    (run / "checkpoints" / "checkpoint_latest.json").write_text(json.dumps(latest))
    with pytest.raises(checkpoint.CheckpointError, match="terminal-EoD"):
        checkpoint.extend_run(run_dir=run, additional_days=2)
    assert not (run / "extensions").exists()


def test_stop_requires_complete_eod(tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    with pytest.raises(checkpoint.CheckpointError, match="not closed"):
        checkpoint.save_checkpoint(simulator=sim, next_day=1)
    with pytest.raises(ValueError, match="stop-after-day"):
        checkpoint.run_days(simulator=sim, stop_after_day=0)


def test_portable_input_is_saved_inside_run_directory(tmp_path: Path) -> None:
    inputs = tmp_path / "input" / "market_data"
    inputs.mkdir(parents=True)
    (inputs / "historical.csv").write_text("symbol,date,close\nA,2026-11-20,10\n")
    run_dir = tmp_path / "output" / "run_x"
    run_dir.mkdir(parents=True)
    config = {
        "days": 10,
        "historical_prices": {
            "enabled": True,
            "path": "market_data/historical.csv",
            "cutoff_date": "2026-11-20",
        },
    }
    checkpoint.prepare_run_inputs(config=config, input_dir=tmp_path / "input", run_dir=run_dir)
    assert (run_dir / "inputs" / "historical_ohlcv.csv").read_text() == (
        inputs / "historical.csv"
    ).read_text()
    saved = yaml.safe_load((run_dir / "market_structure.yaml").read_text())
    assert saved["historical_prices"]["path"] == "inputs/historical_ohlcv.csv"
    assert config["historical_prices"]["path"] == "market_data/historical.csv"


def test_serialization_preflight_restores_live_references(tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    agent = sim.agents[2]
    market = sim.markets[1]
    agent_logger = agent.logger
    market_logger = market.logger
    market_book = market.order_book
    checkpoint.validate_checkpoint_serializable(simulator=sim)
    assert agent.repository is not None
    assert sim.repository is not None
    assert agent.logger is agent_logger
    assert market.logger is market_logger
    assert market.order_book is market_book
    assert market.event_queue is not None
    assert market.output_dir == tmp_path / "run"


def test_failed_extension_can_resume_without_replaying_original_days(
    tmp_path: Path, fake_io: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "run"
    sim = _new_run(directory=original, days=3)
    assert checkpoint.run_days(simulator=sim)
    original_png = (original / "agents_multimarket" / "agent.png").read_bytes()
    run_days = checkpoint.run_days

    def interrupt(*, simulator, start_day, stop_after_day=None):
        assert start_day == 3
        assert simulator.days == 5
        assert _pointer(Path(simulator.output_dir))["status"] == "paused"
        raise RuntimeError("power outage before first extended SOD")

    monkeypatch.setattr(checkpoint, "run_days", interrupt)
    with pytest.raises(RuntimeError, match="power outage"):
        checkpoint.extend_run(run_dir=original, additional_days=2)
    monkeypatch.setattr(checkpoint, "run_days", run_days)
    stage = original / "extensions" / "through_day_0005"
    assert _pointer(stage) == {"checkpoint": "day_0003", "next_day": 3, "status": "paused"}
    assert checkpoint.resume_run(run_dir=stage)
    assert _pointer(stage)["status"] == "complete"
    assert (original / "agents_multimarket" / "agent.png").read_bytes() == original_png


def test_repeated_extensions_append_new_stages_without_overwrite(
    tmp_path: Path, fake_io: None
) -> None:
    root = tmp_path / "root"
    assert checkpoint.run_days(simulator=_new_run(directory=root, days=2))
    first = checkpoint.extend_run(run_dir=root, additional_days=1)
    assert first.name == "through_day_0003"
    first_report = (first / "agents_multimarket" / "agent.png").read_bytes()
    second = checkpoint.extend_run(run_dir=root, additional_days=2)
    assert second.name == "through_day_0005"
    assert (first / "agents_multimarket" / "agent.png").read_bytes() == first_report
    assert (second / "agents_multimarket" / "agent.png").read_text() == "through 5"
    assert (root / "agents_multimarket" / "agent.png").read_text() == "through 2"


def test_calendar_extension_preserves_original_sessions(tmp_path: Path, fake_io: None) -> None:
    from datetime import date

    root = tmp_path / "calendar_run"
    sim = _new_run(directory=root, days=3)
    original_dates = [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)]
    sim.simulation_dates = original_dates
    for market in sim.markets.values():
        market.simulation_dates = original_dates
    assert checkpoint.run_days(simulator=sim)
    stage = checkpoint.extend_run(run_dir=root, additional_days=2)
    import pickle

    with (stage / "checkpoints" / "day_0005" / "state.pickle").open("rb") as file:
        restored = pickle.load(file)["simulator"]
    assert restored.simulation_dates == original_dates + [date(2026, 12, 4), date(2026, 12, 7)]
    assert restored.markets[1].simulation_dates == restored.simulation_dates
