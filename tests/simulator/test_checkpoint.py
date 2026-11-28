"""Checkpoint contract tests: EoD-only, deterministic RNG, relocation and rollback."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
        self.output_dir = directory
        self.status = "active"
        self.eod_status = "closed"
        self.current_day = 0
        self.order_book = object()
        self.event_queue = object()
        self.repository = FakeRepo(output_dir=directory)
        self.logger = object()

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
        self.output_dir = directory
        self.repository = FakeRepo(output_dir=directory)
        self.logger = object()
        self.markets = {market.asset_id: market}
        self.abandoned_markets: dict = {}
        self.current_day = 0
        self.eod_status = "closed"

    def sod(self) -> None:
        assert self.eod_status == "closed"
        self.eod_status = "open"

    def eod(self) -> None:
        assert self.eod_status == "open"
        self.eod_status = "closed"
        self.current_day += 1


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

    def end_sim(self) -> None:
        self.finished = True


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


def _new_run(*, directory: Path) -> FakeSimulator:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "daedalus.duckdb").write_bytes(b"valid-database-for-fake-connection")
    return FakeSimulator(output_dir=directory)


def test_planned_pause_then_continue_matches_uninterrupted_run(
    *, tmp_path: Path, fake_io: None
) -> None:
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
    assert paused.markets[1].current_day == 2
    assert paused.agents[2].current_day == 2
    latest = json.loads(
        (tmp_path / "portable" / "checkpoints" / "checkpoint_latest.json").read_text()
    )
    assert latest == {"checkpoint": "day_0002", "next_day": 2, "status": "paused"}
    assert paused.repository.connection.checkpointed
    assert paused.repository.connection.closed
    assert (tmp_path / "portable" / "checkpoints" / "day_0002" / "daedalus.duckdb").exists()

    # Simulate another machine by moving the entire run directory.
    portable = tmp_path / "portable"
    relocated = tmp_path / "another_machine" / "run_123"
    relocated.parent.mkdir()
    portable.rename(relocated)
    random.seed(8)
    np.random.seed(8)
    resumed, next_day = checkpoint.load_checkpoint(run_dir=relocated)
    assert next_day == 2
    assert resumed.output_dir == relocated
    assert resumed.agents[2].markets[1] is resumed.markets[1]
    assert checkpoint.run_days(simulator=resumed, start_day=next_day)
    assert resumed.finished
    assert resumed.observed == expected

    # A completed run cannot be resumed a second time.
    checkpoint.mark_complete(run_dir=relocated)
    with pytest.raises(checkpoint.CheckpointError, match="already complete"):
        checkpoint.load_checkpoint(run_dir=relocated)
    assert len(expected) == 12


def test_changed_db_is_rejected_unless_recovery_is_explicit(
    *, tmp_path: Path, fake_io: None
) -> None:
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


def test_corrupt_state_is_rejected_before_unpickling(*, tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    assert not checkpoint.run_days(simulator=sim, stop_after_day=1)
    state = tmp_path / "run" / "checkpoints" / "day_0001" / "state.pickle"
    state.write_bytes(b"corrupt")
    with pytest.raises(checkpoint.CheckpointError, match="checksum mismatch"):
        checkpoint.load_checkpoint(run_dir=tmp_path / "run")


def test_stop_is_only_allowed_at_a_complete_eod(*, tmp_path: Path, fake_io: None) -> None:
    sim = _new_run(directory=tmp_path / "run")
    with pytest.raises(checkpoint.CheckpointError, match="not closed"):
        checkpoint.save_checkpoint(simulator=sim, next_day=1)
    with pytest.raises(ValueError, match="stop-after-day"):
        checkpoint.run_days(simulator=sim, stop_after_day=0)


def test_portable_input_is_saved_inside_run_directory(*, tmp_path: Path) -> None:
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
    import yaml

    saved = yaml.safe_load((run_dir / "market_structure.yaml").read_text())
    assert saved["historical_prices"]["path"] == "inputs/historical_ohlcv.csv"
    assert config["historical_prices"]["path"] == "market_data/historical.csv"


def test_serialization_preflight_restores_live_references(*, tmp_path: Path, fake_io: None) -> None:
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
