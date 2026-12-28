"""Real actor sinks stay isolated and are released across run boundaries."""

from __future__ import annotations

import gc
import subprocess
import sys
import weakref
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from loguru import logger

from marketsim.loggers.basic import SubjectLogger, setup_agent_logger, setup_market_logger
from marketsim.simulator import checkpoint
from marketsim.simulator.checkpoint import load_checkpoint, run_days
from marketsim.simulator.simulator import Simulator


@pytest.mark.parametrize("kind", ["agent", "market"])
def test_same_numeric_id_different_runs_and_rebind(tmp_path: Path, kind: str) -> None:
    if kind == "agent":
        subject = SimpleNamespace(agent_id=1, group="test")

        def setup(directory: Path) -> SubjectLogger:
            return setup_agent_logger(agent=subject, output_dir=directory)

        relative = Path("agent_logs/agent_1_test.log")
    else:
        subject = SimpleNamespace(asset_id=1, short_name="TEST")

        def setup(directory: Path) -> SubjectLogger:
            return setup_market_logger(market=subject, output_dir=directory)

        relative = Path("market_logs/market_1_TEST.log")
    first = setup(tmp_path / "first")
    second = setup(tmp_path / "second")
    other_messages: list[str] = []
    other = logger.add(other_messages.append, format="{message}")
    try:
        first.debug("first {}", 1)
        second.info("second")
        first.close()
        first.close()
        first.info("discarded")
        second.info("second again")
        restored = setup(tmp_path / "first")
        try:
            restored.info("restored")
        finally:
            restored.close()
        first_text = (tmp_path / "first" / relative).read_text()
        assert first_text.count("first 1") == 1
        assert first_text.count("restored") == 1
        assert "second" not in first_text and "discarded" not in first_text
        second_text = (tmp_path / "second" / relative).read_text()
        assert second_text.count("second") == 2
        assert "first" not in second_text and "restored" not in second_text
        assert any("second again" in message for message in other_messages)
    finally:
        first.close()
        second.close()
        logger.remove(other)


def test_standalone_logger_releases_handler_without_referencing_actor(tmp_path: Path) -> None:
    gc.collect()
    SubjectLogger.release_retired()
    with patch.object(logger, "remove", wraps=logger.remove) as remove:
        owned = setup_agent_logger(
            agent=SimpleNamespace(agent_id=1, group="test"), output_dir=tmp_path
        )
        reference = weakref.ref(owned)
        del owned
        gc.collect()
        assert reference() is None
        remove.assert_not_called()
        SubjectLogger.release_retired()
        remove.assert_called_once()


def test_gc_during_loguru_add_does_not_deadlock(tmp_path: Path) -> None:
    # A separate process makes the regression fail cleanly rather than
    # hanging the entire test suite. Force collection *inside* the actual
    # Loguru add() critical section, not just before or after logger creation.
    script = dedent(
        """
        import faulthandler
        import gc
        import sys
        import weakref
        from pathlib import Path
        from unittest.mock import patch

        from loguru import logger
        from loguru._logger import ExceptionFormatter

        from marketsim.loggers.basic import SubjectLogger

        faulthandler.dump_traceback_later(10, exit=True)
        gc.disable()
        root = Path(sys.argv[1])
        first = SubjectLogger(path=root / "first.log", subject="market_id", subject_id=1)
        first_handler = next(iter(logger._core.handlers))
        reference = weakref.ref(first)
        cycle = [first]
        cycle.append(cycle)
        del first, cycle

        def collect(*args, **kwargs):
            gc.collect()
            assert reference() is None
            return ExceptionFormatter(*args, **kwargs)

        with patch("loguru._logger.ExceptionFormatter", side_effect=collect):
            second = SubjectLogger(path=root / "second.log", subject="market_id", subject_id=2)

        # The abandoned sink can still be registered: GC only enqueues it.
        assert first_handler in logger._core.handlers
        second.info("second")
        second.close()
        assert not logger._core.handlers
        assert (root / "second.log").read_text().count("second") == 1
        assert "second" not in (root / "first.log").read_text()
        gc.enable()
        faulthandler.cancel_dump_traceback_later()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_new_actor_drains_abandoned_sinks(tmp_path: Path) -> None:
    gc.collect()
    SubjectLogger.release_retired()
    first = SubjectLogger(path=tmp_path / "first.log", subject="market_id", subject_id=1)
    reference = weakref.ref(first)
    with patch.object(logger, "remove", wraps=logger.remove) as remove:
        del first
        gc.collect()
        assert reference() is None
        remove.assert_not_called()
        second = SubjectLogger(path=tmp_path / "second.log", subject="market_id", subject_id=2)
        try:
            remove.assert_called_once()
            assert second.has_open_sink
        finally:
            second.close()


def test_no_file_logger_cannot_write_to_another_run(tmp_path: Path) -> None:
    subject = SimpleNamespace(agent_id=1, group="test")
    owned = setup_agent_logger(agent=subject, output_dir=tmp_path)
    transient = setup_agent_logger(agent=subject)
    try:
        transient.info("not a file log")
        owned.info("only this run")
        assert "not a file log" not in (tmp_path / "agent_logs/agent_1_test.log").read_text()
    finally:
        transient.close()
        owned.close()


def _simulator(*, directory: Path) -> Simulator:
    settings = {
        "seed": 67,
        "sim_time": 2,
        "days": 3,
        "lob_plot_interval": 1000,
        "markets": {
            "A": {
                "name": "A",
                "symbol": "A",
                "reference_price": 100,
                "market_type": "continuous",
            },
        },
        "agents": {
            "noise": {
                "agent_class": "NoiseAgent",
                "number": 3,
                "markets": "ALL",
                "config": {
                    "lam": 1.0,
                    "mean_volume": 3.0,
                    "stock_coverage_fraction": 1.0,
                    "mean_spread": 0.0,
                    "initial_cash": {"PLN": 100000},
                },
            }
        },
    }
    directory.mkdir()
    (directory / "market_structure.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return Simulator(output_dir=directory, **settings)


def _assert_closed(*, sim: Simulator) -> None:
    for actor in (*sim.agents.values(), *sim.markets.values()):
        owned = actor.logger
        assert isinstance(owned, SubjectLogger)
        assert not owned.has_open_sink


def test_checkpoint_pause_rebind_and_periodic_checkpoint_do_not_duplicate_sinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_CHECKPOINT_EVERY", "1")
    sim = _simulator(directory=tmp_path / "run")
    try:
        agent = next(iter(sim.agents.values()))
        agent.logger.info("before pause")
        assert not run_days(simulator=sim, stop_after_day=1)
        _assert_closed(sim=sim)
        restored, next_day = load_checkpoint(run_dir=tmp_path / "run")
        try:
            restored_agent = restored.agents[agent.agent_id]
            restored_agent.logger.info("after resume")
            agent.logger.info("stale instance")
            assert not run_days(simulator=restored, start_day=next_day, stop_after_day=2)
            _assert_closed(sim=restored)
            log = tmp_path / "run" / "agent_logs" / f"agent_{agent.agent_id}_{agent.group}.log"
            text = log.read_text()
            assert text.count("before pause") == text.count("after resume") == 1
            assert "stale instance" not in text
        finally:
            restored.close_loggers()
            restored.repository.connection.close()
    finally:
        sim.close_loggers()
        sim.repository.connection.close()


def test_run_days_failure_cleans_sinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _simulator(directory=tmp_path / "failed")
    try:

        def fail(*, day: int) -> None:
            raise RuntimeError("session failure")

        monkeypatch.setattr(sim, "sod", fail)
        with pytest.raises(RuntimeError, match="session failure"):
            run_days(simulator=sim)
        _assert_closed(sim=sim)
    finally:
        sim.close_loggers()
        sim.repository.connection.close()


def test_periodic_checkpoint_preserves_live_logger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_CHECKPOINT_EVERY", "1")
    sim = _simulator(directory=tmp_path / "periodic")
    from_markets = [market.logger for market in sim.markets.values()]
    from_agents = [agent.logger for agent in sim.agents.values()]

    original = checkpoint._reopen_periodic_repository
    calls: list[int] = []

    def reopen(simulator: Simulator) -> None:
        original(simulator)
        assert [market.logger for market in simulator.markets.values()] == from_markets
        assert [agent.logger for agent in simulator.agents.values()] == from_agents
        assert all(owned.has_open_sink for owned in (*from_markets, *from_agents))
        calls.append(simulator.day)

    monkeypatch.setattr(checkpoint, "_reopen_periodic_repository", reopen)
    try:
        # The first day is periodic, the second is a terminal pause.
        assert not run_days(simulator=sim, stop_after_day=2)
        assert len(calls) == 1
        _assert_closed(sim=sim)
    finally:
        sim.close_loggers()
        sim.repository.connection.close()


def test_rejected_checkpoint_restore_releases_all_new_sinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    sim = _simulator(directory=tmp_path / "reject")
    try:
        assert not run_days(simulator=sim, stop_after_day=1)

        def reject(*args: object, **kwargs: object) -> None:
            raise RuntimeError("rejected restored state")

        monkeypatch.setattr(checkpoint, "_check_eod", reject)
        with (
            patch.object(logger, "add", wraps=logger.add) as add,
            patch.object(logger, "remove", wraps=logger.remove) as remove,
        ):
            with pytest.raises(RuntimeError, match="rejected restored state"):
                load_checkpoint(run_dir=tmp_path / "reject")
            assert add.call_count == len(sim.agents) + len(sim.markets)
            assert remove.call_count == add.call_count
    finally:
        sim.close_loggers()
        sim.repository.connection.close()


@pytest.mark.parametrize("fail_summary", [False, True])
def test_direct_run_keeps_sinks_until_summary_and_cleans_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_summary: bool
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")
    sim = _simulator(directory=tmp_path / "direct")
    sim.days = 1

    def summarize() -> None:
        assert all(
            actor.logger.has_open_sink for actor in (*sim.agents.values(), *sim.markets.values())
        )
        if fail_summary:
            raise RuntimeError("summary failure")

    monkeypatch.setattr(sim, "end_sim", summarize)
    try:
        if fail_summary:
            with pytest.raises(RuntimeError, match="summary failure"):
                sim.run()
        else:
            sim.run()
        _assert_closed(sim=sim)
    finally:
        sim.close_loggers()
        sim.repository.connection.close()
