"""Real spawned strategies, account isolation, and deterministic output."""

from collections import Counter
from datetime import date
from pathlib import Path

import cloudpickle
import pandas as pd
import pytest

from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.simulator.checkpoint import _serialize_state
from marketsim.simulator.decision_replica import DecisionReplica
from marketsim.simulator.simulator import Simulator


def mixed_simulator(*, output_dir: Path) -> Simulator:
    days = [date(2026, 1, 5), date(2026, 1, 6)]
    history = {}
    for symbol, base in (("A", 100), ("B", 120), ("I", 110)):
        closes = [base * (1 + i * (0.001 if symbol == "A" else 0.0003)) for i in range(20)]
        history[symbol] = pd.DataFrame(
            {
                "open": closes,
                "high": [x * 1.02 for x in closes],
                "low": [x * 0.98 for x in closes],
                "close": closes,
                "volume": [10000] * len(closes),
            },
            index=pd.bdate_range(end="2026-01-02", periods=len(closes), name="date"),
        )
    stock_group = {
        "regime": {"agent_class": "RegimeTraderAgent", "number": 2, "config": {"lam": 1.0}},
        "buy": {
            "agent_class": "WashTradingAgent",
            "number": 1,
            "config": {
                "lam": 1.0,
                "pool_id": 1,
                "manipulation_side": "BUY",
                "manipulation_period_start": 1,
                "manipulation_period_end": 5,
            },
        },
        "sell": {
            "agent_class": "WashTradingAgent",
            "number": 1,
            "config": {
                "lam": 1.0,
                "pool_id": 1,
                "manipulation_side": "SELL",
                "manipulation_period_start": 1,
                "manipulation_period_end": 5,
            },
        },
    }
    markets = {
        "A": {
            "name": "A",
            "short_name": "A",
            "symbol": "A",
            "reference_price": 100,
            "market_type": "continuous",
            "agent_groups": stock_group,
            "agent_dependencies": [
                {"type": "wash_trading_pool", "buy_pool": "buy", "sell_pool": "sell"}
            ],
        },
        "B": {
            "name": "B",
            "short_name": "B",
            "symbol": "B",
            "reference_price": 120,
            "market_type": "continuous",
        },
        "I": {
            "instrument_class": "index",
            "name": "I",
            "short_name": "I",
            "symbol": "I",
            "components": [{"security": "A", "weight": 0.5}, {"security": "B", "weight": 0.5}],
        },
        "F": {
            "instrument_class": "future",
            "name": "F",
            "short_name": "F",
            "underlying": "I",
            "expiration": 0,
            "multiplier": 20,
            "margin_rate": 0.1,
        },
        "F2": {
            "instrument_class": "future",
            "name": "F2",
            "short_name": "F2",
            "underlying": "I",
            "expiration": 5,
            "multiplier": 20,
            "margin_rate": 0.1,
        },
        "O": {
            "instrument_class": "option",
            "name": "O",
            "short_name": "O",
            "market_type": "continuous",
            "derivatives_config": {
                "underlying": "I",
                "option_type": "European",
                "expiration": 0,
                "strike": 100,
                "option_side": "CALL",
                "multiplier": 10,
                "volatility_source": "fixed",
            },
        },
        "O2": {
            "instrument_class": "option",
            "name": "O2",
            "short_name": "O2",
            "market_type": "continuous",
            "derivatives_config": {
                "underlying": "I",
                "option_type": "European",
                "expiration": 5,
                "strike": 100,
                "option_side": "PUT",
                "multiplier": 10,
                "volatility_source": "fixed",
            },
        },
    }
    agents = {
        "noise": {
            "agent_class": "NoiseAgent",
            "number": 6,
            "config": {"lam": 1.0, "mean_volume": 4, "stock_coverage_fraction": 1.0},
        },
        "mm": {
            "agent_class": "MMZOHAgent",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {"volume": 10, "rebalance_period": 2},
        },
        "option_mm": {
            "agent_class": "OptionMMZOHAgent",
            "number": 1,
            "instrument_classes": ["option"],
            "config": {"volume": 4, "rebalance_period": 2},
        },
        "arb": {"agent_class": "IndexFuturesArbitrageAgent", "number": 1},
        "momentum": {
            "agent_class": "MomentumAgent",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {"lam": 1.0, "period": 2},
        },
        "relative": {
            "agent_class": "RelativeMomentumAgent",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {
                "lookback_sessions": 4,
                "turnover_sessions": 3,
                "min_median_turnover": 0,
                "portfolio_size": 1,
                "rebalance_sessions": 1,
            },
        },
        "hbl": {
            "agent_class": "HBLAgent",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {"arrival_rate": 1.0, "q_max": 20, "L": 5},
        },
        "zi": {
            "agent_class": "ZIAgentNotInformed",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {"lam": 1.0},
        },
        "spoof": {
            "agent_class": "SpoofingAgent",
            "number": 1,
            "instrument_classes": ["stock"],
            "config": {"spoofing_times": [1], "spoofing_size": 10},
        },
        "passive": {"agent_class": "PassiveAgent", "number": 1},
    }
    for definition in (*agents.values(), *stock_group.values()):
        definition.setdefault("config", {})["initial_cash"] = {"PLN": 100000}
    return Simulator(
        sim_time=10,
        days=2,
        seed=67,
        markets=markets,
        agents=agents,
        output_dir=output_dir,
        simulation_dates=days,
        historical_ohlcv_by_symbol=history,
        lob_plot_interval=1000,
    )


def experiment(*, root: Path, workers: int, monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    sim = mixed_simulator(output_dir=root)
    try:
        # Worker construction excludes all coordinator-owned resources.
        for agent in sim.agents.values():
            replica = DecisionReplica.capture(actor=agent)
            assert not {"repository", "markets", "market_knowledge", "portfolio", "logger"} & (
                replica.configuration.keys() | replica.state.keys() | replica.feedback.keys()
            )
        for market in sim.markets.values():
            assert all(type(member) is RegisteredParticipant for member in market.agents.values())
        pids = ()
        executor = None
        for day in range(2):
            sim.sod(day=day)
            for tick in range(10):
                sim.step()
                if workers > 1 and tick == 0:
                    current = sim._agent_decision_executor
                    if day == 0:
                        executor = current
                        pids = current.worker_pids
                        assert len(pids) == workers
                    else:
                        assert current is executor
                        assert current.worker_pids == pids
                for identity, agent in sim.agents.items():
                    assert agent.order_ids is sim.id_generator.root_ids_for(identity)
            sim.eod(day=day)
            if day == 0 and workers > 1:
                assert sim._agent_decision_executor is executor
                assert executor.worker_pids == pids
                # A real idle executor contains live processes and pipes.
                # A periodic checkpoint must exclude it without stopping it.
                state = cloudpickle.loads(_serialize_state(sim, next_day=1))
                assert state["simulator"]._agent_decision_executor is None
                assert sim._agent_decision_executor is executor
                assert executor.worker_pids == pids
            if day == 1:
                assert sim._agent_decision_executor is None
                if workers > 1:
                    assert executor.worker_pids == ()
            if workers > 1:
                rows = {row["stage"]: row for row in sim._phase_timings.rows()}
                assert ("decision.worker_startup" in rows) == (day == 0)
                assert rows["decision.session_refresh"]["calls"] == 1
                assert rows["decision.worker_session_refresh"]["calls"] == workers
        connection = sim.repository.connection
        tables = tuple(row[0] for row in connection.execute("show tables").fetchall())
        data = {
            table: Counter(map(repr, connection.execute(f'SELECT * FROM "{table}"').fetchall()))
            for table in tables
        }
        assert data["market_executions"]
        state = {
            identity: (
                agent.order_ids.snapshot(),
                agent.rng_streams.snapshot(),
                getattr(agent, "_last_rebalance_day", None),
                getattr(agent, "blocked_quote_calls_by_asset", None),
            )
            for identity, agent in sim.agents.items()
        }
        return data, state, (root / "accounting_reconciliation.csv").read_bytes()
    finally:
        sim._close_agent_decisions()
        sim.repository.connection.close()


def test_spawn_all_builtin_strategies_match_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    sequential = experiment(root=tmp_path / "serial", workers=1, monkeypatch=monkeypatch)
    parallel = experiment(root=tmp_path / "spawn", workers=4, monkeypatch=monkeypatch)
    assert parallel == sequential


def test_failed_sod_closes_idle_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    sim = mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        for _ in range(sim.sim_time):
            sim.step()
        sim.eod(day=0)
        executor = sim._agent_decision_executor
        assert len(executor.worker_pids) == 2

        def fail() -> None:
            raise RuntimeError("SoD failed")

        monkeypatch.setattr(next(iter(sim.agents.values())), "sod", fail)
        with pytest.raises(RuntimeError, match="SoD failed"):
            sim.sod(day=1)
        assert sim._session_state == "failed"
        assert sim._agent_decision_executor is None
        assert executor.worker_pids == ()
    finally:
        sim._close_agent_decisions()
        sim.repository.connection.close()


def test_worker_exit_between_sessions_aborts_next_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    sim = mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        for _ in range(sim.sim_time):
            sim.step()
        sim.eod(day=0)
        executor = sim._agent_decision_executor
        process = executor._processes[0]
        process.terminate()
        process.join(timeout=5)
        assert not process.is_alive()

        sim.sod(day=1)
        with pytest.raises(RuntimeError, match="Decision worker exited"):
            sim.step()
        assert sim.current_time == 0
        assert sim._session_state == "failed"
        assert sim._agent_decision_executor is None
        assert executor.worker_pids == ()
        assert all(
            not market._submitted_order_records
            for market in sim.markets.values()
            if market.status == "active"
        )
    finally:
        sim._close_agent_decisions()
        sim.repository.connection.close()
