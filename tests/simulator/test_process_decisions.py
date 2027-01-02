"""Real spawned strategies, account isolation, and deterministic output."""

import json
from collections import Counter
from dataclasses import replace
from datetime import date
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import cloudpickle
import pandas as pd
import pytest

from marketsim.market.execution.matching import PythonMatchingBackend
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.simulator.checkpoint import _serialize_state, load_checkpoint, save_checkpoint
from marketsim.simulator.decision_backend import SerialDecisionBackend
from marketsim.simulator.decision_executor import ProcessDecisionBackend
from marketsim.simulator.decision_replica import DecisionReplica
from marketsim.simulator.decision_workload import DecisionWorkloadPlanner, DecisionWorkloadSchedule
from marketsim.simulator.market_backend import SerialMarketExecutionBackend
from marketsim.simulator.market_executor import ProcessMarketExecutionBackend
from marketsim.simulator.shared_public_frame import SharedPublicFrame, SharedPublicFrameWriter
from marketsim.simulator.simulator import Simulator
from tests.reference_snapshot import ReferenceSnapshot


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


def experiment(
    *,
    root: Path,
    workers: int,
    monkeypatch: pytest.MonkeyPatch,
    profile: bool = True,
    backend: str = "auto",
    public_transport: str = "auto",
    force_rebalance: bool = False,
    market_workers: int = 1,
    market_backend: str = "auto",
    resume_market_workers: int | None = None,
    native_profile_by_day: tuple[tuple[int, str], ...] | None = None,
) -> tuple:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", backend)
    monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", public_transport)
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
    spawned = backend == "process" or (backend == "auto" and workers > 1)
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", market_backend)
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(market_workers))
    market_spawned = market_backend == "process" or (
        market_backend == "auto" and market_workers > 1
    )
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", str(profile).lower())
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
        market_executor = None
        market_pids = ()
        schedules: dict[int, DecisionWorkloadSchedule] = {}
        next_schedule: DecisionWorkloadSchedule | None = None
        for day in range(2):
            if native_profile_by_day is not None:
                every, scopes = native_profile_by_day[day]
                monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE_EVERY", str(every))
                monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE_SCOPES", scopes)
            sim.sod(day=day)
            for tick in range(10):
                sim.step()
                if tick == 0 and not market_spawned:
                    assert isinstance(sim._market_execution_executor, SerialMarketExecutionBackend)
                    assert sim._market_execution_executor.worker_pids == ()
                if market_spawned and tick == 0:
                    current_market = sim._market_execution_executor
                    assert isinstance(current_market, ProcessMarketExecutionBackend)
                    if day == 0 or resume_market_workers is not None:
                        market_executor = current_market
                        market_pids = current_market.worker_pids
                        expected_count = market_workers if day == 0 else resume_market_workers
                        assert len(market_pids) == min(
                            expected_count,
                            sum(
                                m.is_tradable and m.status == "active" for m in sim.markets.values()
                            ),
                        )
                    else:
                        assert current_market is market_executor
                        assert current_market.worker_pids == market_pids
                    assert {identity for shard in current_market._shards for identity in shard} == {
                        m.asset_id
                        for m in sim.markets.values()
                        if m.status == "active" and m.is_tradable
                    }
                if tick == 0 and not spawned:
                    assert isinstance(sim._agent_decision_executor, SerialDecisionBackend)
                    assert sim._agent_decision_executor.worker_pids == ()
                if spawned and tick == 0:
                    current = sim._agent_decision_executor
                    assert isinstance(current, ProcessDecisionBackend)
                    if day == 0:
                        executor = current
                        pids = current.worker_pids
                        assert len(pids) == workers
                    else:
                        assert current is executor
                        assert current.worker_pids == pids
                        assert current._schedule == next_schedule
                    schedules[day] = current._schedule
                    assert set(
                        identity for shard in current._schedule.shards for identity in shard
                    ) == set(sim.agents)
                    if day == 1 and force_rebalance:
                        assert current._schedule.shards != schedules[0].shards
                if spawned:
                    # Ownership cannot change halfway through a trading session.
                    assert (
                        sim._agent_decision_executor is None
                        or sim._agent_decision_executor._schedule == schedules[day]
                    )
                for identity, agent in sim.agents.items():
                    assert agent.order_ids is sim.id_generator.root_ids_for(identity)
            sim.eod(day=day)
            if day == 0 and spawned:
                assert sim._agent_decision_executor is executor
                assert executor.worker_pids == pids
                assert set(executor._work_totals) == set(sim.agents)
                assert all(cost > 0 for cost in executor._work_totals.values())
                if force_rebalance:
                    # Force a predictable change in measured cost independently
                    # of host timing.
                    first, second = max(schedules[0].shards, key=len)[:2]
                    executor._work_totals = {
                        identity: 10000 if identity in (first, second) else 1
                        for identity in sim.agents
                    }
                next_schedule = DecisionWorkloadPlanner.plan(
                    costs=executor._work_totals, workers=workers, previous=schedules[day]
                )
                # A real idle executor contains live processes and pipes.
                # A periodic checkpoint must exclude it without stopping it.
                state = cloudpickle.loads(_serialize_state(sim, next_day=1))
                assert state["simulator"]._agent_decision_executor is None
                assert state["simulator"]._phase_timings is None
                assert sim._phase_timings is not None
                assert sim._agent_decision_executor is executor
                assert executor.worker_pids == pids
            if day == 0 and market_spawned:
                checkpoint = cloudpickle.loads(_serialize_state(sim, next_day=1))
                assert checkpoint["simulator"]._market_execution_executor is None
                assert sim._market_execution_executor is market_executor
                assert market_executor.worker_pids == market_pids
                if resume_market_workers is not None:
                    save_checkpoint(simulator=sim, next_day=1)
                    sim._close_workers()
                    sim.close_loggers()
                    assert market_executor.worker_pids == ()
                    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(resume_market_workers))
                    sim, next_day = load_checkpoint(run_dir=root)
                    assert next_day == 1
                    assert sim._market_execution_executor is None
            if day == 1:
                if market_spawned:
                    assert sim._market_execution_executor is None
                    assert market_executor.worker_pids == ()
                assert sim._agent_decision_executor is None
                if spawned:
                    assert executor.worker_pids == ()
            if spawned and profile:
                rows = {row["stage"]: row for row in sim._phase_timings.rows()}
                assert ("decision.worker_startup" in rows) == (day == 0)
                assert rows["decision.worker_balance"]["calls"] == 1
                assert rows["decision.worker_workload_update"]["calls"] == sim.sim_time
                assert rows["decision.session_refresh"]["calls"] == 1
                assert rows["decision.worker_session_refresh"]["calls"] == workers
        worker_path = root / "worker_timings.csv"
        tick_path = root / "worker_tick_timings.csv"
        if spawned and profile:
            daily = pd.read_csv(worker_path)
            ticks = pd.read_csv(tick_path)
            phase = pd.read_csv(root / "phase_timings.csv")
            ipc = pd.read_csv(root / "decision_ipc_timings.csv")
            mode = (
                "shared"
                if public_transport == "shared" or (public_transport == "auto" and workers > 1)
                else "pipe"
            )
            assert ipc.transport.eq(mode).all()
            assert ipc.barriers.eq(sim.sim_time).all()
            assert ipc.requests.eq(sim.sim_time * workers).all()
            assert (
                ipc.request_bytes == ipc.day.map(ticks.groupby("day").request_bytes.sum())
            ).all()
            assert ipc.public_payload_bytes.gt(0).all()
            repeated = ipc.public_payload_bytes * workers
            assert ipc.pipe_public_payload_bytes.eq(repeated if mode == "pipe" else 0).all()
            assert ipc.avoided_pipe_public_payload_bytes.eq(
                repeated if mode == "shared" else 0
            ).all()
            assert ipc.shared_public_payload_bytes.eq(
                ipc.public_payload_bytes if mode == "shared" else 0
            ).all()
            assert ipc.shared_capacity_peak_bytes.gt(0).eq(mode == "shared").all()
            assert len(ticks) == 2 * sim.sim_time * workers
            assert not ticks.duplicated(["day", "tick", "worker_id"]).any()
            assert set(ticks["pid"]) == set(pids)
            assert ticks.groupby("worker_id").pid.nunique().eq(1).all()
            assert ticks.groupby(["day", "tick"]).agent_count.sum().eq(len(sim.agents)).all()
            assert ticks.groupby(["day", "tick"]).barrier_end_ms.nunique().eq(1).all()
            for row in ticks.itertuples():
                assert row.dispatch_start_ms <= row.request_send_start_ms <= row.request_send_end_ms
                assert (
                    row.request_received_ms
                    <= row.worker_compute_start_ms
                    <= row.worker_compute_end_ms
                )
                assert row.worker_compute_end_ms <= row.response_encoded_ms <= row.response_sent_ms
                assert row.receive_start_ms <= row.response_received_ms <= row.response_decoded_ms
                assert row.response_decoded_ms <= row.diagnostics_received_ms <= row.barrier_end_ms
                assert row.response_sent_ms <= row.barrier_end_ms
                assert row.request_bytes > 0 and row.response_bytes > 0
                assert row.worker_compute_ms >= row.strategy_ms >= 0
                assert row.worker_compute_cpu_ms >= row.strategy_cpu_ms >= 0
                assert row.completion_gap_ms == pytest.approx(
                    row.barrier_end_ms - row.response_sent_ms, abs=2e-6
                )
            for (day, worker_id), group in daily.groupby(["day", "worker_id"]):
                # The actual process membership is session-local, not tied to
                # registration-order striping or arrival order of the replies.
                expected = schedules[day].shards[worker_id]
                assert json.loads(group.agent_ids.iloc[0]) == {
                    str(identity): type(sim.agents[identity]).__name__ for identity in expected
                }
                assert json.loads(group.agent_classes.iloc[0]) == Counter(
                    type(sim.agents[identity]).__name__ for identity in expected
                )
                assert group.agent_count.eq(len(expected)).all()
                assert group.pid.nunique() == 1
                calls = group.set_index("stage").calls
                for identity in expected:
                    assert calls[f"decision.worker_agent.{identity}"] == sim.sim_time
                assert calls["decision.worker_compute"] == sim.sim_time
                assert calls["decision.strategy"] == sim.sim_time * len(expected)
                assert calls["decision.worker_response_encode"] == sim.sim_time
                assert calls["decision.worker_response_transport"] == sim.sim_time
                assert calls["decision.worker_session_refresh"] == 1
            for (day, _), group in ticks.groupby(["day", "tick"]):
                dispatch_offsets = group.set_index("worker_id").dispatch_start_ms
                offsets = [
                    dispatch_offsets[worker_id] for worker_id in schedules[day].dispatch_order
                ]
                assert offsets == sorted(offsets)
            by_stage = daily.groupby(["day", "stage"]).inclusive_seconds.sum()
            merged = phase.set_index(["day", "stage"]).inclusive_seconds
            for key, value in by_stage.items():
                assert merged.loc[key] == pytest.approx(value, abs=5e-9)
            # Participant timings remain coordinator-owned.
            for stage in (
                "positions",
                "cash",
                "orders_and_pending",
                "open_orders",
                "pending_commands",
                "completed_reports",
            ):
                name = f"decision.observations.participant.{stage}"
                assert name in set(phase.stage)
                assert name not in set(daily.stage)
        else:
            assert not worker_path.exists()
            assert not tick_path.exists()
            assert not (root / "decision_ipc_timings.csv").exists()
        if not profile:
            assert not (root / "phase_timings.csv").exists()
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
        market_ids = {m.asset_id: m.child_ids.snapshot() for m in sim.markets.values()}
        return data, state, (root / "accounting_reconciliation.csv").read_bytes(), market_ids
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()


@pytest.fixture(scope="module")
def mixed_serial_reference(tmp_path_factory: pytest.TempPathFactory) -> ReferenceSnapshot[tuple]:
    root = tmp_path_factory.mktemp("mixed_serial_reference")
    with pytest.MonkeyPatch.context() as settings:
        settings.setenv("RECONCILE_ACCOUNTING", "true")
        settings.setenv("DAEDALUS_PROFILE_NATIVE", "false")
        result = experiment(root=root, workers=1, monkeypatch=settings)
    assert not (root / "native_component_timings.csv").exists()
    return ReferenceSnapshot.capture(result=result)


def test_spawn_all_builtin_strategies_match_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed_serial_reference: ReferenceSnapshot[tuple],
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    sequential = mixed_serial_reference.restore()
    parallel = experiment(
        root=tmp_path / "spawn", workers=4, monkeypatch=monkeypatch, force_rebalance=True
    )
    assert parallel == sequential
    unprofiled = experiment(
        root=tmp_path / "unprofiled",
        workers=3,
        monkeypatch=monkeypatch,
        profile=False,
    )
    assert unprofiled == sequential


def test_native_component_profile_preserves_economics_and_worker_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed_serial_reference: ReferenceSnapshot[tuple],
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    reference = mixed_serial_reference.restore()
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE", "true")
    root = tmp_path / "native_profile"
    result = experiment(
        root=root,
        workers=2,
        market_workers=2,
        public_transport="shared",
        monkeypatch=monkeypatch,
    )
    assert result == reference
    rows = pd.read_csv(root / "native_component_timings.csv")
    assert set(rows.scope) == {
        "coordinator.tick",
        "coordinator.sod",
        "coordinator.eod",
        "agent_worker.decision",
        "market_worker.prepare",
        "market_worker.match",
    }
    assert set(rows.day) == {0, 1}
    assert (rows.calls > 0).all()
    assert (rows.self_cpu_seconds >= 0).all()
    assert (
        rows.loc[rows.scope == "market_worker.match", "function"]
        .eq(PythonMatchingBackend.match.__qualname__)
        .any()
    )
    assert (
        rows.loc[rows.scope == "agent_worker.decision", "function"]
        .str.contains("HBLAgent.take_action", regex=False)
        .any()
    )


def test_sampled_native_profile_preserves_economics_and_refreshes_persistent_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed_serial_reference: ReferenceSnapshot[tuple],
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    monkeypatch.setenv("DAEDALUS_PROFILE_NATIVE", "true")
    root = tmp_path / "sampled"
    result = experiment(
        root=root,
        workers=3,
        market_workers=2,
        public_transport="shared",
        force_rebalance=True,
        native_profile_by_day=((3, "all"), (4, "coordinator.tick,market_worker.match")),
        monkeypatch=monkeypatch,
    )
    assert result == mixed_serial_reference.restore()
    coverage = pd.read_csv(root / "native_component_coverage.csv").set_index(["day", "scope"])
    expected = {
        "coordinator.tick": (10, 4, 3),
        "coordinator.sod": (1, 1, 1),
        "coordinator.eod": (1, 1, 1),
        "agent_worker.decision": (30, 12, 3),
        "market_worker.prepare": (20, 8, 3),
        "market_worker.match": (20, 8, 3),
    }
    columns = ["total_invocations", "sampled_invocations", "sample_every"]
    assert len(coverage) == 12
    for scope, counts in expected.items():
        assert tuple(coverage.loc[(0, scope), columns]) == counts
        assert coverage.loc[(0, scope), "selected"] == 1
        selected = scope in {"coordinator.tick", "market_worker.match"}
        assert coverage.loc[(1, scope), "selected"] == int(selected)
        assert tuple(coverage.loc[(1, scope), columns]) == (
            counts[0],
            counts[0] * 3 // 10 if selected else 0,
            1 if scope in {"coordinator.sod", "coordinator.eod"} else 4,
        )
    rows = pd.read_csv(root / "native_component_timings.csv")
    assert set(rows.loc[rows.day == 0, "scope"]) == set(expected)
    assert set(rows.loc[rows.day == 1, "scope"]) == {"coordinator.tick", "market_worker.match"}


def test_explicit_backends_match_all_builtin_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    serial = experiment(
        root=tmp_path / "explicit_serial", workers=4, backend="serial", monkeypatch=monkeypatch
    )
    spawned = experiment(
        root=tmp_path / "explicit_process",
        workers=1,
        backend="process",
        public_transport="shared",
        monkeypatch=monkeypatch,
    )
    assert spawned == serial


def test_shared_public_transport_reduces_actual_request_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    results = {}
    for mode in ("pipe", "shared"):
        root = tmp_path / mode
        results[mode] = experiment(
            root=root,
            workers=4,
            market_workers=3,
            monkeypatch=monkeypatch,
            public_transport=mode,
            force_rebalance=True,
        )
    assert results["pipe"] == results["shared"]
    pipe = pd.read_csv(tmp_path / "pipe" / "decision_ipc_timings.csv")
    shared = pd.read_csv(tmp_path / "shared" / "decision_ipc_timings.csv")
    assert pipe.public_payload_bytes.equals(shared.public_payload_bytes)
    assert shared.request_bytes.sum() < pipe.request_bytes.sum()


def test_spawn_market_workers_match_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed_serial_reference: ReferenceSnapshot[tuple],
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    sequential = mixed_serial_reference.restore()
    for count, agents in ((2, 1), (3, 2), (9, 1)):
        parallel = experiment(
            root=tmp_path / f"markets_{count}_agents_{agents}",
            workers=agents,
            market_workers=count,
            monkeypatch=monkeypatch,
            profile=agents > 1,
        )
        assert parallel == sequential
    restored = experiment(
        root=tmp_path / "restored",
        workers=1,
        market_workers=3,
        resume_market_workers=2,
        monkeypatch=monkeypatch,
        profile=False,
    )
    assert restored == sequential


def test_explicit_market_backends_match_all_builtin_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    serial = experiment(
        root=tmp_path / "serial_markets",
        workers=1,
        market_workers=4,
        market_backend="serial",
        monkeypatch=monkeypatch,
    )
    spawned = experiment(
        root=tmp_path / "process_markets",
        workers=1,
        market_workers=1,
        market_backend="process",
        monkeypatch=monkeypatch,
    )
    assert spawned == serial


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
        sim.close_loggers()
        sim.repository.connection.close()


def test_worker_exit_between_sessions_aborts_next_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    sim = mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        for _ in range(sim.sim_time):
            sim.step()
        sim.eod(day=0)
        executor = sim._agent_decision_executor
        assert executor._shared_public is not None
        segment_name = executor._shared_public._segment.name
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
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=segment_name)
        assert all(
            not market._submitted_order_records
            for market in sim.markets.values()
            if market.status == "active"
        )
    finally:
        sim._close_agent_decisions()
        sim.close_loggers()
        sim.repository.connection.close()


def test_invalid_shared_frame_aborts_before_market_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "process")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    monkeypatch.setenv("DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", "shared")
    publish = SharedPublicFrameWriter.publish
    names: list[str] = []

    def invalid(
        self: SharedPublicFrameWriter, *, payload: bytes, day: int, tick: int
    ) -> SharedPublicFrame:
        frame = publish(self, payload=payload, day=day, tick=tick)
        names.append(frame.name)
        return replace(frame, size=frame.size + 1)

    monkeypatch.setattr(SharedPublicFrameWriter, "publish", invalid)
    sim = mixed_simulator(output_dir=tmp_path)
    try:
        sim.sod(day=0)
        with pytest.raises(ValueError, match="Invalid shared public frame header or bounds"):
            sim.step()
        assert sim.current_time == 0
        assert sim._session_state == "failed"
        assert sim._agent_decision_executor is None
        assert all(not market._submitted_order_records for market in sim.markets.values())
        assert len(names) == 1
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=names[0])
    finally:
        sim._close_workers()
        sim.close_loggers()
        sim.repository.connection.close()
