"""Profiling is a diagnostic only: same managed instructions and matches."""

import pickle
from collections import defaultdict
from decimal import Decimal, getcontext
from os import _exit, getpid
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from marketsim.agent.helpers.rng import current_logical_time, random_value
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.market_data.participant_publisher import ParticipantViewPublisher
from marketsim.market.price import Price
from marketsim.simulator.decision_backend import (
    AgentDecisionBackendFactory,
    SerialDecisionBackend,
)
from marketsim.simulator.decision_executor import ProcessDecisionBackend
from marketsim.simulator.simulator import Simulator
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds, order_owner
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.seed import LogicalTimeStreams
from marketsim.utils.tick_phases import TickContext, TickPhase


class Participant:
    decision_configuration_fields = ("rendezvous", "fail", "expected_precision")
    decision_state_fields = ("order_ids", "rng_streams", "pid", "calls")
    decision_feedback_fields = ()

    def __init__(self, agent_id):
        self.calls = 0
        self.pid = None
        self.rendezvous = None
        self.fail = False
        self.expected_precision = getcontext().prec
        self.group = "test"
        self.position = {7: 0}
        self.futures_position = {}
        self.futures_value = {}
        self.cash = {"PLN": Price(1000)}
        self.order_ids = OwnedOrderIds(owner_id=agent_id)
        self.rng_streams = LogicalTimeStreams(agent_id)
        self.record_valuation = Mock()
        self.portfolio = Mock(agent_id=agent_id, base_currency="PLN", current_day=0, current_time=0)
        self.on_execution = Mock()
        self.prepare_eod_settlement = Mock(return_value=None)
        self.value_eod = Mock()
        self.persist_eod = Mock()

    @property
    def agent_id(self) -> int:
        return self.portfolio.agent_id

    @property
    def base_currency(self) -> str:
        return self.portfolio.base_currency

    def information_requirements(self):
        return ()

    def take_action(self, *, market_views, participant_view, gateway):
        self.calls += 1
        self.pid = getpid()
        if self.rendezvous is not None:
            context = TickContext.current()
            assert context is not None and context.phase is TickPhase.DECISION
            assert context.agent_id == self.agent_id
            assert current_logical_time() == (0, 0)
            assert getcontext().prec == self.expected_precision
            path = Path(self.rendezvous)
            (path / f"started-{self.agent_id}").touch()
            until = monotonic() + 10
            while not (path / f"started-{3 - self.agent_id}").exists():
                if monotonic() > until:
                    raise RuntimeError("Subprocess strategies did not overlap")
                sleep(0.01)
            if self.agent_id == 1:
                getcontext().prec = 31
                while not (path / "finished-2").exists():
                    if monotonic() > until:
                        raise RuntimeError("Second worker never completed")
                    sleep(0.01)
        quantity = 1 + int(10 * random_value(self, purpose="quantity", asset_id=7))
        gateway.submit_order(
            asset_id=7,
            order_id=self.order_ids.next_root(),
            order_type=1 if self.agent_id == 1 else -1,
            quantity=quantity,
            price=Decimal(100),
        )
        if self.rendezvous is not None:
            (Path(self.rendezvous) / f"finished-{self.agent_id}").touch()
        if self.fail == "crash":
            _exit(17)
        if self.fail:
            raise ValueError("strategy failure")


def build_scenario(tmp_path: Path, *, enabled: bool) -> Simulator:
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 0
    sim.sim_time = 2
    sim.lob_plot_interval = 100
    sim.logger = Mock()
    sim.output_dir = tmp_path
    sim.risk_greeks = {}
    sim.market_knowledge_by_asset = {}
    sim._phase_timings = PhaseTimings(enabled=enabled)
    sim._phase_timings.begin_day(0)
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = market.short_name = "TEST"
    market.instrument_class = "stock"
    market.currency = "PLN"
    market.reference_price = market.last_traded_price = Price(100)
    market.market_type = "continuous"
    market.logger = Mock()
    actors = {i: Participant(i) for i in (1, 2)}
    market.agents = {i: RegisteredParticipant(agent_id=i, group="test") for i in actors}
    market.agent_groups = {"test"}
    market.orders_by_agent_type = {"test": defaultdict(int)}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(100))}
    market.traded_prices[0]["volume"] = 0
    market.submitted_orders = []
    market._submitted_order_records = {}
    market._executions = []
    market._order_arrivals = []
    market._exchange_command_results = []
    market._exchange_event_seq = market._arrival_seq = market._execution_seq = 0
    market._order_remainders = {}
    market._order_cancellations = {}
    market._order_audit_tick = 0
    market.matched_orders = []
    market.matched_orders_hashed = {}
    market.child_ids = MarketChildIds(7)
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=123, asset_id=7)
    # The real matching engine/audits run, but unrelated DB/accounting is mocked.
    market.record_market_execution = Mock()
    market.eod_status = "open"

    def close_session():
        market.eod_status = "closing"

    market.close_session = Mock(side_effect=close_session)
    market.finalize_session_prices = Mock()
    market.prepare_expiry = Mock(return_value=None)
    market.persist_eod = Mock()
    sim.markets = {7: market}
    sim.agents = actors
    return sim


def scenario(tmp_path: Path, *, enabled: bool) -> tuple:
    sim = build_scenario(tmp_path, enabled=enabled)
    market = sim.markets[7]
    sim.step()
    first_pids = tuple(actor.pid for actor in sim.agents.values())
    sim.step()
    assert tuple(actor.pid for actor in sim.agents.values()) == first_pids
    assert all(actor.calls == 2 for actor in sim.agents.values())
    assert sim._agent_decision_executor is None
    result = (
        market._submitted_order_records.copy(),
        market._executions.copy(),
        tuple(actor.order_ids.snapshot() for actor in sim.agents.values()),
        pickle.dumps(sim._gateway_final_reports),
    )
    sim.eod(0)
    assert market._executions
    return result, sim._phase_timings


def test_phase_profiling_preserves_real_matching_and_records_phase_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    unprofiled, disabled = scenario(tmp_path / "off", enabled=False)
    profiled, enabled = scenario(tmp_path / "on", enabled=True)
    assert unprofiled == profiled
    assert disabled.rows() == []
    assert not (tmp_path / "off" / PhaseTimings.FILENAME).exists()
    assert (tmp_path / "on" / PhaseTimings.FILENAME).is_file()
    rows = {row["stage"]: row for row in enabled.rows()}
    for phase in ("preparation", "decision", "seal", "execution", "settlement", "valuation"):
        assert rows[phase]["calls"] == 2
    assert rows["tick.total"]["calls"] == 2
    # Two participant captures per tick, one order batch each tick and a
    # completed-report batch only after a prior tick has settled.
    assert rows["decision.observations.participant"]["calls"] == 7
    assert rows["decision.observations.participant.completed_reports"]["calls"] == 5
    assert rows["decision.observations.participant.completed_reports.batch"]["calls"] == 1
    assert rows["decision.observations.participant.orders_and_pending"]["calls"] == 2
    assert rows["decision.observations.participant.open_orders"]["calls"] == 2
    assert rows["decision.observations.participant.pending_commands"]["calls"] == 2
    assert rows["decision.strategy"]["calls"] == 4
    assert rows["decision.strategy.Participant"]["calls"] == 4
    assert rows["decision.routing"]["calls"] == 4
    assert rows["end_of_day.total"]["calls"] == 1
    assert rows["valuation.final_reports"]["calls"] == 1

    assert rows["eod.contract_settlement.variation_margin"]["calls"] == 1
    assert rows["eod.portfolio_valuation"]["calls"] == 1
    assert "cpu_inclusive_seconds" in rows["decision"]


def test_batched_reports_preserve_matching_and_final_checkpoint_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "1")

    def legacy_final_reports(self, markets, *, agent_ids):
        return {
            agent_id: ParticipantViewPublisher.completed_reports(
                markets,
                agent_id=agent_id,
                day=self.day,
                tick=self.tick,
                cache=self._completed_reports,
            )
            for agent_id in agent_ids
        }

    with monkeypatch.context() as patch:
        patch.setattr(ObservationService, "prepare_completed_reports", lambda self, markets: None)
        patch.setattr(ObservationService, "final_reports", legacy_final_reports)
        legacy, _ = scenario(tmp_path / "legacy", enabled=False)
    batched, _ = scenario(tmp_path / "batched", enabled=False)
    # Includes the serialized final report map, as carried across sessions.
    assert batched == legacy


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_decisions_preserve_real_matching_and_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    baseline, _ = scenario(tmp_path / "serial", enabled=True)
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
    result, timings = scenario(tmp_path / "parallel", enabled=True)
    assert baseline == result
    rows = {row["stage"]: row for row in timings.rows()}
    assert rows["decision.parallel_workers"]["calls"] == 2
    assert rows["decision.routing"]["calls"] == 4


def test_workers_overlap_and_commit_in_registration_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    sim = build_scenario(tmp_path, enabled=False)
    market = sim.markets[7]
    coordinator = getpid()
    original_precision = getcontext().prec
    for actor in sim.agents.values():
        actor.rendezvous = tmp_path
    sim.step()
    pids = {actor.pid for actor in sim.agents.values()}
    assert len(pids) == 2 and coordinator not in pids
    assert set(sim._agent_decision_executor.worker_pids) == pids
    assert getcontext().prec == original_precision
    assert tuple(map(order_owner, market._submitted_order_records)) == tuple(sim.agents)
    assert all(actor.calls == 1 for actor in sim.agents.values())
    sim._close_agent_decisions()


@pytest.mark.parametrize(("backend", "workers"), [("serial", 4), ("process", 1), ("auto", 2)])
@pytest.mark.parametrize("profile", [False, True])
def test_failed_strategy_never_routes_any_outbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, workers: int, profile: bool
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", backend)
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(workers))
    sim = build_scenario(tmp_path, enabled=profile)
    sim._session_state = "ready"
    market = sim.markets[7]
    sim.agents[2].fail = True
    with pytest.raises(ValueError, match="strategy failure"):
        sim.step()
    assert not market._submitted_order_records
    assert not market._executions
    assert sim.current_time == 0
    assert sim._agent_decision_executor is None
    assert sim._session_state == "failed"
    with pytest.raises(RuntimeError, match="ready session"):
        sim.step()


@pytest.mark.parametrize("value", ["", "0", "-1", "2.5", "invalid"])
def test_invalid_worker_count_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(AgentDecisionBackendFactory.WORKERS_ENV, value)
    with pytest.raises(ValueError, match="positive integer"):
        AgentDecisionBackendFactory.configured_workers()


@pytest.mark.parametrize("profile", [False, True])
def test_worker_crash_never_routes_and_closes_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: bool
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "2")
    sim = build_scenario(tmp_path, enabled=profile)
    sim._session_state = "ready"
    sim.agents[2].fail = "crash"
    with pytest.raises(RuntimeError, match="Decision worker exited"):
        sim.step()
    assert sim._session_state == "failed"
    assert sim._agent_decision_executor is None
    assert not sim.markets[7]._submitted_order_records
    assert sim.current_time == 0


@pytest.mark.parametrize(
    ("backend", "workers", "participants", "expected", "count"),
    [
        (None, None, 10, SerialDecisionBackend, 1),
        (None, "4", 10, ProcessDecisionBackend, 4),
        ("auto", "4", 1, SerialDecisionBackend, 1),
        ("auto", "4", 0, SerialDecisionBackend, 1),
        ("serial", "9", 10, SerialDecisionBackend, 1),
        ("process", "1", 10, ProcessDecisionBackend, 1),
        ("process", "9", 2, ProcessDecisionBackend, 2),
        ("process", "9", 1, ProcessDecisionBackend, 1),
        ("process", "9", 0, ProcessDecisionBackend, 1),
    ],
)
def test_backend_selection(
    monkeypatch: pytest.MonkeyPatch,
    backend: str | None,
    workers: str | None,
    participants: int,
    expected: type[SerialDecisionBackend] | type[ProcessDecisionBackend],
    count: int,
) -> None:
    for key, value in (("DAEDALUS_AGENT_BACKEND", backend), ("DAEDALUS_AGENT_WORKERS", workers)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    executor = AgentDecisionBackendFactory.create(participant_count=participants)
    assert type(executor) is expected
    assert executor.workers == count
    assert executor.worker_pids == ()
    assert executor.decide(jobs=[], timings=PhaseTimings(enabled=False)) == []
    executor.close()
    executor.close()
    with pytest.raises(RuntimeError, match="closed"):
        executor.decide(jobs=[], timings=PhaseTimings(enabled=False))


@pytest.mark.parametrize("backend", ["", "threads", "rust", "typo"])
def test_invalid_backend_rejected(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", backend)
    with pytest.raises(ValueError, match="DAEDALUS_AGENT_BACKEND"):
        AgentDecisionBackendFactory.create(participant_count=2)


def test_backend_stays_selected_until_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "process")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    sim = build_scenario(tmp_path, enabled=True)
    try:
        sim.step()
        executor = sim._agent_decision_executor
        assert isinstance(executor, ProcessDecisionBackend)
        (pid,) = executor.worker_pids
        assert pid != getpid()
        assert {agent.pid for agent in sim.agents.values()} == {pid}
        monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "serial")
        monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "8")
        sim.step()
        assert {agent.pid for agent in sim.agents.values()} == {pid}
        assert sim._agent_decision_executor is None
        assert executor.worker_pids == ()
    finally:
        sim._close_workers()


@pytest.mark.parametrize("outbox_count", [1, 3])
def test_invalid_backend_batch_never_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outbox_count: int
) -> None:
    sim = build_scenario(tmp_path, enabled=False)
    sim._session_state = "ready"
    backend = Mock()
    route = Mock()
    monkeypatch.setattr(MarketMessageRouter, "route", route)
    backend.decide.return_value = [()] * outbox_count
    sim._agent_decision_executor = backend
    with pytest.raises(ValueError, match="Decision backend returned"):
        sim.step()
    assert not sim.markets[7]._submitted_order_records
    assert sim._session_state == "failed"
    assert sim._agent_decision_executor is None
    backend.close.assert_called_once_with()
    route.assert_not_called()


def test_explicit_process_with_one_registered_participant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "process")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "4")
    sim = build_scenario(tmp_path, enabled=False)
    sim.agents.pop(2)
    sim.markets[7].agents.pop(2)
    try:
        sim.step()
        executor = sim._agent_decision_executor
        assert isinstance(executor, ProcessDecisionBackend)
        (pid,) = executor.worker_pids
        assert pid != getpid()
        assert sim.agents[1].pid == pid
        sim.step()
        assert sim.agents[1].calls == 2
        assert executor.worker_pids == ()
    finally:
        sim._close_workers()
