"""Profiling is a diagnostic only: same managed instructions and matches."""

import pickle
from collections import defaultdict
from decimal import Decimal
from unittest.mock import Mock

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.simulator.simulator import Simulator
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.seed import LogicalTimeStreams


class Participant:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.group = "test"
        self.position = {7: 0}
        self.futures_position = {}
        self.futures_value = {}
        self.cash = {"PLN": Price(1000)}
        self.base_currency = "PLN"
        self.order_ids = OwnedOrderIds(owner_id=agent_id)
        self.rng_streams = LogicalTimeStreams(agent_id)
        self.record_valuation = Mock()
        self.portfolio = Mock(agent_id=agent_id)
        self.on_execution = Mock()
        self.prepare_eod_settlement = Mock(return_value=None)
        self.value_eod = Mock()
        self.persist_eod = Mock()

    def information_requirements(self):
        return ()

    def take_action(self, *, market_views, participant_view, gateway):
        from marketsim.agent.helpers.rng import random_value

        quantity = 1 + int(10 * random_value(self, purpose="quantity", asset_id=7))
        gateway.submit_order(
            asset_id=7,
            order_id=self.order_ids.next_root(),
            order_type=1 if self.agent_id == 1 else -1,
            quantity=quantity,
            price=Decimal(100),
        )


def scenario(tmp_path, *, enabled):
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
    market.agents = {i: Participant(i) for i in (1, 2)}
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
    market.close_session = Mock()
    market.finalize_session_prices = Mock()
    market.prepare_expiry = Mock(return_value=None)
    market.persist_eod = Mock()
    sim.markets = {7: market}
    sim.agents = market.agents.copy()
    sim.step()
    sim.step()
    result = (
        market._submitted_order_records.copy(),
        market._executions.copy(),
        tuple(actor.order_ids.snapshot() for actor in sim.agents.values()),
        pickle.dumps(sim._gateway_final_reports),
    )
    sim.eod(0)
    assert market._executions
    return result, sim._phase_timings


def test_phase_profiling_preserves_real_matching_and_records_phase_totals(tmp_path):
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
    assert rows["decision.observations.participant"]["calls"] == 4
    assert rows["decision.strategy"]["calls"] == 4
    assert rows["decision.strategy.Participant"]["calls"] == 4
    assert rows["decision.routing"]["calls"] == 4
    assert rows["end_of_day.total"]["calls"] == 1
    assert rows["valuation.final_reports"]["calls"] == 1

    assert rows["eod.contract_settlement.variation_margin"]["calls"] == 1
    assert rows["eod.portfolio_valuation"]["calls"] == 1
    assert "cpu_inclusive_seconds" in rows["decision"]
