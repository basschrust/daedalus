"""Decision isolation and message parity for the next migrated actors."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.regime_trader import RegimeTraderAgent
from marketsim.agent.spoofing import SpoofingAgent
from marketsim.agent.washtrading import WashTradingAgent, WashTradingPool
from marketsim.agent.zi_not_informed import ZIAgentNotInformed
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.seed import LogicalTimeStreams, philox_rng
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Strategy accessed live state: {name}")

    def __iter__(self):
        raise AssertionError("Strategy accessed live markets")

    def __getitem__(self, key):
        raise AssertionError(f"Strategy accessed live asset {key}")


def market(asset_id=7):
    venue = object.__new__(Security)
    venue.asset_id = asset_id
    venue.current_day = 0
    venue.status = "active"
    venue.is_tradable = True
    venue.name = venue.short_name = venue.symbol = f"A{asset_id}"
    venue.instrument_class = "stock"
    venue.currency = "PLN"
    venue.reference_price = Price(100)
    venue.last_traded_price = Price(100)
    venue.market_type = "continuous"
    venue.logger = Mock()
    venue.agents = {3: RegisteredParticipant(agent_id=3, group="peer")}
    venue.agent_groups = {"peer", "test"}
    venue.orders_by_agent_type = {key: defaultdict(int) for key in venue.agent_groups}
    venue.trade_stats = {}
    venue.bid_ask_history = {}
    venue.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(100))}
    venue.traded_prices[0]["volume"] = 0
    venue.submitted_orders = []
    venue._submitted_order_records = {}
    venue._executions = []
    venue._order_arrivals = []
    venue._exchange_command_results = []
    venue._exchange_event_seq = venue._arrival_seq = venue._execution_seq = 0
    venue._order_remainders = {}
    venue._order_cancellations = {}
    venue._order_audit_tick = 0
    venue.matched_orders = []
    venue.matched_orders_hashed = {}
    venue.child_ids = MarketChildIds(asset_id)
    venue.order_book = venue._create_order_book()
    venue.event_queue = EventQueue(rand_seed=123, asset_id=asset_id)
    venue.record_market_execution = Mock()
    venue.rng_streams = LogicalTimeStreams(456)
    return venue


def actor(cls, markets, **config):
    # Exercise the actual decision methods without opening a repository.
    result = object.__new__(cls)
    result.portfolio = Portfolio(agent_id=17, instrument_classes={})
    result.agent_id = 17
    result.order_ids = OwnedOrderIds(owner_id=17)
    result.group = "test"
    result.markets = markets
    result.position = dict.fromkeys(markets, 0)
    result.futures_position = {}
    result.futures_value = {}
    result.base_currency = "PLN"
    result.cash = {"PLN": Price(10000)}
    result.current_day = 0
    result.sim_time = 40
    result.rng = philox_rng(12345)
    result.rng_streams = LogicalTimeStreams(12345)
    result.logger = Mock()
    result.record_valuation = Mock()
    result.portfolio.apply_execution = Mock()
    result.lam = 1.0
    result.q_max = 100
    result.mean_volume = 8
    result.configuration = {
        "lam": 1.0,
        "mean_volume": 8,
        "max_position": 100,
        "fundamental_price_discovery": False,
        "fundamental_gap_threshold": 0.002,
        "fundamental_gap_sensitivity": 25.0,
        "fundamental_max_activity_multiplier": 3.0,
        "fundamental_max_size_multiplier": 3.0,
        "bullish_probability": 1.0,
        "bearish_probability": 0.0,
        "regime_switch_probability": 0.0,
        "aggression_ticks": 5,
        "tick_size": 0.01,
        "validity_period": 2,
        **config,
    }
    if cls is ZIAgentNotInformed:
        result.shade = [0.1, 0.2]
        result.eta = 0.5
        result.pv = Mock()
        result.pv.value_for_exchange.return_value = 0.1
    if cls is SpoofingAgent:
        result.spoofing_times = [1]
        result.order_size = 2
        result.spoofing_size = 10
    if cls is WashTradingAgent:
        result.manipulation_period_start = 10
        result.manipulation_period_end = 30
        result.manipulation_type = "PUSH_DOWN"
        result.manipulation_side = "SELL"
        result.spread = Price(0.8)
        result.price_to_reach = Price(100)
        result.quantity = 0
        peer = SimpleNamespace(position=dict.fromkeys(markets, 20))
        result.wt_pool = WashTradingPool(buy_pool=[peer], sell_pool=[result])
    for venue in markets.values():
        venue.agents[result.agent_id] = RegisteredParticipant(
            agent_id=result.agent_id, group=result.group
        )
    return result


def rest(venue):
    ids = OwnedOrderIds(owner_id=3)
    venue.add_orders(
        [
            Order(
                order_id=ids.next_root(),
                agent_id=3,
                asset_id=venue.asset_id,
                day=0,
                time=0,
                order_type=1,
                quantity=100,
                price=Price(99),
            ),
            Order(
                order_id=ids.next_root(),
                agent_id=3,
                asset_id=venue.asset_id,
                day=0,
                time=0,
                order_type=-1,
                quantity=100,
                price=Price(101),
            ),
        ]
    )
    venue.step(0)


def prepare(markets, tick, *, agent):
    controller = TickController(day=0, tick=tick)
    with controller.phase(TickPhase.PREPARATION), logical_tick(day=0, tick=tick):
        for venue in markets.values():
            if venue.status == "active":
                venue.prepare_tick(tick)
                StrategyInputsPublisher.prepare_market_sentiment(
                    market=venue,
                    participants=(agent,) if agent.agent_id in venue.agents else (),
                    day=0,
                    tick=tick,
                )
        views = MappingProxyType(
            {
                key: MarketViewPublisher.capture(venue, day=0, tick=tick)
                for key, venue in markets.items()
            }
        )
    return controller, views


def dispatch(agent, markets, tick):
    controller, views = prepare(markets, tick, agent=agent)
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(agent.agent_id),
        logical_tick(day=0, tick=tick),
    ):
        MarketMessageRouter.dispatch(
            agent, markets, views, agent_id=agent.agent_id, day=0, tick=tick, session_ticks=40
        )
    return controller, views


def isolate(agent, seen, extra=()):
    decision = agent.take_action

    def decide(**kwargs):
        seen.append(kwargs["participant_view"])
        saved = {
            name: getattr(agent, name)
            for name in ("markets", "position", "futures_position", "cash", *extra)
        }
        try:
            for name in saved:
                setattr(agent, name, ForbiddenAccess())
            decision(**kwargs)
            assert all(not isinstance(message, Order) for message in kwargs["gateway"]._outbox)
        finally:
            for name, value in saved.items():
                setattr(agent, name, value)

    agent.take_action = decide


def records(markets):
    return [
        row.copy()
        for venue in markets.values()
        for row in venue._submitted_order_records.values()
        if row["agent_id"] == 17
    ]


def commands(markets, tick):
    return tuple(
        command
        for venue in markets.values()
        for command in venue.event_queue.own_pending_commands(agent_id=17, current_time=tick)
    )


@pytest.mark.parametrize(
    "cls,tick",
    [
        (ZIAgentNotInformed, 1),
        (RegimeTraderAgent, 1),
        (SpoofingAgent, 1),
        (WashTradingAgent, 1),
        (WashTradingAgent, 10),
        (WashTradingAgent, 31),
    ],
)
def test_legacy_and_gateway_parity(cls, tick):
    def scenario(managed):
        # Unsorted subscriptions also verify the order-ID allocation order.
        markets = {9: market(9), 7: market(7)}
        agent = actor(cls, markets)
        for venue in markets.values():
            rest(venue)
        if managed:
            seen = []
            extra = ("wt_pool",) if cls is WashTradingAgent else ()
            if cls is RegimeTraderAgent:
                extra = ("_fundamental_signal", "_market_regime", "get_order_mean_volume")
            isolate(agent, seen, extra)
            dispatch(agent, markets, tick)
            assert tuple(p.asset_id for p in seen[0].strategy_inputs) == (9, 7)
            with pytest.raises(FrozenInstanceError):
                seen[0].strategy_inputs[0].asset_id = 99
            if cls is WashTradingAgent and tick == 31:
                assert all(p.pool_position == 20 for p in seen[0].strategy_inputs)
        else:
            # Sentiment's managed read is already prepared for the tick. Its
            # standalone path also uses the exact same logical market clock.
            with logical_tick(day=0, tick=tick):
                StandaloneActions.run(agent, tick)
        return (
            records(markets),
            commands(markets, tick),
            agent.order_ids.snapshot(),
            pickle.dumps(agent.rng.bit_generator.state),
        )

    legacy, managed = scenario(False), scenario(True)
    assert managed == legacy
    assert managed[0]


@pytest.mark.parametrize(
    "cls", [ZIAgentNotInformed, RegimeTraderAgent, SpoofingAgent, WashTradingAgent]
)
def test_managed_legacy_action_rejected(cls):
    markets = {7: market()}
    agent = actor(cls, markets)
    controller, _ = prepare(markets, 1, agent=agent)
    with controller.phase(TickPhase.DECISION), controller.actor(agent.agent_id):
        with pytest.raises(RuntimeError, match="must use MarketGateway"):
            StandaloneActions.run(agent, 1)
    assert not records(markets)


def test_zi_empty_book_and_zero_quantity(monkeypatch):
    markets = {7: market()}
    agent = actor(ZIAgentNotInformed, markets)
    monkeypatch.setattr("marketsim.agent.zi_not_informed.poisson", lambda *a, **k: 0)
    before = agent.order_ids.snapshot()
    dispatch(agent, markets, 1)
    assert not records(markets)
    assert agent.order_ids.snapshot() == before
    monkeypatch.setattr("marketsim.agent.zi_not_informed.poisson", lambda *a, **k: 2)
    dispatch(agent, markets, 2)
    assert len(records(markets)) == 1


def test_regime_fundamental_input_is_private():
    markets = {7: market()}
    agent = actor(RegimeTraderAgent, markets, fundamental_price_discovery=True)
    agent.fundamental_return_regime = SimpleNamespace(symbols=("A7",), value=lambda *a: 110)
    agent.fundamental_initial_prices = {"A7": 100.0}
    rest(markets[7])
    seen = []
    isolate(agent, seen, ("fundamental_return_regime", "_fundamental_signal", "_market_regime"))
    _, views = dispatch(agent, markets, 1)
    assert seen[0].strategy_inputs[0].fundamental_signal[0] == 1
    assert seen[0].strategy_inputs[0].sentiment is None
    assert not hasattr(views[7], "fundamental_signal")
    assert len(records(markets)) == 1


def test_pool_aggregate_requires_membership():
    markets = {7: market()}
    agent = actor(WashTradingAgent, markets)
    agent.wt_pool = WashTradingPool(buy_pool=[], sell_pool=[])
    with pytest.raises(RuntimeError, match="not a member"):
        dispatch(agent, markets, 31)
    assert not records(markets)


def test_unregistered_venue_not_exposed_to_strategy():
    markets = {9: market(9), 7: market(7)}
    agent = actor(ZIAgentNotInformed, markets)
    del markets[7].agents[agent.agent_id]
    seen = []
    isolate(agent, seen)
    dispatch(agent, markets, 1)
    assert tuple(p.asset_id for p in seen[0].strategy_inputs) == (9,)
    assert not markets[7]._submitted_order_records


def test_simulator_dispatch_and_real_matching():
    from marketsim.simulator.simulator import Simulator

    markets = {7: market()}
    venue = markets[7]
    agent = actor(RegimeTraderAgent, markets)
    rest(venue)
    seen = []
    isolate(agent, seen, ("_market_regime", "_fundamental_signal", "get_order_mean_volume"))
    simulator = object.__new__(Simulator)
    simulator.markets = markets
    simulator.agents = StandaloneActions.coordinator_agents(
        markets=markets, actors={agent.agent_id: agent}
    )
    simulator.day = 0
    simulator.current_time = 1
    simulator.sim_time = 40
    simulator.lob_plot_interval = 100
    simulator.step()
    assert simulator.current_time == 2
    assert len(seen) == 1
    assert len(records(markets)) == 1
    assert venue._executions
    assert venue.record_market_execution.called
    assert agent.record_valuation.called
