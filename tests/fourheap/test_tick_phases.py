"""Causal decision barriers, using real market, queue and matching objects."""

from collections import defaultdict
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.regime_trader import RegimeTraderAgent
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from marketsim.utils.distributed_ids import MarketChildIds
from marketsim.utils.seed import LogicalTimeStreams
from marketsim.utils.tick_phases import TickContext, TickController, TickPhase


def market_fixture(asset_id=7):
    market = object.__new__(Security)
    market.asset_id = asset_id
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = "Test"
    market.short_name = "TEST"
    market.instrument_class = "stock"
    market.currency = "PLN"
    market.reference_price = Price(100)
    market.market_type = "continuous"
    market.logger = Mock()
    market.agents = {i: SimpleNamespace(group="test") for i in (1, 2)}
    market.agent_groups = {"test"}
    market.orders_by_agent_type = {"test": defaultdict(int)}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(100))}
    market.traded_prices[0]["volume"] = 0
    market.last_traded_price = Price(100)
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
    market.child_ids = MarketChildIds(asset_id)
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=123, asset_id=asset_id)
    return market


def order(agent, tick, *, side=1, asset=7, valid_until=None):
    return Order(
        order_id=((agent + 1) << 40) | (asset << 16) | tick,
        agent_id=agent,
        asset_id=asset,
        day=0,
        time=tick,
        order_type=side,
        quantity=10,
        price=Price(100),
        valid_until=valid_until,
    )


@pytest.mark.parametrize("agent_order", [(1, 2), (2, 1)])
def test_decision_visibility_and_matching(agent_order):
    market = market_fixture()
    old = order(1, 0, valid_until=0)
    market.add_orders([old])
    assert market.step(0) == []
    controller = TickController(day=0, tick=1)
    with controller.phase(TickPhase.PREPARATION):
        market.prepare_tick(1)
        view = MarketViewPublisher.capture(market, day=0, tick=1)
        assert view.best_bid is None  # The expired order is absent from the published book.
    seen = []
    with controller.phase(TickPhase.DECISION):
        for agent in agent_order:
            with controller.actor(agent):
                assert market.order_book.buy_unmatched.peek_order() is None
                (arrival,) = market.public_order_arrivals(start_tick=0, before_tick=1)
                assert arrival.order_id == old.order_id
                with pytest.raises(FrozenInstanceError):
                    arrival.quantity = 1
                with pytest.raises(RuntimeError):
                    market.public_order_arrivals(start_tick=0, before_tick=2)
                with pytest.raises(RuntimeError):
                    _ = market.event_queue.scheduled_activities
                with pytest.raises(RuntimeError):
                    _ = market.submitted_orders
                with pytest.raises(RuntimeError):
                    market.own_open_orders(agent_id=3 - agent, current_time=1)
                with pytest.raises(RuntimeError):
                    market.step(1)
                with pytest.raises(RuntimeError):
                    market.order_book.insert(order(agent, 1))
                with pytest.raises(RuntimeError):
                    market.add_orders([order(3 - agent, 1)])
                with pytest.raises(RuntimeError):
                    market.event_queue.schedule_activity(order(agent, 1))
                flow = OrderFlowPublisher.capture(market, day=0, tick=1, lookback=5)
                (public_order,) = flow.orders
                assert public_order.price == arrival.price
                assert public_order.quantity == arrival.quantity
                assert not hasattr(public_order, "agent_id")
                assert not hasattr(public_order, "order_id")
                seen.append(flow)
                market.add_orders([order(agent, 1, side=1 if agent == 1 else -1)])
                assert len(market.own_open_orders(agent_id=agent, current_time=1)) == 1
    assert seen[0] is seen[1]
    with controller.phase(TickPhase.SEAL):
        market.event_queue.seal_tick(1)
    with controller.phase(TickPhase.EXECUTION, asset_id=7):
        legs = market.step(1)
    with controller.phase(TickPhase.PUBLICATION):
        pass
    with controller.phase(TickPhase.SETTLEMENT, asset_id=7):
        assert len(legs) == 2
    with controller.phase(TickPhase.VALUATION):
        assert len(market._executions) == 1
    assert TickContext.current() is None
    next_tick = TickController(day=0, tick=2)
    with next_tick.phase(TickPhase.PREPARATION):
        market.prepare_tick(2)
        next_view = MarketViewPublisher.capture(market, day=0, tick=2)
    # The completed execution is public once, not once per settlement leg.
    assert len(next_view.recent_trades) == 1
    assert next_view.recent_trades[0].quantity == 10
    assert next_view.recent_trades[0].tick == 1
    assert not view.recent_trades


def test_seal_barrier_covers_all_venues_and_execution_is_market_scoped():
    markets = [market_fixture(7), market_fixture(8)]
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        for market in markets:
            market.prepare_tick(0)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            for market in markets:
                market.add_orders([order(1, 0, asset=market.asset_id)])
    with controller.phase(TickPhase.SEAL):
        for market in markets:
            market.event_queue.seal_tick(0)
    with controller.phase(TickPhase.EXECUTION, asset_id=7):
        with pytest.raises(RuntimeError):
            markets[1].event_queue.get_activities(0)
        with pytest.raises(RuntimeError):
            markets[1].add_orders([order(1, 0, asset=8)])
        markets[0].step(0)
    with controller.phase(TickPhase.EXECUTION, asset_id=8):
        markets[1].step(0)
    with controller.phase(TickPhase.PUBLICATION):
        pass
    with controller.phase(TickPhase.SETTLEMENT, asset_id=7):
        pass
    with controller.phase(TickPhase.SETTLEMENT, asset_id=8):
        pass
    with controller.phase(TickPhase.VALUATION):
        assert all(m.order_book.buy_unmatched.peek_order() for m in markets)


def test_shared_sentiment_is_prepared_and_not_changed_by_agent_order():
    market = market_fixture()
    market.rng_streams = LogicalTimeStreams(123)
    agents = {}
    for i in (1, 2):
        agent = object.__new__(RegimeTraderAgent)
        agent.portfolio = Portfolio(agent_id=i, instrument_classes={})
        agent.agent_id = i
        agent.current_day = 0
        agent.configuration = {
            "fundamental_price_discovery": False,
            "regime_switch_probability": 1.0,
            "bullish_probability": 0.4,
            "bearish_probability": 0.4,
        }
        agent.markets = {market.asset_id: market}
        agents[i] = agent
        market.agents[i] = RegisteredParticipant(agent_id=i, group="test")
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION), logical_tick(day=0, tick=0):
        StrategyInputsPublisher.prepare_market_sentiment(
            market=market, participants=tuple(agents.values()), day=0, tick=0
        )
    expected = dict(market.regime_sentiment)
    with controller.phase(TickPhase.DECISION):
        for i in (2, 1):
            with controller.actor(i):
                assert agents[i]._market_regime(market, 0) == expected["regime"]
    assert market.regime_sentiment == expected


def test_failed_phase_resets_context_and_cannot_continue():
    controller = TickController(day=0, tick=0)
    with pytest.raises(ValueError):
        with controller.phase(TickPhase.PREPARATION):
            raise ValueError("failure")
    assert TickContext.current() is None
    with pytest.raises(RuntimeError):
        with controller.phase(TickPhase.DECISION):
            pass


def test_simulator_step_orchestrates_all_markets_and_agents(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    markets = {i: market_fixture(i) for i in (7, 8)}
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 0
    sim.markets = markets
    sim.lob_plot_interval = 10
    sim.sim_time = 40
    events = []
    observations = []
    capture = MarketViewPublisher.capture

    def observe_capture(market, *, day, tick, previous=None):
        assert TickContext.current().phase == TickPhase.PREPARATION
        assert all(("prepare", asset_id) in events for asset_id in markets)
        events.append(("publish", market.asset_id))
        return capture(market, day=day, tick=tick, previous=previous)

    monkeypatch.setattr(MarketViewPublisher, "capture", staticmethod(observe_capture))

    for market in markets.values():
        prepare = market.prepare_tick
        step = market.step

        def observe_prepare(current_time, *, m=market, fn=prepare):
            events.append(("prepare", m.asset_id))
            return fn(current_time)

        def observe_step(current_time, *, timings=None, m=market, fn=step):
            assert all(q.event_queue._closed_through == current_time for q in markets.values())
            events.append(("execute", m.asset_id))
            return fn(current_time, timings=timings)

        market.prepare_tick = observe_prepare
        market.step = observe_step

    def take_action(*, market_views, participant_view, gateway, agent_id):
        current_time = gateway.tick
        assert participant_view.agent_id == agent_id
        assert market_views == sim.market_views
        assert TickContext.current().agent_id == agent_id
        assert all(m.order_book.buy_unmatched.peek_order() is None for m in markets.values())
        assert set(sim.market_views) == set(markets)
        assert all((v.day, v.tick) == (0, 0) for v in sim.market_views.values())
        assert all(v.best_bid is None for v in sim.market_views.values())
        observations.append(tuple(sim.market_views.values()))
        events.append(("decide", agent_id))
        for market in markets.values():
            proposal = order(agent_id, current_time, asset=market.asset_id)
            gateway.submit_order(
                asset_id=market.asset_id,
                order_id=proposal.order_id,
                order_type=proposal.order_type,
                quantity=proposal.quantity,
                price=proposal.price,
            )

    def record_valuation(current_time, *, agent_id):
        assert TickContext.current().phase == TickPhase.VALUATION
        assert all(m.order_book.buy_unmatched.peek_order() is not None for m in markets.values())
        events.append(("value", agent_id))

    sim.agents = {
        i: SimpleNamespace(
            agent_id=i,
            position={},
            futures_position={},
            futures_value={},
            cash={},
            base_currency="PLN",
            information_requirements=lambda: (),
            take_action=lambda i=i, **kwargs: take_action(agent_id=i, **kwargs),
            record_valuation=lambda current_time, i=i: record_valuation(current_time, agent_id=i),
        )
        for i in (2, 1)
    }
    sim.step()
    assert events == [
        ("prepare", 7),
        ("prepare", 8),
        ("publish", 7),
        ("publish", 8),
        ("decide", 2),
        ("decide", 1),
        ("execute", 7),
        ("execute", 8),
        ("value", 2),
        ("value", 1),
    ]
    assert sim.current_time == 1
    assert all(a is b for a, b in zip(*observations, strict=True))
    # The snapshots are decision-time observations, not live wrappers.
    assert all(view.best_bid is None for view in sim.market_views.values())
    with pytest.raises(TypeError):
        sim.market_views[7] = None
    previous_views = sim.market_views
    events.clear()
    sim.agents = {}
    for market in markets.values():
        market.agents.clear()
    sim.step()
    assert sim.current_time == 2
    assert all(v.tick == 0 and v.best_bid is None for v in previous_views.values())
    assert all(v.tick == 1 and v.best_bid == 100 for v in sim.market_views.values())
    assert all(previous_views[key] is not sim.market_views[key] for key in markets)
    assert events[:4] == [("prepare", 7), ("prepare", 8), ("publish", 7), ("publish", 8)]
    assert TickContext.current() is None
