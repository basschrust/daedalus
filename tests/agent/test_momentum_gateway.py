"""Gateway parity, point-in-time history and passive control invariants."""

import pickle
import random
from collections import defaultdict
from dataclasses import FrozenInstanceError
from datetime import date, timedelta
from types import MappingProxyType
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.momentum import MomentumAgent
from marketsim.agent.passive_agent import PassiveAgent
from marketsim.agent.relative_momentum_agent import RelativeMomentumAgent
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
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


def market(asset_id=7, *, price=110, currency="PLN"):
    venue = object.__new__(Security)
    venue.asset_id = asset_id
    venue.current_day = 0
    venue.status = "active"
    venue.is_tradable = True
    venue.name = venue.short_name = venue.symbol = f"A{asset_id}"
    venue.instrument_class = "stock"
    venue.currency = currency
    venue.reference_price = Price(price)
    venue.last_traded_price = Price(price)
    venue.market_type = "continuous"
    venue.logger = Mock()
    venue.agents = {3: RegisteredParticipant(agent_id=3, group="peer")}
    venue.agent_groups = {"peer", "test"}
    venue.orders_by_agent_type = {key: defaultdict(int) for key in venue.agent_groups}
    venue.trade_stats = {}
    venue.bid_ask_history = {}
    venue.traded_prices = {
        tick: {**dict.fromkeys(("open", "high", "low", "close"), Price(100)), "volume": 0}
        for tick in range(90)
    }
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
    venue.simulation_dates = [date(2026, 11, 4), date(2026, 11, 5)]
    venue.completed_daily_closes = []
    venue.historical_ohlcv = pd.DataFrame(
        {
            "date": [date(2026, 11, 4) - timedelta(days=i) for i in (4, 3, 2, 1, 0)],
            "close": [90, 95, 100, 110, 9999],
            "volume": [100] * 5,
        }
    )
    return venue


def actor(cls, markets, monkeypatch, **config):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    if cls is MomentumAgent:
        config = {
            "lam": 1.0,
            "mean_volume": 8,
            "period": 5,
            "threshold": 0.001,
            "q_max": 100,
            **config,
        }
    if cls is RelativeMomentumAgent:
        config = {
            "lookback_sessions": 3,
            "turnover_sessions": 2,
            "min_median_turnover": 0,
            "portfolio_size": 1,
            "rebalance_sessions": 1,
            "aggression": 0.0,
            **config,
        }
    result = cls(
        markets=list(markets.values()), repository=Mock(), configuration=config, group="test"
    )
    result.agent_id = 17
    result.order_ids = OwnedOrderIds(owner_id=17)
    result.rng = philox_rng(12345)
    result.rng_streams = LogicalTimeStreams(12345)
    result.sim_time = 100
    result.current_day = 0
    result.cash["PLN"] = Price(1000)
    result.record_valuation = Mock()
    for venue in markets.values():
        venue.agents[17] = RegisteredParticipant(agent_id=result.agent_id, group=result.group)
    return result


def rest(venue, *, side=-1, price=111, quantity=100):
    order = Order(
        order_id=OwnedOrderIds(owner_id=3).next_root(),
        agent_id=3,
        asset_id=venue.asset_id,
        day=0,
        time=0,
        order_type=side,
        quantity=quantity,
        price=Price(price),
    )
    venue.add_orders([order])
    venue.step(0)


def prepare(markets, *, tick, day=0):
    controller = TickController(day=day, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for venue in markets.values():
            venue.prepare_tick(tick)
        views = MappingProxyType(
            {
                key: MarketViewPublisher.capture(venue, day=day, tick=tick)
                for key, venue in markets.items()
            }
        )
    return controller, views


def dispatch(agent, markets, *, tick, day=0):
    controller, views = prepare(markets, tick=tick, day=day)
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(agent.agent_id),
        logical_tick(day=day, tick=tick),
    ):
        MarketMessageRouter.dispatch(
            agent, markets, views, agent_id=agent.agent_id, day=day, tick=tick, session_ticks=100
        )
    return controller, views


def records(markets):
    return [
        row.copy()
        for venue in markets.values()
        for row in venue._submitted_order_records.values()
        if row["agent_id"] == 17
    ]


def isolate(agent, seen, extra=()):
    original = agent.take_action

    def decide(**kwargs):
        seen.append(kwargs["participant_view"])
        saved = {
            name: getattr(agent, name)
            for name in ("markets", "position", "futures_position", "cash", *extra)
        }
        try:
            for name in saved:
                setattr(agent, name, ForbiddenAccess())
            original(**kwargs)
        finally:
            for name, value in saved.items():
                setattr(agent, name, value)

    agent.take_action = decide


@pytest.mark.parametrize(
    "mode,tick,side,position",
    [
        ("intraday", 5, 1, 0),
        ("intraday", 80, 1, 99),
        ("daily", 1, 1, 0),
        ("daily", 1, -1, -99),
    ],
)
def test_momentum_order_and_rng_parity(monkeypatch, mode, tick, side, position):
    def scenario(managed):
        # Preserve non-sorted subscription order (root ID allocation order).
        markets = {9: market(9), 7: market(7)}
        agent = actor(
            MomentumAgent,
            markets,
            monkeypatch,
            momentum_mode=mode,
            period=tick if mode == "intraday" else 5,
            daily_lookback=2,
        )
        if side < 0:
            for venue in markets.values():
                venue.completed_daily_closes = [80.0]
        for venue in markets.values():
            rest(venue, side=-side, price=111 if side == 1 else 109)
            agent.position[venue.asset_id] = position
        if managed:
            seen = []
            isolate(agent, seen, extra=("get_order_mean_volume", "daily_close_pair"))
            _, views = dispatch(agent, markets, tick=tick)
            if tick == 80:
                assert views[9].recent_bars[0].tick > 0
                assert seen[0].momentum_parameters[0].previous_close == 100
            with pytest.raises(FrozenInstanceError):
                seen[0].momentum_parameters[0].previous_close = 999
        else:
            with logical_tick(day=0, tick=tick):
                StandaloneActions.run(agent, tick)
        return (
            records(markets),
            agent.order_ids.snapshot(),
            pickle.dumps(agent.rng.bit_generator.state),
        )

    old, new = scenario(False), scenario(True)
    assert old == new
    assert len(new[0]) == 2
    assert all(row["order_type"] == side for row in new[0])
    if abs(position) == 99:
        assert all(row["quantity"] == 1 for row in new[0])


def test_momentum_cannot_use_current_or_future_bar(monkeypatch):
    markets = {7: market()}
    agent = actor(MomentumAgent, markets, monkeypatch, period=5)
    rest(markets[7])
    seen = []
    isolate(agent, seen)
    dispatch(agent, markets, tick=4)
    assert seen[0].momentum_parameters[0].previous_close is None
    assert not records(markets)


def test_daily_momentum_excludes_cutoff_and_caches_completed_pair(monkeypatch):
    markets = {7: market()}
    agent = actor(MomentumAgent, markets, monkeypatch, momentum_mode="daily", daily_lookback=2)
    agent.get_order_mean_volume = Mock(return_value=4.0)
    pair_method = Mock(wraps=agent.daily_close_pair)
    agent.daily_close_pair = pair_method
    seen = []
    isolate(agent, seen)
    # No book quotes: the publisher still exposes completed closes, not the
    # deliberately present cutoff-day 9999 value.
    dispatch(agent, markets, tick=0)
    dispatch(agent, markets, tick=1)
    assert seen[0].momentum_parameters[0].daily_closes == (110.0, 95.0)
    assert seen[1].momentum_parameters == seen[0].momentum_parameters
    pair_method.assert_called_once()
    agent.get_order_mean_volume.assert_called_once()
    assert not records(markets)


def test_relative_rebalance_parity_cash_funding_and_history_isolation(monkeypatch):
    def scenario(managed):
        markets = {
            9: market(9, price=20),
            7: market(7, price=12),
            8: market(8, price=10, currency="USD"),
        }
        markets[9].historical_ohlcv["close"] = [110, 100, 95, 90, 9999]
        agent = actor(RelativeMomentumAgent, markets, monkeypatch)
        agent.position[9] = 5
        agent.cash["PLN"] = Price(100)
        if managed:
            seen = []
            isolate(agent, seen, extra=("_histories", "get_cash_balance"))
            dispatch(agent, markets, tick=0)
            history = seen[0].relative_momentum_history
            assert history.as_of == "2026-11-03"
            assert {h.asset_id for h in history.histories} == {7, 9}
            assert all(len(h.bars) == 4 for h in history.histories)
            assert all(b.close != 9999 for h in history.histories for b in h.bars)
            assert pickle.loads(pickle.dumps(history)) == history
            with pytest.raises(FrozenInstanceError):
                history.histories[0].bars[0].close = 1.0
            dispatch(agent, markets, tick=1)
            assert seen[1].relative_momentum_history is None
        else:
            with logical_tick(day=0, tick=0):
                StandaloneActions.run(agent, 0)
                StandaloneActions.run(agent, 0)
        return sorted(records(markets), key=lambda row: row["order_id"])

    old, new = scenario(False), scenario(True)
    assert old == new
    assert [(row["asset_id"], row["order_type"], row["quantity"]) for row in new] == [
        (9, -1, 5),
        (7, 1, 8),
    ]


def test_relative_completed_simulated_bars_are_published_on_next_session(monkeypatch):
    markets = {7: market(price=12)}
    agent = actor(RelativeMomentumAgent, markets, monkeypatch)
    agent.current_day = markets[7].current_day = 1
    agent._simulated_bars = {7: [{"date": date(2026, 11, 4), "close": 12, "volume": 321}]}
    seen = []
    isolate(agent, seen)
    dispatch(agent, markets, tick=0, day=1)
    history = seen[0].relative_momentum_history
    assert history.as_of == "2026-11-04"
    assert history.histories[0].bars[-1].close == 12
    assert history.histories[0].bars[-1].volume == 321
    assert len(history.histories[0].bars) == 5


def test_relative_non_rebalance_day_does_not_read_history(monkeypatch):
    markets = {7: market()}
    agent = actor(RelativeMomentumAgent, markets, monkeypatch, rebalance_sessions=2)
    agent.rebalance_offset = 1
    agent._histories = Mock(side_effect=AssertionError("Unexpected history access"))
    dispatch(agent, markets, tick=0)
    agent._histories.assert_not_called()
    assert not records(markets)


@pytest.mark.parametrize("cls", [MomentumAgent, RelativeMomentumAgent, PassiveAgent])
def test_managed_legacy_action_rejected(cls, monkeypatch):
    markets = {7: market()}
    agent = actor(cls, markets, monkeypatch)
    controller, _ = prepare(markets, tick=0)
    with controller.phase(TickPhase.DECISION), controller.actor(agent.agent_id):
        with pytest.raises(RuntimeError, match="MarketGateway"):
            StandaloneActions.run(agent, 0)


def test_passive_gateway_is_inactive_and_does_not_consume_rng_or_ids(monkeypatch):
    markets = {7: market()}
    agent = actor(PassiveAgent, markets, monkeypatch)
    rng = pickle.dumps(agent.rng.bit_generator.state)
    streams = agent.rng_streams.snapshot()
    ids = agent.order_ids.snapshot()
    python_rng = random.getstate()
    numpy_rng = pickle.dumps(np.random.get_state())
    seen = []
    isolate(agent, seen, extra=("next_order_id",))
    dispatch(agent, markets, tick=0)
    assert len(seen) == 1
    assert seen[0].momentum_parameters == ()
    assert seen[0].relative_momentum_history is None
    assert records(markets) == []
    assert not markets[7].event_queue._scheduled_commands
    assert pickle.dumps(agent.rng.bit_generator.state) == rng
    assert agent.rng_streams.snapshot() == streams
    assert agent.order_ids.snapshot() == ids
    assert random.getstate() == python_rng
    assert pickle.dumps(np.random.get_state()) == numpy_rng


def test_simulator_dispatches_all_three_new_paths_and_matches(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    markets = {7: market()}
    momentum = actor(MomentumAgent, markets, monkeypatch, period=1)
    relative = actor(RelativeMomentumAgent, {}, monkeypatch)
    passive = actor(PassiveAgent, {}, monkeypatch)
    relative.agent_id = 18
    relative.order_ids = OwnedOrderIds(owner_id=18)
    passive.agent_id = 19
    passive.order_ids = OwnedOrderIds(owner_id=19)
    rest(markets[7])
    for agent in (momentum, relative, passive):
        agent.take_action = Mock(wraps=agent.take_action)
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 1
    sim.sim_time = 100
    sim.lob_plot_interval = 1000
    sim.markets = markets
    sim.agents = StandaloneActions.coordinator_agents(
        markets=markets, actors={a.agent_id: a for a in (momentum, relative, passive)}
    )
    sim.step()
    assert sim.current_time == 2
    for agent in sim.agents.values():
        agent.take_action.assert_called_once()
    assert len(records(markets)) == 1
    assert len(markets[7]._executions) == 1


def test_relative_repeated_rebalance_does_not_emit_more_instructions(monkeypatch):
    markets = {7: market(price=12)}
    agent = actor(RelativeMomentumAgent, markets, monkeypatch)
    dispatch(agent, markets, tick=0)
    original = records(markets)
    assert len(original) == 1
    agent._histories = Mock(side_effect=AssertionError("Duplicate rebalance read history"))
    dispatch(agent, markets, tick=0)
    assert records(markets) == original
    agent._histories.assert_not_called()


def test_passive_gateway_preserves_existing_actor_market_trajectory(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    def scenario(with_control):
        markets = {7: market()}
        momentum = actor(MomentumAgent, markets, monkeypatch, period=1)
        rest(markets[7], quantity=1000)
        actors = {17: momentum}
        if with_control:
            passive = actor(PassiveAgent, {}, monkeypatch)
            passive.agent_id = 18
            passive.order_ids = OwnedOrderIds(owner_id=18)
            passive.markets = markets.copy()
            passive.position = {7: 0}
            markets[7].agents[18] = RegisteredParticipant(agent_id=18, group=passive.group)
            actors[18] = passive
        sim = object.__new__(Simulator)
        sim.day = 0
        sim.current_time = 1
        sim.sim_time = 100
        sim.lob_plot_interval = 1000
        sim.markets = markets
        sim.agents = StandaloneActions.coordinator_agents(markets=markets, actors=actors)
        for _ in range(4):
            sim.step()
        venue = markets[7]
        return (
            records(markets),
            venue._executions,
            venue._order_arrivals,
            venue._order_cancellations,
            venue.event_queue.debug_snapshot(),
            venue.child_ids.snapshot(),
            momentum.order_ids.snapshot(),
            momentum.rng_streams.snapshot(),
        )

    baseline = scenario(False)
    assert baseline[0] and baseline[1]
    assert baseline == scenario(True)
