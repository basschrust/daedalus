"""The ZOH maker consumes detached observations, preserving its quote policy."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import Mock

import pandas as pd
import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.market_maker_zoh import MMZOHAgent
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.market_maker_publisher import MarketMakerInputsPublisher
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Maker accessed live state: {name}")

    def __iter__(self):
        raise AssertionError("Maker accessed live subscriptions")

    def __getitem__(self, key):
        raise AssertionError(f"Maker accessed live asset {key}")


def venue(asset_id=7, *, amplitude=0.0, price=100, volume=100_000):
    market = object.__new__(Security)
    market.asset_id = asset_id
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = market.short_name = market.symbol = f"A{asset_id}"
    market.instrument_class = "stock"
    market.currency = "PLN"
    market.reference_price = market.last_traded_price = Price(price)
    market.market_type = "continuous"
    market.logger = Mock()
    market.agents = {3: RegisteredParticipant(agent_id=3, group="peer")}
    market.agent_groups = {"peer", "maker"}
    market.orders_by_agent_type = {group: defaultdict(int) for group in market.agent_groups}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {
        0: {**dict.fromkeys(("open", "high", "low", "close"), Price(price)), "volume": 0}
    }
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
    market.record_market_execution = Mock()
    market.historical_ohlcv = pd.DataFrame(
        {
            "high": [price * (1 + amplitude)] * 3,
            "low": [price] * 3,
            "close": [price] * 3,
            "volume": [volume] * 3,
        }
    )
    market.simulation_dates = [date(2026, 11, 4), date(2026, 11, 5)]
    market.price_rule_set = None
    return market


def maker(markets, monkeypatch, **config):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    agent = MMZOHAgent(
        markets=list(markets.values()),
        repository=Mock(),
        configuration={
            "K": 3,
            "xi": "0.10",
            "omega": "0.20",
            "q_max": 300,
            "rebalance_period": 1,
            **config,
        },
        group="maker",
    )
    agent.agent_id = 17
    agent.order_ids = OwnedOrderIds(owner_id=17)
    agent.record_valuation = Mock()
    for market in markets.values():
        market.agents[17] = RegisteredParticipant(agent_id=agent.agent_id, group=agent.group)
    return agent


def prepare(markets, *, tick, day=0):
    controller = TickController(day=day, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for market in markets.values():
            market.prepare_tick(tick)
        views = MappingProxyType(
            {
                key: MarketViewPublisher.capture(market, day=day, tick=tick)
                for key, market in markets.items()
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
            agent,
            markets,
            views,
            agent_id=agent.agent_id,
            day=day,
            tick=tick,
            session_ticks=40,
        )
    return controller, views


def isolate(agent, seen):
    original = agent.take_action

    def decide(**kwargs):
        seen.append(kwargs["participant_view"])
        names = (
            "markets",
            "position",
            "futures_position",
            "cash",
            "repository",
            "get_recent_amplitude",
        )
        saved = {name: getattr(agent, name) for name in names}
        try:
            for name in names:
                setattr(agent, name, ForbiddenAccess())
            original(**kwargs)
        finally:
            for name, value in saved.items():
                setattr(agent, name, value)

    agent.take_action = decide


def records(markets):
    return [
        record.copy()
        for market in markets.values()
        for record in market._submitted_order_records.values()
        if record["agent_id"] == 17
    ]


@pytest.mark.parametrize(
    "position,executed,amplitude,grid",
    [
        (0, 0, 0.0, False),
        (295, 0, 0.1, True),
        (-295, 0, 0.1, True),
        (0, 29_990, 0.1, False),
        (0, 30_000, 0.0, True),
    ],
)
def test_exact_legacy_gateway_quote_parity(monkeypatch, position, executed, amplitude, grid):
    def scenario(managed):
        markets = {9: venue(9, amplitude=amplitude), 7: venue(7, amplitude=amplitude)}
        agent = maker(markets, monkeypatch, daily_volume_fraction=0.30)
        for market in markets.values():
            agent.position[market.asset_id] = position
            agent.daily_executed_volume_by_asset[market.asset_id] = executed
            if grid:
                market.price_rule_set = "test"
                market.load_price_rule_schedule = Mock(
                    return_value=(
                        (Decimal(0), Decimal(100), Decimal("0.05")),
                        (Decimal(100), None, Decimal("0.25")),
                    )
                )
        seen = []
        if managed:
            isolate(agent, seen)
            dispatch(agent, markets, tick=0)
            inputs = seen[0].market_maker_inputs
            assert [item.asset_id for item in inputs.assets] == [9, 7]
            assert pickle.loads(pickle.dumps(inputs)) == inputs
            with pytest.raises(FrozenInstanceError):
                inputs.assets[0].amplitude = 999
        else:
            with logical_tick(day=0, tick=0):
                StandaloneActions.run(agent, 0)
        commands = [
            command
            for market in markets.values()
            for command in market.event_queue._scheduled_commands[0].values()
        ]
        assert len(commands) == 2
        assert all(
            isinstance(command, CancelAllOrders) and command.resting_before_tick == 0
            for command in commands
        )
        return (
            records(markets),
            commands,
            agent.order_ids.snapshot(),
            agent.blocked_quote_calls_by_asset,
        )

    legacy, managed = scenario(False), scenario(True)
    assert managed == legacy
    if executed == 30_000:
        assert not managed[0]
    else:
        assert managed[0]
    if grid:
        for record in managed[0]:
            tick = Decimal("0.05") if record["price"] < 100 else Decimal("0.25")
            assert record["price"] % tick == 0


def test_volume_trigger_preserves_subscription_order_and_completed_volume(monkeypatch):
    def scenario(managed):
        markets = {9: venue(9), 7: venue(7)}
        agent = maker(
            markets, monkeypatch, rebalance_by="volume", rebalance_period=10, rebalance_volume=70
        )
        for market in markets.values():
            market.traded_prices[0]["volume"] = 20
            # Current tick must not count in the decision.
            market.traded_prices[1] = {**market.traded_prices[0], "volume": 9999}
        if managed:
            dispatch(agent, markets, tick=1)
        else:
            with logical_tick(day=0, tick=1):
                StandaloneActions.run(agent, 1)
        return records(markets), agent.cum_volume, agent.last_rebalance_time

    legacy, managed = scenario(False), scenario(True)
    assert managed == legacy
    assert {row["asset_id"] for row in managed[0]} == {7}
    assert managed[1:] == (0, 1)


def test_cache_and_non_rebalance_tick(monkeypatch):
    market = venue(amplitude=0.1)
    markets = {7: market}
    agent = maker(markets, monkeypatch, rebalance_period=2)
    market.price_rule_set = "test"
    market.load_price_rule_schedule = Mock(return_value=((Decimal(0), None, Decimal("0.05")),))
    original = agent.get_recent_amplitude
    agent.get_recent_amplitude = Mock(wraps=original)
    # Capture without routing so no previously scheduled order is duplicated.
    for tick in (0, 1, 2):
        controller, views = prepare(markets, tick=tick)
        with controller.phase(TickPhase.DECISION), controller.actor(17):
            inputs = MarketMakerInputsPublisher.capture(
                agent, markets, views, asset_ids={7}, day=0, tick=tick
            )
        assert bool(inputs.assets) == (tick != 1)
    market.load_price_rule_schedule.assert_called_once_with(as_of=market.simulation_dates[0])
    agent.get_recent_amplitude.assert_called_once_with(market)
    market.current_day = 1
    agent.current_day = 1
    controller, views = prepare(markets, tick=0, day=1)
    with controller.phase(TickPhase.DECISION), controller.actor(17):
        MarketMakerInputsPublisher.capture(agent, markets, views, asset_ids={7}, day=1, tick=0)
    assert market.load_price_rule_schedule.call_count == 2
    market.load_price_rule_schedule.assert_called_with(as_of=market.simulation_dates[1])


def test_real_simulator_replaces_only_previous_quotes(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    market = venue()
    markets = {7: market}
    agent = maker(markets, monkeypatch)
    seen = []
    isolate(agent, seen)
    simulator = object.__new__(Simulator)
    simulator.markets = markets
    simulator.agents = StandaloneActions.coordinator_agents(markets=markets, actors={17: agent})
    simulator.day = simulator.current_time = 0
    simulator.sim_time = 40
    simulator.lob_plot_interval = 100
    simulator.step()
    first = {
        order.order_id
        for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched)
        for order in queue.order_dict.values()
    }
    assert len(first) == 6
    simulator.step()
    second = {
        order.order_id
        for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched)
        for order in queue.order_dict.values()
    }
    assert len(second) == 6 and first.isdisjoint(second)
    assert {order.root_order_id for order in seen[1].open_orders} == first
    result = market._exchange_command_results[-1]
    assert set(result.cancelled_order_ids) == first
    assert result.status == "APPLIED"
    assert simulator.current_time == 2


def test_inactive_zero_volume_and_unregistered_assets_do_not_quote(monkeypatch):
    markets = {7: venue(7, volume=0), 8: venue(8), 9: venue(9)}
    agent = maker(markets, monkeypatch)
    markets[8].status = "expired"
    del markets[9].agents[17]
    dispatch(agent, markets, tick=0)
    assert not records(markets)
    assert all(not market.event_queue._scheduled_commands for market in markets.values())
    assert agent.order_ids.snapshot()["next_root"] == 0


def test_legacy_entry_point_is_rejected_in_managed_tick(monkeypatch):
    markets = {7: venue()}
    agent = maker(markets, monkeypatch)
    controller, _ = prepare(markets, tick=0)
    with controller.phase(TickPhase.DECISION), controller.actor(17):
        with pytest.raises(RuntimeError, match="must use MarketGateway"):
            StandaloneActions.run(agent, 0)


def test_fill_updates_inventory_and_next_ladder_capacity(monkeypatch):
    from marketsim.market.fourheap.order import Order
    from marketsim.simulator.simulator import Simulator

    market = venue()
    markets = {7: market}
    agent = maker(markets, monkeypatch, q_max=15, rebalance_period=2)
    market.trades_by_agent_type = defaultdict(lambda: defaultdict(int))
    market.trades_by_agent_type_ext = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    market.trade_history_by_groups = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    )
    market.record_market_execution = Security.record_market_execution.__get__(market)
    seen = []
    isolate(agent, seen)
    simulator = object.__new__(Simulator)
    simulator.markets = markets
    simulator.agents = StandaloneActions.coordinator_agents(markets=markets, actors={17: agent})
    simulator.day = simulator.current_time = 0
    simulator.sim_time = 40
    simulator.lob_plot_interval = 100
    simulator.step()
    ask = market.order_book.get_best_ask()
    market.add_orders(
        [
            Order(
                order_id=OwnedOrderIds(owner_id=3).next_root(),
                agent_id=3,
                asset_id=7,
                day=0,
                time=1,
                order_type=1,
                quantity=4,
                price=Price(ask),
            )
        ]
    )
    simulator.step()
    assert agent.position[7] == -4
    assert agent.daily_executed_volume_by_asset[7] == 4
    simulator.step()
    assert seen[2].position_for(7).quantity == -4
    assert len(seen[2].executions) == 1 and seen[2].executions[0].quantity == 4
    new_quotes = [row for row in records(markets) if row["time"] == 2]
    assert len(new_quotes) == 6
    assert {row["quantity"] for row in new_quotes if row["order_type"] == 1} == {6}
    assert {row["quantity"] for row in new_quotes if row["order_type"] == -1} == {3}


@pytest.mark.parametrize("underlying_kind,expected", [("index", 120), ("stock", 110)])
def test_legacy_generic_futures_branch(monkeypatch, underlying_kind, expected):
    def scenario(managed):
        future = venue(7, price=130, volume=10_000)
        underlying = venue(99, price=110)
        underlying.instrument_class = underlying_kind
        if underlying_kind == "index":
            underlying.is_tradable = False
            underlying.components = {}
        future.instrument_class = "future"
        future.underlying = underlying
        future.expiration = 10
        future.multiplier = 100
        future.calculate_theoretical_value = Mock(return_value=Price(120))
        agent = maker({7: future}, monkeypatch)
        agent.futures_position[7] = 294
        markets = {7: future, 99: underlying}
        if managed:
            seen = []
            isolate(agent, seen)
            dispatch(agent, markets, tick=0)
            assert seen[0].market_maker_inputs.assets[0].future_reference_price == expected
            future.calculate_theoretical_value.assert_called_once_with()
        else:
            with logical_tick(day=0, tick=0):
                StandaloneActions.run(agent, 0)
        return records(markets), agent.order_ids.snapshot()

    legacy, managed = scenario(False), scenario(True)
    assert managed == legacy
    assert managed[0]
    assert max(row["price"] for row in managed[0] if row["order_type"] == 1) < expected
    assert min(row["price"] for row in managed[0] if row["order_type"] == -1) > expected
