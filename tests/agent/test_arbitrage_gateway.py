"""Detached futures replication, basis decisions and actual gateway routing."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.agent.helpers.index_arbitrage_portfolio import index_hedge_quantities
from marketsim.agent.helpers.rng import logical_tick
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.arbitrage_publisher import ArbitrageInputsPublisher
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Managed arbitrageur read live state: {name}")

    def __iter__(self):
        raise AssertionError("Managed arbitrageur iterated live state")

    def __getitem__(self, key):
        raise AssertionError(f"Managed arbitrageur indexed live state: {key}")


def venue(
    asset_id,
    kind,
    *,
    underlying=None,
    multiplier=20,
    expiration=20,
    price=100,
):
    market = object.__new__(Security)
    market.asset_id = asset_id
    market.current_day = 0
    market.status = "active"
    market.is_tradable = kind != "index"
    market.name = market.short_name = market.symbol = f"A{asset_id}"
    market.instrument_class = kind
    market.currency = "PLN"
    market.reference_price = market.last_traded_price = Price(price)
    market.market_type = "continuous"
    market.logger = Mock()
    market.agents = {3: RegisteredParticipant(agent_id=3, group="peer")}
    market.agent_groups = {"peer", "arbitrage"}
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
    if kind == "index":
        market.components = {}
        market.base_index_level = Decimal(3000)
    if kind == "future":
        market.underlying = underlying
        market.multiplier = multiplier
        market.expiration = expiration
        market.margin_rate = Decimal("0.10")
    if kind == "future":
        market.calculate_theoretical_value = Mock(return_value=Price(price))
    return market


def scenario(monkeypatch, *, fair=3000, two_futures=False, two_stocks=False, **config):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    stock = venue(11, "stock")
    index = venue(99, "index", price=3000)
    index.components = {11: {"weight": 1, "base_price": 100, "security": stock}}
    stocks = [stock]
    if two_stocks:
        second = venue(12, "stock", price=200)
        index.components[12] = {"weight": 2, "base_price": 200, "security": second}
        stocks.append(second)
    future = venue(101, "future", underlying=index, price=fair)
    futures = [future]
    if two_futures:
        futures.append(venue(102, "future", underlying=index, price=fair, multiplier=10))
    markets = {m.asset_id: m for m in (*stocks, index, *futures)}
    agent = IndexFuturesArbitrageAgent(
        markets=[*futures, *stocks], repository=Mock(), configuration=config, group="arbitrage"
    )
    agent.agent_id = 17
    agent.order_ids = OwnedOrderIds(owner_id=17)
    agent.sim_time = 40
    agent.record_valuation = Mock()
    for market in agent.markets.values():
        market.agents[17] = RegisteredParticipant(agent_id=agent.agent_id, group=agent.group)
    return agent, markets, future, stock


def seed_book(market, *, bid=None, ask=None, quantity=10000, tick=0):
    orders = []
    allocator = OwnedOrderIds(owner_id=3)
    for side, price in ((BUY, bid), (SELL, ask)):
        if price is not None:
            orders.append(
                Order(
                    order_id=allocator.next_root(),
                    agent_id=3,
                    asset_id=market.asset_id,
                    day=market.current_day,
                    time=tick,
                    order_type=side,
                    quantity=quantity,
                    price=Price(price),
                )
            )
    market.add_orders(orders)
    market.step(tick)


def prepare(markets, *, tick, day=0):
    controller = TickController(day=day, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for market in markets.values():
            if market.status == "active":
                market.prepare_tick(tick)
        views = MappingProxyType(
            {
                key: MarketViewPublisher.capture(market, day=day, tick=tick)
                for key, market in markets.items()
            }
        )
    return controller, views


def isolate(agent, seen):
    original = agent.take_action

    def decide(**kwargs):
        seen.append(kwargs["participant_view"])
        names = ("markets", "position", "futures_position", "cash", "repository")
        saved = {name: getattr(agent, name) for name in names}
        try:
            for name in names:
                setattr(agent, name, ForbiddenAccess())
            original(**kwargs)
        finally:
            for name, value in saved.items():
                setattr(agent, name, value)

    agent.take_action = decide


def dispatch(agent, markets, *, tick=1, day=0):
    controller, views = prepare(markets, tick=tick, day=day)
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(17),
        logical_tick(day=day, tick=tick),
    ):
        MarketMessageRouter.dispatch(
            agent, markets, views, agent_id=17, day=day, tick=tick, session_ticks=40
        )
    return controller, views


def instructions(market, tick):
    return tuple(market.event_queue._scheduled_activities.get(tick, ()))


def commands(market, tick):
    return tuple(market.event_queue._scheduled_commands.get(tick, {}).values())


@pytest.mark.parametrize(
    ("fair", "bid", "ask", "position", "expected"),
    [
        (3000, 3030, 3031, 0, (SELL, 2, 3030)),
        (3030, 3000, 3001, 0, (BUY, 2, 3001)),
        (3000, 3000, 3001, 0, None),
        (3000, 3000, 3001, 1, (SELL, 1, 3000)),
        (3000, 2999, 3000, -1, (BUY, 1, 3000)),
        (3000, None, None, 0, None),
        (3000, 3030, 3031, -20, None),
    ],
)
def test_basis_entry_exit_and_limits(monkeypatch, fair, bid, ask, position, expected):
    agent, markets, future, stock = scenario(monkeypatch, fair=fair)
    agent.futures_position[101] = position
    seed_book(future, bid=bid, ask=ask)
    seed_book(stock, bid=99, ask=100)
    seen = []
    isolate(agent, seen)
    dispatch(agent, markets)
    orders = instructions(future, 1)
    assert len(orders) == int(expected is not None)
    if expected is not None:
        order = orders[0]
        assert (order.order_type, order.quantity, order.price) == expected
        assert order.valid_until == 2
        assert commands(future, 1)[0].resting_before_tick == 1
    # No extra call to the live valuation method after preparation.
    future.calculate_theoretical_value.assert_called_once_with()
    assert seen[0].position_for(101).futures_quantity == position


def test_net_replication_across_expiries_and_nonunit_weights(monkeypatch):
    agent, markets, future, stock = scenario(monkeypatch, two_futures=True, two_stocks=True)
    agent.futures_position.update({101: -2, 102: 1})
    agent.position[11] = 100
    for asset_id in (101, 102):
        seed_book(markets[asset_id], bid=2999, ask=3001)
    seed_book(stock, bid=99, ask=100)
    seed_book(markets[12], bid=199, ask=200)
    seen = []
    isolate(agent, seen)
    dispatch(agent, markets)
    # Both component coefficients = 10. Net exposure = -30 futures units.
    assert [(o.order_type, o.quantity) for o in instructions(stock, 1)] == [(BUY, 200)]
    assert [(o.order_type, o.quantity) for o in instructions(markets[12], 1)] == [(BUY, 300)]
    assert len(commands(stock, 1)) == len(commands(markets[12], 1)) == 1
    assert not instructions(markets[99], 1)
    inputs = seen[0].arbitrage_inputs
    assert inputs.futures[0].coefficients == ((11, Decimal(10)), (12, Decimal(10)))
    assert inputs.futures[0].coefficients is inputs.futures[1].coefficients
    assert pickle.loads(pickle.dumps(inputs)) == inputs
    with pytest.raises(FrozenInstanceError):
        inputs.futures[0].multiplier = Decimal(5)


def test_expired_future_and_residual_stock_unwind(monkeypatch):
    agent, markets, future, stock = scenario(monkeypatch)
    future.status = "expired"
    agent.markets.pop(101)  # normal Agent.sod removes expired subscriptions
    agent.position[11] = 53
    seed_book(stock, bid=99, ask=100)
    dispatch(agent, markets)
    assert [(o.order_type, o.quantity) for o in instructions(stock, 1)] == [(SELL, 53)]
    assert not commands(future, 1) and not instructions(future, 1)


def test_cooldown_budget_and_new_session(monkeypatch):
    agent, markets, future, stock = scenario(
        monkeypatch, future_max_daily_contracts=3, min_time_between_orders=3
    )
    seed_book(future, bid=3030, ask=3031)
    seed_book(stock, bid=99, ask=100)
    for tick in (1, 2, 4, 7):
        dispatch(agent, markets, tick=tick)
    assert [sum(o.quantity for o in instructions(future, t)) for t in (1, 2, 4, 7)] == [2, 0, 1, 0]
    assert agent.future_daily_submitted[101] == 3
    for market in markets.values():
        market.current_day = 1
        market.event_queue = EventQueue(rand_seed=123, asset_id=market.asset_id)
        market._submitted_order_records.clear()
        market.order_book = market._create_order_book()
        market._order_arrivals.clear()
        market._executions.clear()
        market._exchange_command_results.clear()
    seed_book(future, bid=3030, ask=3031)
    # seed_book seals tick zero; next session's first managed decision is tick 1.
    dispatch(agent, markets, day=1, tick=1)
    assert agent.future_daily_submitted[101] == 2
    assert agent.last_order_time[101] == 1


def test_publisher_rejects_foreign_owner_and_stale_view(monkeypatch):
    agent, markets, future, _ = scenario(monkeypatch)
    controller, views = prepare(markets, tick=1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(3), pytest.raises(RuntimeError):
            ArbitrageInputsPublisher.capture(agent, markets, views, asset_ids={101}, day=0, tick=1)
        with controller.actor(17):
            bad = {**views, 101: replace(views[101], tick=0)}
            with pytest.raises(RuntimeError, match="current MarketViews"):
                ArbitrageInputsPublisher.capture(
                    agent, markets, bad, asset_ids={101}, day=0, tick=1
                )
            with pytest.raises(RuntimeError, match="must use MarketGateway"):
                StandaloneActions.run(agent, 1)


def test_gateway_and_legacy_order_parity(monkeypatch):
    results = []
    for managed in (False, True):
        agent, markets, future, stock = scenario(
            monkeypatch,
            two_futures=True,
            two_stocks=True,
            volume_aggression=2,
            max_order_quantity=10,
            future_max_daily_contracts=8,
        )
        agent.futures_position.update({101: -1, 102: 2})
        agent.position.update({11: 10, 12: 25})
        seed_book(future, bid=3030, ask=3031)
        seed_book(markets[102], bid=2999, ask=3000)
        seed_book(stock, bid=99, ask=100)
        seed_book(markets[12], bid=199, ask=200)
        if managed:
            dispatch(agent, markets)
        else:
            # Standalone market cancellation needs an explicit clock; legacy
            # test adapter emulates the original managed withdrawal cutoff.
            for market in agent.markets.values():
                withdraw = market.withdraw_all
                market.withdraw_all = lambda *, agent_id, withdraw=withdraw: withdraw(
                    agent_id=agent_id, current_time=1
                )
            StandaloneActions.run(agent, 1)
        results.append(
            (
                {
                    i: [record.copy() for record in m._submitted_order_records.values()]
                    for i, m in markets.items()
                },
                {i: commands(m, 1) for i, m in markets.items()},
                agent.order_ids.snapshot(),
                agent.future_daily_submitted,
                agent.last_order_time,
            )
        )
    assert results[0] == results[1]


def test_actual_futures_fill_hedged_at_next_simulator_tick(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    agent, markets, future, stock = scenario(monkeypatch, order_quantity=2)
    # Real futures settlement callback, with a lightweight Security fixture.
    future.record_market_execution = Future.record_market_execution.__get__(future)
    agent.cash["PLN"] = Price(1_000_000)
    seed_book(future, bid=3030, ask=3031, quantity=1)
    seed_book(stock, bid=99, ask=100)
    # Exclude nontradable index from this matching test's simulator loop; the
    # futures metadata still carries its ID and immutable replication data.
    markets.pop(99)
    sim = object.__new__(Simulator)
    sim.markets = markets
    sim.agents = StandaloneActions.coordinator_agents(markets=markets, actors={17: agent})
    sim.day, sim.current_time = 0, 1
    sim.sim_time = 40
    sim.lob_plot_interval = 100
    seen = []
    isolate(agent, seen)
    sim.step()
    assert agent.futures_position[101] == -1
    assert seen[0].position_for(101).futures_quantity == 0
    assert not [r for r in stock._submitted_order_records.values() if r["agent_id"] == 17]
    sim.step()
    assert seen[1].position_for(101).futures_quantity == -1
    assert len(seen[1].executions) == 1
    (hedge,) = [r for r in stock._submitted_order_records.values() if r["agent_id"] == 17]
    assert (hedge["order_type"], hedge["quantity"], hedge["time"]) == (BUY, 600, 2)


def test_replication_coefficients_match_legacy_rounding(monkeypatch):
    agent, markets, future, _ = scenario(monkeypatch, two_stocks=True)
    future.underlying.base_index_level = Decimal("3141.59")
    agent.futures_position[101] = 3
    expected = index_hedge_quantities(future, 3)
    seen = []
    isolate(agent, seen)
    seed_book(markets[11], bid=99, ask=100)
    seed_book(markets[12], bid=199, ask=200)
    dispatch(agent, markets)
    for asset_id, target in expected.items():
        assert [(o.order_type, o.quantity) for o in instructions(markets[asset_id], 1)] == [
            (SELL, -target)
        ]


def test_replication_rounds_per_series_before_netting(monkeypatch):
    agent, markets, future, stock = scenario(monkeypatch, two_futures=True)
    future.underlying.base_index_level = Decimal("1.5")
    # Each series has a coefficient of .015 and multiplier 20: a
    # one-contract hedge rounds to 0 shares, not the combined 0.6 -> 1.
    markets[102].multiplier = 20
    agent.futures_position.update({101: 1, 102: 1})
    seed_book(stock, bid=99, ask=100)
    dispatch(agent, markets)
    assert not instructions(stock, 1)
