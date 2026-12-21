"""Underlying-scoped option maker clocks, risk and immutable gateway messages."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import Mock

import pandas as pd
import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.option_maker_publisher import OptionMakerInputsPublisher
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut
from marketsim.settlement.engine import SettlementEngine
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Managed option maker read live state: {name}")

    def __iter__(self):
        raise AssertionError("Managed option maker iterated live state")

    def __getitem__(self, key):
        raise AssertionError(f"Managed option maker indexed live state: {key}")


def venue(
    asset_id,
    kind,
    *,
    underlying=None,
    side="CALL",
    strike=100,
    multiplier=10,
    expiration=20,
    price=100,
    history=1000,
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
    market.historical_ohlcv = pd.DataFrame({"volume": [history]})
    if kind == "index":
        market.components = {}
    if kind in ("option", "future"):
        market.underlying = underlying
        market.multiplier = multiplier
        market.expiration = expiration
    if kind == "option":
        market.strike = Price(strike)
        market.option_side = side
        market.option_type = "European"
        market.r = 0.02
        market.volatility = 0.20
        market.get_theoretical_price = Mock(return_value=Price(price))
    if kind == "future":
        market.margin_rate = Decimal("0.10")
        market.calculate_theoretical_value = Mock(return_value=Price(price))
    return market


def maker(markets, monkeypatch, **config):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    agent = OptionMMZOHAgent(
        markets=list(markets.values()),
        repository=Mock(),
        configuration={
            "K": 3,
            "xi": "0.10",
            "omega": "0.20",
            "q_max": 300,
            "rebalance_period": 5,
            **config,
        },
        group="maker",
    )
    agent.agent_id = 17
    agent.order_ids = OwnedOrderIds(owner_id=17)
    agent.sim_time = 40
    agent.record_valuation = Mock()
    for market in agent.markets.values():
        market.agents[17] = RegisteredParticipant(agent_id=agent.agent_id, group=agent.group)
    return agent


def prepare(markets, tick, *, day=0):
    controller = TickController(day=day, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for market in markets.values():
            if market.status == "active":
                market.prepare_tick(tick)
        views = MappingProxyType(
            {
                asset_id: MarketViewPublisher.capture(market, day=day, tick=tick)
                for asset_id, market in markets.items()
            }
        )
    return controller, views


def isolate(agent, seen):
    original = agent.take_action

    def decide(**kwargs):
        seen.append(kwargs["participant_view"])
        names = (
            "markets",
            "option_markets",
            "underlying_markets",
            "hedge_futures",
            "position",
            "futures_position",
            "cash",
            "repository",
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


def decide(agent, markets, tick, *, day=0):
    controller, views = prepare(markets, tick, day=day)
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(17),
        logical_tick(day=day, tick=tick),
    ):
        MarketMessageRouter.dispatch(
            agent, markets, views, agent_id=17, day=day, tick=tick, session_ticks=40
        )
    return controller


def execute(controller, markets, agent):
    actors = StandaloneActions.coordinator_agents(markets=markets, actors={agent.agent_id: agent})
    tick = controller.tick
    tradable = [m for m in markets.values() if m.status == "active" and m.is_tradable]
    with controller.phase(TickPhase.SEAL):
        for market in tradable:
            market.event_queue.seal_tick(tick)
    batches = {}
    matched = {}
    for market in tradable:
        with controller.phase(TickPhase.EXECUTION, asset_id=market.asset_id):
            matched[market.asset_id] = market.step(tick)
    with controller.phase(TickPhase.PUBLICATION):
        for market in tradable:
            if fills := matched[market.asset_id]:
                batches[market.asset_id] = market.publish_execution_batch(
                    matched_orders=fills, tick=tick
                )
    settlement = SettlementEngine(day=controller.day, tick=tick)
    for market in tradable:
        with controller.phase(TickPhase.SETTLEMENT, asset_id=market.asset_id):
            if market.asset_id in batches:
                batch = batches[market.asset_id]
                settlement.settle_batch(
                    batch=batch, portfolios={i: a.portfolio for i, a in actors.items()}
                )
                for leg in batch.legs:
                    actors[leg.agent_id].on_execution(execution=leg, terms=batch.terms)
    with controller.phase(TickPhase.VALUATION):
        pass


def instructions(market, tick):
    return tuple(market.event_queue._scheduled_activities.get(tick, ()))


def commands(market, tick):
    return tuple(market.event_queue._scheduled_commands.get(tick, {}).values())


def bar(market, tick, volume):
    market.traded_prices[tick] = {**market.traded_prices[0], "volume": volume}


def hedge_records(market, tick):
    return [(o.order_type, o.quantity) for o in instructions(market, tick)]


def test_group_refresh_is_once_per_underlying_and_uses_completed_volume(monkeypatch):
    a, b = venue(1, "stock"), venue(2, "stock")
    a1 = venue(7, "option", underlying=a, price=10)
    a2 = venue(8, "option", underlying=a, price=10)
    b1 = venue(9, "option", underlying=b, price=10)
    # Deliberately interleave the subscriptions.
    markets = {m.asset_id: m for m in (a, b, a1, b1, a2)}
    agent = maker(markets, monkeypatch, rebalance_by="volume", rebalance_volume=70)
    seen = []
    isolate(agent, seen)
    execute(decide(agent, markets, 0), markets, agent)
    first = {m.asset_id: set(m._submitted_order_records) for m in (a1, a2, b1)}
    bar(a1, 0, 30)
    bar(a2, 0, 45)
    bar(b1, 0, 25)
    bar(b1, 1, 9999)  # unfinished tick must not count
    controller = decide(agent, markets, 1)
    assert {m.asset_id for m in (a1, a2, b1) if commands(m, 1)} == {7, 8}
    assert all(commands(m, 1)[0].resting_before_tick == 1 for m in (a1, a2))
    assert not instructions(b1, 1)
    assert agent._rebalance_by_underlying[1].cumulative_volume == 0
    assert agent._rebalance_by_underlying[2].cumulative_volume == 25
    execute(controller, markets, agent)
    for market in (a1, a2):
        result = market._exchange_command_results[-1]
        assert set(result.cancelled_order_ids) == first[market.asset_id]
        assert all(
            order.time == 1
            for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched)
            for order in queue.order_dict.values()
        )
    assert not b1._exchange_command_results[-1].cancelled_order_ids
    assert len(seen) == 2
    assert pickle.loads(pickle.dumps(seen[1].option_maker_inputs)) == seen[1].option_maker_inputs
    with pytest.raises(FrozenInstanceError):
        seen[1].option_maker_inputs.series[0].rate = 0.9


def test_independent_clocks_are_idempotent_and_reset_by_day(monkeypatch):
    stock = venue(1, "stock")
    option = venue(7, "option", underlying=stock)
    agent = maker({1: stock, 7: option}, monkeypatch, rebalance_by="volume", rebalance_volume=70)
    step = agent._underlying_should_rebalance
    assert step(underlying_id=1, day=0, tick=0, previous_volume=0)
    assert not step(underlying_id=1, day=0, tick=1, previous_volume=40)
    assert not step(underlying_id=1, day=0, tick=1, previous_volume=40)
    assert agent._rebalance_by_underlying[1].cumulative_volume == 40
    assert step(underlying_id=1, day=0, tick=2, previous_volume=30)
    assert step(underlying_id=2, day=0, tick=0, previous_volume=0)
    assert step(underlying_id=2, day=0, tick=5, previous_volume=0)  # time fallback
    assert not step(underlying_id=1, day=0, tick=5, previous_volume=0)
    assert step(underlying_id=1, day=1, tick=0, previous_volume=0)
    assert agent._rebalance_by_underlying[1].last_rebalance_tick == 0
    assert agent._rebalance_by_underlying[1].cumulative_volume == 0


def test_aggregate_call_put_greeks_and_stock_hedge_on_nonrefresh_tick(monkeypatch):
    stock = venue(1, "stock")
    call = venue(7, "option", underlying=stock, price=10, multiplier=100)
    put = venue(8, "option", underlying=stock, side="PUT", strike=110, price=10, multiplier=20)
    markets = {m.asset_id: m for m in (stock, call, put)}
    agent = maker(markets, monkeypatch)
    agent.position.update({1: 11, 7: 3, 8: 2})
    isolate(agent, [])
    decide(agent, markets, 1)
    c = BSCall(S=100, K=100, r=0.02, volatility=0.20, Time=20 / 252)
    p = BSPut(S=100, K=110, r=0.02, volatility=0.20, Time=20 / 252)
    delta = 11 + c["delta"] * 3 * 100 + p["delta"] * 2 * 20
    assert agent.greeks_agg[1]["delta"] == pytest.approx(delta)
    for greek in ("gamma", "theta", "vega", "rho"):
        assert agent.greeks_agg[1][greek] == pytest.approx(c[greek] * 300 + p[greek] * 40)
    assert agent.net_delta_by_underlying[1] == pytest.approx(delta)
    assert hedge_records(stock, 1) == [(SELL, int(delta))]
    assert not instructions(call, 1) and not instructions(put, 1)


def test_offsetting_series_do_not_create_independent_hedges(monkeypatch):
    stock = venue(1, "stock")
    options = [venue(i, "option", underlying=stock, price=10) for i in (7, 8)]
    markets = {m.asset_id: m for m in (stock, *options)}
    agent = maker(markets, monkeypatch)
    agent.position.update({7: 10, 8: -10})
    decide(agent, markets, 1)
    assert agent.net_delta_by_underlying[1] == pytest.approx(0.0)
    assert not instructions(stock, 1)


def test_index_hedge_counts_all_futures_expiries_and_never_trades_index(monkeypatch):
    index = venue(1, "index")
    near = venue(2, "future", underlying=index, multiplier=20, expiration=5)
    far = venue(3, "future", underlying=index, multiplier=10, expiration=15)
    option = venue(7, "option", underlying=index, price=10, multiplier=100)
    markets = {m.asset_id: m for m in (index, near, far, option)}
    agent = maker(markets, monkeypatch)
    agent.position[7] = 5
    agent.futures_position.update({2: -2, 3: -3})
    decide(agent, markets, 1)
    net = agent.greeks_agg[1]["delta"] - 70
    assert agent.net_delta_by_underlying[1] == pytest.approx(net)
    desired = round(-net / 20)
    assert hedge_records(near, 1) == [(SELL, abs(desired))]
    assert not instructions(far, 1) and not instructions(index, 1)


@pytest.mark.parametrize("reversal", [False, True])
def test_pending_hedges_top_up_or_cancel_and_wait(monkeypatch, reversal):
    stock = venue(1, "stock")
    option = venue(7, "option", underlying=stock, price=10)
    markets = {1: stock, 7: option}
    agent = maker(markets, monkeypatch)
    agent.position[1] = 10
    old = Order(
        order_id=agent.next_order_id(),
        agent_id=17,
        asset_id=1,
        day=0,
        time=0,
        order_type=BUY if reversal else SELL,
        quantity=4,
        price=Price(100),
    )
    stock.add_orders([old])
    stock.step(0)
    option.step(0)
    controller = decide(agent, markets, 1)
    if reversal:
        (cancel,) = commands(stock, 1)
        assert isinstance(cancel, CancelAllOrders)
        assert cancel.reason == "STRATEGY_REPLACED"
        assert cancel.root_order_ids == (old.order_id,)
        assert not instructions(stock, 1)
        execute(controller, markets, agent)
        decide(agent, markets, 2)
        assert hedge_records(stock, 2) == [(SELL, 10)]
    else:
        assert not commands(stock, 1)
        assert hedge_records(stock, 1) == [(SELL, 6)]


def test_roll_cancels_old_series_before_replacement(monkeypatch):
    index = venue(1, "index")
    near = venue(2, "future", underlying=index, multiplier=20, expiration=0)
    far = venue(3, "future", underlying=index, multiplier=10, expiration=15)
    option = venue(7, "option", underlying=index, price=10, multiplier=100)
    markets = {m.asset_id: m for m in (index, near, far, option)}
    agent = maker(markets, monkeypatch)
    agent.position[7] = 5
    agent.futures_position[2] = -2
    old = Order(
        order_id=agent.next_order_id(),
        agent_id=17,
        asset_id=2,
        day=0,
        time=0,
        order_type=SELL,
        quantity=4,
        price=Price(100),
    )
    near.add_orders([old])
    for m in (near, far, option):
        m.step(0)
    controller = decide(agent, markets, 1)
    assert commands(near, 1)[0].root_order_ids == (old.order_id,)
    assert not instructions(far, 1)
    execute(controller, markets, agent)
    decide(agent, markets, 2)
    desired = round(-(agent.greeks_agg[1]["delta"] - 40) / 10)
    assert hedge_records(far, 2) == [(SELL, abs(desired))]


def test_legacy_and_gateway_single_series_quote_parity(monkeypatch):
    def scenario(managed):
        stock = venue(1, "stock")
        option = venue(7, "option", underlying=stock, price=8, strike=115)
        markets = {1: stock, 7: option}
        agent = maker(
            markets, monkeypatch, option_otm_spread_strength=1.5, option_otm_size_strength=0.8
        )
        if managed:
            isolate(agent, [])
            decide(agent, markets, 0)
        else:
            with logical_tick(day=0, tick=0):
                StandaloneActions.run(agent, 0)
        return (
            [record.copy() for record in option._submitted_order_records.values()],
            commands(option, 0),
            agent.order_ids.snapshot(),
        )

    assert scenario(True) == scenario(False)


def test_publisher_requires_owner_and_current_observations(monkeypatch):
    stock = venue(1, "stock")
    option = venue(7, "option", underlying=stock)
    markets = {1: stock, 7: option}
    agent = maker(markets, monkeypatch)
    controller, views = prepare(markets, 0)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(3), pytest.raises(RuntimeError):
            OptionMakerInputsPublisher.capture(agent, markets, views, asset_ids={7}, day=0, tick=0)
        with controller.actor(17):
            bad = {**views, 7: replace(views[7], tick=1)}
            with pytest.raises(RuntimeError, match="current MarketViews"):
                OptionMakerInputsPublisher.capture(
                    agent, markets, bad, asset_ids={7}, day=0, tick=0
                )
            with pytest.raises(RuntimeError, match="must use MarketGateway"):
                StandaloneActions.run(agent, 0)


def test_two_underlyings_never_net_each_others_delta(monkeypatch):
    stock = venue(1, "stock")
    index = venue(2, "index")
    future = venue(3, "future", underlying=index, multiplier=20)
    stock_call = venue(7, "option", underlying=stock, price=10, multiplier=100)
    index_call = venue(8, "option", underlying=index, price=10, multiplier=100)
    markets = {m.asset_id: m for m in (stock, index, future, stock_call, index_call)}
    agent = maker(markets, monkeypatch)
    agent.position.update({7: 5, 8: -5})
    decide(agent, markets, 1)
    delta = agent.net_delta_by_underlying
    assert delta[1] == pytest.approx(-delta[2])
    assert hedge_records(stock, 1) == [(SELL, int(delta[1]))]
    assert hedge_records(future, 1) == [(BUY, round(-delta[2] / 20))]
    assert not instructions(index, 1)


def test_option_fill_reconciles_aggregate_hedge_on_next_simulator_tick(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    stock = venue(1, "stock")
    option = venue(7, "option", underlying=stock, price=10, multiplier=100)
    markets = {1: stock, 7: option}
    agent = maker(markets, monkeypatch)
    option.trades_by_agent_type = defaultdict(lambda: defaultdict(int))
    option.trades_by_agent_type_ext = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    option.trade_history_by_groups = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    )
    option.record_market_execution = Security.record_market_execution.__get__(option)
    sim = object.__new__(Simulator)
    sim.markets = markets
    sim.agents = StandaloneActions.coordinator_agents(markets=markets, actors={17: agent})
    sim.day = sim.current_time = 0
    sim.sim_time = 40
    sim.lob_plot_interval = 100
    seen = []
    isolate(agent, seen)
    sim.step()
    ask = option.order_book.get_best_ask()
    option.add_orders(
        [
            Order(
                order_id=OwnedOrderIds(owner_id=3).next_root(),
                agent_id=3,
                asset_id=7,
                day=0,
                time=1,
                order_type=BUY,
                quantity=1,
                price=Price(ask),
            )
        ]
    )
    sim.step()
    assert agent.position[7] == -1
    assert agent.daily_executed_volume_by_asset[7] == 1
    # The fill occurred in execution/settlement at t=1, not in its decision.
    assert seen[1].position_for(7).quantity == 0
    assert not stock._submitted_order_records
    sim.step()
    assert seen[2].position_for(7).quantity == -1
    assert len(seen[2].executions) == 1
    (hedge,) = stock._submitted_order_records.values()
    assert hedge["time"] == 2
    assert hedge["order_type"] == BUY
    assert hedge["quantity"] == -int(agent.net_delta_by_underlying[1])
    assert not any(row["time"] == 2 for row in option._submitted_order_records.values())
    sim.step()
    assert len(stock._submitted_order_records) == 1  # pending hedge already covers target


def test_expired_option_does_not_quote_but_remaining_underlying_inventory_is_hedged(monkeypatch):
    stock = venue(1, "stock")
    option = venue(7, "option", underlying=stock, price=10)
    markets = {1: stock, 7: option}
    agent = maker(markets, monkeypatch)
    option.status = "expired"
    agent.position[1] = 15
    decide(agent, markets, 0)
    assert agent.net_delta_by_underlying[1] == 15
    assert not instructions(option, 0) and not commands(option, 0)
    assert hedge_records(stock, 0) == [(SELL, 15)]


def test_no_active_hedge_future_warns_about_net_not_gross_delta(monkeypatch):
    index = venue(1, "index")
    future = venue(2, "future", underlying=index, multiplier=20, expiration=0)
    option = venue(7, "option", underlying=index, price=10, multiplier=100)
    markets = {1: index, 2: future, 7: option}
    agent = maker(markets, monkeypatch)
    agent.position[7] = 5
    agent.futures_position[2] = -2
    decide(agent, markets, 1)
    net = agent.greeks_agg[1]["delta"] - 40
    assert agent.net_delta_by_underlying[1] == pytest.approx(net)
    assert not instructions(index, 1) and not instructions(future, 1)
    agent.logger.warning.assert_called_once()
    assert f"unhedged option delta={net:.2f}" in agent.logger.warning.call_args.args[0]
