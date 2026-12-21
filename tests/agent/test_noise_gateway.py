"""NoiseAgent strategy parity and the real detached exchange message boundary."""

from collections import defaultdict
from dataclasses import FrozenInstanceError
from decimal import Decimal
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.participant_publisher import ParticipantViewPublisher
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.market_data.trading_parameters_publisher import TradingParametersPublisher
from marketsim.market.price import Price
from marketsim.market.private_values.private_values import PrivateValues
from marketsim.settlement.engine import SettlementEngine
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.seed import LogicalTimeStreams
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Strategy accessed live state: {name}")

    def __iter__(self):
        raise AssertionError("Strategy accessed live market subscriptions")

    def __getitem__(self, key):
        raise AssertionError(f"Strategy accessed live asset {key}")


def market(asset_id, kind="stock", *, mark=100, theory=100):
    venue = object.__new__(Security)
    venue.asset_id = asset_id
    venue.current_day = 0
    venue.status = "active"
    venue.is_tradable = True
    venue.name = venue.short_name = venue.symbol = f"A{asset_id}"
    venue.instrument_class = kind
    venue.currency = "PLN"
    venue.reference_price = Price(mark)
    venue.last_traded_price = Price(mark)
    venue.market_type = "continuous"
    venue.logger = Mock()
    venue.agents = {}
    venue.agent_groups = {"Noise"}
    venue.orders_by_agent_type = {"Noise": defaultdict(int)}
    venue.trade_stats = {}
    venue.bid_ask_history = {}
    venue.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(mark))}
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
    if kind in ("future", "option"):
        venue.expiration = 10
        venue.multiplier = 100
        venue.underlying = SimpleNamespace(
            asset_id=99, instrument_class="index", last_traded_price=Price(100)
        )
    if kind == "future":
        venue.margin_rate = Decimal("0.10")
        venue.calculate_theoretical_value = Mock(return_value=Price(theory))
    if kind == "option":
        venue.strike = Price(100)
        venue.option_side = "CALL"
        venue.option_type = "European"
        venue.volatility = 0.2
        venue.get_theoretical_price = Mock(return_value=theory)
    return venue


def noise(markets, *, monkeypatch, **config):
    # Use the actual NoiseAgent initializer and strategy. Stub only persistence
    # and logging, which have nothing to do with a decision or exchange arrival.
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    actor = NoiseAgent(
        markets=list(markets.values()),
        repository=Mock(),
        configuration={"lam": 1.0, "mean_volume": 3.0, **config},
    )
    actor.agent_id = 17
    actor.order_ids = OwnedOrderIds(owner_id=17)
    actor.sim_time = 40
    actor.current_day = 0
    actor.rng_streams = LogicalTimeStreams(12345)
    actor.private_values = PrivateValues(q_max=actor.q_max, val_var=1, stream_seed=654)
    for venue in markets.values():
        venue.agents[17] = RegisteredParticipant(agent_id=actor.agent_id, group=actor.group)
    return actor


def prepare(markets, tick=0):
    controller = TickController(day=0, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        for venue in markets.values():
            venue.prepare_tick(tick)
        views = MappingProxyType(
            {
                key: MarketViewPublisher.capture(venue, day=0, tick=tick)
                for key, venue in markets.items()
            }
        )
    return controller, views


def dispatch(actor, markets, controller, views):
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(actor.agent_id),
        logical_tick(day=0, tick=controller.tick),
    ):
        MarketMessageRouter.dispatch(
            actor,
            markets,
            views,
            agent_id=actor.agent_id,
            day=0,
            tick=controller.tick,
            session_ticks=40,
        )


def execute(markets, controller, actor):
    actors = {actor.agent_id: actor}
    with controller.phase(TickPhase.SEAL):
        for venue in markets.values():
            venue.event_queue.seal_tick(controller.tick)
    batches = {}
    matched = {}
    for asset_id, venue in markets.items():
        with controller.phase(TickPhase.EXECUTION, asset_id=asset_id):
            matched[asset_id] = venue.step(controller.tick)
    with controller.phase(TickPhase.PUBLICATION):
        for asset_id, venue in markets.items():
            if legs := matched[asset_id]:
                batches[asset_id] = venue.publish_execution_batch(
                    matched_orders=legs, tick=controller.tick
                )
    settlement = SettlementEngine(day=controller.day, tick=controller.tick)
    for asset_id, venue in markets.items():
        with controller.phase(TickPhase.SETTLEMENT, asset_id=asset_id):
            if asset_id in batches:
                batch = batches[asset_id]
                settlement.settle_batch(
                    batch=batch, portfolios={i: a.portfolio for i, a in actors.items()}
                )
                for leg in batch.legs:
                    actors[leg.agent_id].on_execution(execution=leg, terms=batch.terms)
    with controller.phase(TickPhase.VALUATION):
        pass


def order_fields(markets):
    return [
        (
            row["asset_id"],
            row["order_id"],
            row["order_type"],
            row["price"],
            row["quantity"],
            row["valid_until"],
        )
        for venue in markets.values()
        for row in venue._submitted_order_records.values()
    ]


def deterministic_draws(monkeypatch, *, quantity=100):
    monkeypatch.setattr("marketsim.agent.noise_agent.random_value", lambda *a, **kw: 0.0)
    monkeypatch.setattr("marketsim.agent.noise_agent.choice", lambda *a, **kw: 1)
    monkeypatch.setattr("marketsim.agent.noise_agent.poisson", lambda *a, **kw: quantity)
    monkeypatch.setattr("marketsim.agent.noise_agent.normal", lambda *a, **kw: 0.0)


def test_noise_gateway_preserves_legacy_logical_time_stock_and_futures_orders(monkeypatch):
    def scenario(managed):
        # Non-sorted subscription order is intentional: root IDs must be
        # allocated in the same order as in the original strategy.
        markets = {9: market(9, "future", mark=101, theory=103), 7: market(7)}
        actor = noise(markets, monkeypatch=monkeypatch, future_lam_multiplier=1.0)
        actor.get_order_mean_volume = Mock(return_value=20.0)
        if managed:
            controller, views = prepare(markets)
            dispatch(actor, markets, controller, views)
        else:
            with logical_tick(day=0, tick=0):
                StandaloneActions.run(actor, 0)
        return order_fields(markets), dict(actor.future_daily_volume)

    legacy, gateway = scenario(False), scenario(True)
    assert legacy == gateway
    assert {row[0] for row in gateway[0]} == {7, 9}


def test_strategy_uses_only_detached_inputs_and_private_filled_inventory(monkeypatch):
    markets = {7: market(7), 8: market(8, "option", mark=0, theory=6.75)}
    actor = noise(markets, monkeypatch=monkeypatch)
    actor.position[8] = 3  # Force reversal of a BUY at the inventory limit.
    actor.get_order_mean_volume = Mock(return_value=3.0)
    deterministic_draws(monkeypatch)
    controller, views = prepare(markets)
    original = actor.take_action
    captured = []

    def isolated(**kwargs):
        participant = kwargs["participant_view"]
        captured.append(participant)
        saved = {
            name: getattr(actor, name, None)
            for name in (
                "markets",
                "position",
                "futures_position",
                "volume_regime",
                "fundamental_return_regime",
                "get_order_quantity",
                "get_order_price_std",
            )
        }
        try:
            for name in saved:
                setattr(actor, name, ForbiddenAccess())
            original(**kwargs)
        finally:
            for name, value in saved.items():
                setattr(actor, name, value)

    actor.take_action = isolated
    dispatch(actor, markets, controller, views)
    assert captured[0].position_for(8).quantity == 3
    assert [row[2] for row in order_fields(markets)] == [1, -1]
    assert order_fields(markets)[1][3] == Price(6.75)
    assert actor.option_daily_orders == {8: 1}
    assert views[8].theoretical_price == Decimal("6.75")
    markets[8].get_theoretical_price.assert_called_once_with()
    with pytest.raises(FrozenInstanceError):
        captured[0].trading_parameters[1].group_size = 100


def test_futures_budget_allocation_uses_own_slot_not_peer_roster(monkeypatch):
    markets = {7: market(7, "future", mark=100, theory=100)}
    actor = noise(markets, monkeypatch=monkeypatch, volume_fraction=0.5, future_lam_multiplier=1.0)
    actor.future_historical_volume = {7: 5.0}
    markets[7].agents.update(
        {
            1: SimpleNamespace(agent_id=1, group="Noise"),
            30: SimpleNamespace(agent_id=30, group="Noise"),
            99: SimpleNamespace(agent_id=99, group="Other"),
        }
    )
    deterministic_draws(monkeypatch)
    controller, views = prepare(markets)
    original = actor.take_action
    seen = []

    def capture(**kwargs):
        seen.extend(kwargs["participant_view"].trading_parameters)
        original(**kwargs)

    actor.take_action = capture
    dispatch(actor, markets, controller, views)
    assert (seen[0].group_size, seen[0].group_slot) == (3, 1)
    assert not hasattr(seen[0], "members")
    assert actor.future_daily_volume == {7: 1}
    assert order_fields(markets)[0][4] == 1


def test_withdrawal_is_a_message_and_does_not_cancel_new_same_tick_quote(monkeypatch):
    markets = {7: market(7)}
    actor = noise(markets, monkeypatch=monkeypatch, withdraw_old=True)
    venue = markets[7]
    old_root = actor.next_order_id()
    venue.add_orders(
        [
            Order(
                order_id=old_root,
                agent_id=17,
                asset_id=7,
                day=0,
                time=0,
                order_type=1,
                quantity=2,
                price=Price(90),
                valid_until=5,
            )
        ]
    )
    venue.step(0)
    deterministic_draws(monkeypatch, quantity=3)
    controller, views = prepare(markets, tick=1)
    dispatch(actor, markets, controller, views)
    assert old_root in venue.order_book.buy_unmatched.order_dict
    assert len(venue._exchange_command_results) == 0
    execute(markets, controller, actor)
    assert old_root not in venue.order_book.buy_unmatched.order_dict
    assert len(venue.order_book.buy_unmatched.order_dict) == 1
    assert venue._exchange_command_results[0].status == "APPLIED"
    controller, views = prepare(markets, tick=2)
    with controller.phase(TickPhase.DECISION), controller.actor(17):
        private = ParticipantViewPublisher.capture(actor, markets, agent_id=17, day=0, tick=2)
        assert len(private.acknowledgements) == 1
        assert private.acknowledgements[0].cancelled_order_ids == (old_root,)
        assert private.orders_for(7)[0].root_order_id != old_root


def test_no_nonpositive_rounded_premium_is_sent(monkeypatch):
    markets = {8: market(8, "option", mark=0, theory=0.001)}
    actor = noise(markets, monkeypatch=monkeypatch, mean_spread=0.0)
    deterministic_draws(monkeypatch)
    controller, views = prepare(markets)
    dispatch(actor, markets, controller, views)
    assert order_fields(markets) == []
    assert actor.option_daily_orders == {}
    assert actor.next_order_id() == OwnedOrderIds(owner_id=17).next_root()


def test_private_parameters_daily_cache_and_snapshot_price_dispersion(monkeypatch):
    markets = {7: market(7)}
    actor = noise(markets, monkeypatch=monkeypatch)
    actor.get_order_mean_volume = Mock(return_value=5.0)
    actor.market_knowledge[7] = SimpleNamespace(expected_volatility=lambda: 0.2)
    actor.volume_regime = SimpleNamespace(factor=lambda day, asset_id: 1.5)
    for tick, price in [(0, 100), (1, 200)]:
        markets[7].last_traded_price = Price(price)
        controller, views = prepare(markets, tick=tick)
        with controller.phase(TickPhase.DECISION), controller.actor(17):
            (params,) = TradingParametersPublisher.capture(
                actor, markets, views, asset_ids={7}, day=0, tick=tick
            )
            assert params.mean_order_quantity == 5
            assert params.volume_factor == 1.5
            assert params.price_std == pytest.approx(price * 0.2 * 0.1)
    actor.get_order_mean_volume.assert_called_once()


def test_inactive_market_is_not_traded_and_managed_legacy_path_is_disabled(monkeypatch):
    markets = {7: market(7), 8: market(8)}
    actor = noise(markets, monkeypatch=monkeypatch)
    markets[8].status = "expired"
    controller, views = prepare(markets)
    deterministic_draws(monkeypatch, quantity=3)
    dispatch(actor, markets, controller, views)
    assert {row[0] for row in order_fields(markets)} == {7}
    other = TickController(day=0, tick=1)
    with other.phase(TickPhase.PREPARATION):
        pass
    with other.phase(TickPhase.DECISION), other.actor(17):
        with pytest.raises(RuntimeError, match="must use MarketGateway"):
            StandaloneActions.run(actor, 1)


def test_simulator_dispatches_migrated_noise_agent(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    markets = {7: market(7)}
    actor = noise(markets, monkeypatch=monkeypatch)
    actor.get_order_mean_volume = Mock(return_value=20.0)
    actor.take_action = Mock(wraps=actor.take_action)
    actor.record_valuation = Mock()
    deterministic_draws(monkeypatch, quantity=3)
    sim = object.__new__(Simulator)
    sim.day = 0
    sim.current_time = 0
    sim.sim_time = 40
    sim.markets = markets
    sim.agents = {17: actor}
    sim.lob_plot_interval = 10
    sim.step()
    actor.take_action.assert_called_once()
    assert sim.current_time == 1
    assert len(order_fields(markets)) == 1
    assert order_fields(markets)[0][4] == 3
    actor.record_valuation.assert_called_once_with(current_time=0)


def test_fundamental_signal_is_private_and_not_a_public_market_mark(monkeypatch):
    markets = {7: market(7)}
    actor = noise(markets, monkeypatch=monkeypatch)
    actor.fundamental_return_regime = SimpleNamespace(symbols={"A7"}, value=Mock(return_value=120))
    actor.fundamental_initial_prices = {"A7": 100.0}
    actor.get_order_mean_volume = Mock(return_value=20.0)
    actor.mean_spread = Price(0)
    deterministic_draws(monkeypatch, quantity=3)
    controller, views = prepare(markets)
    original = actor.take_action
    seen = []

    def capture(**kwargs):
        seen.extend(kwargs["participant_view"].trading_parameters)
        original(**kwargs)

    actor.take_action = capture
    dispatch(actor, markets, controller, views)
    assert seen[0].fundamental_price == 120.0
    assert views[7].last_traded_price == Decimal(100)
    assert views[7].theoretical_price is None
    assert not hasattr(views[7], "fundamental_price")
    assert order_fields(markets)[0][3] == Price(120)


def test_zero_activity_skips_eager_stock_sizing(monkeypatch):
    markets = {7: market(7)}
    actor = noise(markets, monkeypatch=monkeypatch, lam=0.0, volume_fraction=0.1)
    actor.get_order_mean_volume = Mock(side_effect=AssertionError("Unexpected sizing"))
    controller, views = prepare(markets)
    dispatch(actor, markets, controller, views)
    assert order_fields(markets) == []
    actor.get_order_mean_volume.assert_not_called()
