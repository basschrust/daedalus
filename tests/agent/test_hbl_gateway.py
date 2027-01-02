"""Causal public history, detached beliefs and real HBL gateway dispatch."""

import pickle
from collections import defaultdict
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from marketsim.agent.hbl_agent import HBLAgent
from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.agent.helpers.hbl_optimizer import HBLPriceOptimizer
from marketsim.agent.helpers.rng import logical_tick
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import RegisteredParticipant
from marketsim.market.market_data.order_book_view import OrderBookView, PriceLevel
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.seed import LogicalTimeStreams
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.standalone_actions import StandaloneActions


class ForbiddenAccess:
    def __getattribute__(self, name):
        raise AssertionError(f"Managed HBL accessed live state: {name}")

    def __iter__(self):
        raise AssertionError("Managed HBL iterated live state")

    def __getitem__(self, key):
        raise AssertionError(f"Managed HBL indexed live state: {key}")


def venue():
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = market.short_name = market.symbol = "TEST"
    market.instrument_class = "stock"
    market.currency = "PLN"
    market.reference_price = market.last_traded_price = Price(100)
    market.market_type = "continuous"
    market.logger = Mock()
    market.agents = {i: RegisteredParticipant(agent_id=i, group="peer") for i in (1, 2)}
    market.agent_groups = {"peer", "hbl"}
    market.orders_by_agent_type = {group: defaultdict(int) for group in market.agent_groups}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {
        0: {**dict.fromkeys(("open", "high", "low", "close"), Price(100)), "volume": 0}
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
    market.child_ids = MarketChildIds(7)
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=123, asset_id=7)
    market.record_market_execution = Mock()
    return market


def order(market, actor, tick, *, side, price, quantity, counter=1, valid_until=None):
    allocator = OwnedOrderIds(owner_id=actor)
    for _ in range(counter):
        oid = allocator.next_root()
    return Order(
        order_id=oid,
        agent_id=actor,
        asset_id=market.asset_id,
        day=market.current_day,
        time=tick,
        order_type=side,
        price=Price(price),
        quantity=quantity,
        valid_until=valid_until,
    )


def capture(market, tick, lookback=1):
    return OrderFlowPublisher.capture(market, day=market.current_day, tick=tick, lookback=lookback)


def prepare(market, tick):
    controller = TickController(day=market.current_day, tick=tick)
    with controller.phase(TickPhase.PREPARATION):
        market.prepare_tick(tick)
        views = MappingProxyType(
            {7: MarketViewPublisher.capture(market, day=market.current_day, tick=tick)}
        )
    return controller, views


def scenario(monkeypatch, *, lookback=1):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    market = venue()
    agent = HBLAgent(
        markets=[market],
        repository=Mock(),
        configuration={"L": lookback, "q_max": 100, "pv_var": 0.1},
        group="hbl",
    )
    agent.agent_id = 17
    agent.order_ids = OwnedOrderIds(owner_id=17)
    agent.rng_streams = LogicalTimeStreams(142)
    agent.pv = Mock()
    agent.pv.value_for_exchange.return_value = 0.25
    agent.record_valuation = Mock()
    market.agents[17] = RegisteredParticipant(agent_id=agent.agent_id, group=agent.group)
    # One completed execution, plus a two-sided resting book.
    market.add_orders(
        [
            order(market, 1, 0, side=BUY, price=100, quantity=5),
            order(market, 2, 0, side=SELL, price=100, quantity=5),
            order(market, 1, 0, side=BUY, price=99, quantity=20, counter=2),
            order(market, 2, 0, side=SELL, price=101, quantity=20, counter=2),
        ]
    )
    market.step(0)
    return agent, market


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


def test_partial_fills_and_cancel_are_root_aggregated_and_cutoff_is_strict():
    market = venue()
    bid = order(market, 1, 0, side=BUY, price=100, quantity=10)
    market.add_orders([bid])
    market.step(0)
    market.add_orders([order(market, 2, 1, side=SELL, price=99, quantity=3)])
    market.step(1)
    early = capture(market, 2)
    root = next(o for o in early.orders if o.order_type == BUY)
    assert (root.quantity, root.executed_quantity, root.remaining_quantity) == (10, 3, 7)
    assert root.fills == (OrderFlowFill(1, Decimal(100), 3),)
    market.add_orders([order(market, 2, 2, side=SELL, price=99, quantity=2, counter=2)])
    market.step(2)
    market.submit_command(
        CancelOrder(
            agent_id=1,
            asset_id=7,
            day=0,
            time=3,
            request_id="cancel",
            root_order_id=bid.order_id,
        )
    )
    market.step(3)
    # Reconstruct the past AFTER all the later executions and cancellations.
    assert capture(market, 2) == early
    after = capture(market, 4)
    root = next(o for o in after.orders if o.order_type == BUY)
    assert after.start_tick == 0  # Last execution involved the old root's child.
    assert after.execution_count == 2
    assert (
        root.quantity,
        root.executed_quantity,
        root.cancelled_quantity,
        root.remaining_quantity,
    ) == (10, 5, 5, 0)
    assert root.fills == (OrderFlowFill(1, Decimal(100), 3), OrderFlowFill(2, Decimal(100), 2))
    assert root.cancellations == (OrderFlowCancellation(3, 5),)
    assert pickle.loads(pickle.dumps(after)) == after
    assert not hasattr(root, "agent_id") and not hasattr(root, "order_id")
    with pytest.raises(FrozenInstanceError):
        root.quantity = 1
    assert all(o.tick < after.tick for o in after.orders)


def test_actual_expiry_not_visible_before_its_tick_is_complete():
    market = venue()
    market.add_orders([order(market, 1, 0, side=BUY, price=100, quantity=10, valid_until=0)])
    market.step(0)
    controller, views = prepare(market, 1)
    assert views[7].best_bid is None
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        assert capture(market, 1).orders[0].cancellations == ()
    assert capture(market, 2).orders[0].cancellations == (OrderFlowCancellation(1, 10),)


@pytest.mark.parametrize("peer_first", [False, True])
def test_public_feed_independent_of_pending_instructions_and_shared(peer_first):
    market = venue()
    market.add_orders([order(market, 1, 0, side=BUY, price=100, quantity=10)])
    market.step(0)
    controller, _ = prepare(market, 1)
    baseline = capture(market, 1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1 if peer_first else 2):
            market.add_orders(
                [
                    order(
                        market,
                        1 if peer_first else 2,
                        1,
                        side=SELL,
                        price=1,
                        quantity=999,
                        counter=2,
                    )
                ]
            )
            market.add_orders(
                [
                    order(
                        market,
                        1 if peer_first else 2,
                        4,
                        side=BUY,
                        price=999,
                        quantity=999,
                        counter=3,
                    )
                ]
            )
            first = capture(market, 1)
            # Clear the shared cache and test the actual extraction, not only caching.
            del market._public_order_flow_cache
            uncached = capture(market, 1)
            assert first == uncached == baseline
        with controller.actor(2 if peer_first else 1):
            assert capture(market, 1) is uncached
            with pytest.raises(RuntimeError):
                capture(market, 2)
    # The publisher can operate without even reading the queue object.
    market.event_queue = ForbiddenAccess()
    assert capture(market, 1) == baseline


@pytest.mark.parametrize("side", [BUY, SELL])
def test_belief_uses_partial_execution_and_actual_cancellation_duration(side):
    flow = OrderFlowView(
        7,
        0,
        5,
        0,
        1,
        (
            OrderFlowOrder(
                1,
                0,
                side,
                Decimal(100),
                10,
                (OrderFlowFill(1, Decimal(100), 2),),
                (OrderFlowCancellation(2, 4),),
            ),
            OrderFlowOrder(2, 1, -side, Decimal(100), 2, (OrderFlowFill(1, Decimal(100), 2),)),
        ),
    )
    # Success: 2 opposing arrivals + 2 actual fills. Rejection: 4 remaining
    # at full grace + 4 cancelled after half grace = 6, not all-or-nothing.
    belief = HistoricalBelief(flow, grace_period=4)
    assert belief.probability(100, side) == pytest.approx(4 / 10)
    assert belief.probability(99 if side == BUY else 101, side) == 0
    assert belief.probability(101 if side == BUY else 99, side) == 1
    # Equal-side later arrivals cannot retroactively terminate the first order.
    no_cancel = replace(flow.orders[0], cancellations=())
    later = OrderFlowOrder(3, 4, side, Decimal(90 if side == BUY else 110), 9)
    changed = HistoricalBelief(
        replace(flow, orders=(no_cancel, flow.orders[1], later)), grace_period=4
    )
    assert changed.probability(100, side) == pytest.approx(4 / 12)


def test_belief_rejects_future_outcomes():
    order_view = OrderFlowOrder(1, 0, BUY, Decimal(100), 2, (OrderFlowFill(2, Decimal(100), 1),))
    with pytest.raises(ValueError, match="not historical"):
        HistoricalBelief(OrderFlowView(7, 0, 2, 0, 1, (order_view,)), grace_period=2.5)


@pytest.mark.parametrize("side", [BUY, SELL])
def test_optimizer_uses_only_detached_values(monkeypatch, side):
    _, market = scenario(monkeypatch)
    flow = capture(market, 1)
    optimizer = HBLPriceOptimizer(
        buy_upper_mid_shade=0.99, buy_half_shade=0.5, sell_upper_mid_shade=0.99, sell_half_shade=0.5
    )
    result = optimizer.optimize(
        side=side,
        flow=flow,
        estimate=Price(100),
        private_value=side * 2,
        best_buy=99,
        best_ask=101,
        grace_period=2.5,
    )
    assert result is not None
    price, surplus = result
    assert float(price) > 0 and surplus >= 0
    assert float(price) <= 102 if side == BUY else float(price) >= 98


@pytest.mark.parametrize("lookback", [1, 25])
def test_managed_hbl_order_invariant_to_peer_decision_order(monkeypatch, lookback):
    results = []
    for peer_first in (True, False):
        agent, market = scenario(monkeypatch, lookback=lookback)
        seen = []
        isolate(agent, seen)
        controller, views = prepare(market, 1)
        with controller.phase(TickPhase.DECISION):
            for actor in (1, 17) if peer_first else (17, 1):
                with controller.actor(actor), logical_tick(day=0, tick=1):
                    if actor == 1:
                        market.add_orders(
                            [order(market, 1, 1, side=SELL, price=1, quantity=999, counter=3)]
                        )
                    else:
                        with pytest.raises(RuntimeError, match="must use MarketGateway"):
                            StandaloneActions.run(agent, 1)
                        MarketMessageRouter.dispatch(
                            agent, {7: market}, views, agent_id=17, day=0, tick=1, session_ticks=40
                        )
        pending = [o for o in market.event_queue._scheduled_activities[1] if o.agent_id == 17]
        assert len(pending) == 1
        assert pending[0].quantity == (10 if lookback == 1 else 1)
        results.append(
            (
                pending[0].order_id,
                pending[0].price,
                pending[0].quantity,
                pending[0].order_type,
                seen[0].hbl_evidence,
            )
        )
        assert seen[0].order_flow == ()
        assert len(seen[0].hbl_evidence) == 1
        assert (seen[0].hbl_evidence[0].belief is not None) == (lookback == 1)
    assert results[0] == results[1]


def test_real_simulator_step_dispatches_hbl_and_routes_one_order(monkeypatch):
    from marketsim.simulator.simulator import Simulator

    agent, market = scenario(monkeypatch)
    # Only the HBL participates in this tick's decisions; resting peer quotes
    # from the real exchange remain eligible for matching.
    seen = []
    isolate(agent, seen)
    sim = object.__new__(Simulator)
    sim.agents = StandaloneActions.coordinator_agents(markets={7: market}, actors={17: agent})
    sim.markets = {7: market}
    sim.day = 0
    sim.current_time = 1
    sim.sim_time = 40
    sim.lob_plot_interval = 100
    sim.logger = Mock()
    sim.step()
    assert sim.current_time == 2
    assert len(seen) == 1
    arrived = [
        market._submitted_order_records[oid] for tick, _, oid in market._order_arrivals if tick == 1
    ]
    assert len(arrived) == 1 and arrived[0]["agent_id"] == 17 and arrived[0]["quantity"] == 10
    assert seen[0].order_flow == ()
    (evidence,) = seen[0].hbl_evidence
    historical = capture(market, 1)
    evidence.require_flow(historical, lookback=agent.L, grace_period=agent.grace_period)
    assert evidence.belief == HistoricalBelief(historical, grace_period=agent.grace_period)


@pytest.mark.parametrize("lookback", [1, 25])
def test_standalone_and_managed_hbl_use_same_detached_belief_and_rng(monkeypatch, lookback):
    results = []
    for managed in (False, True):
        agent, market = scenario(monkeypatch, lookback=lookback)
        agent.position[7] = 4
        if managed:
            controller, views = prepare(market, 1)
            with (
                controller.phase(TickPhase.DECISION),
                controller.actor(17),
                logical_tick(day=0, tick=1),
            ):
                MarketMessageRouter.dispatch(
                    agent, {7: market}, views, agent_id=17, day=0, tick=1, session_ticks=40
                )
        else:
            with logical_tick(day=0, tick=1):
                StandaloneActions.run(agent, 1)
        (submitted,) = [
            record
            for record in market._submitted_order_records.values()
            if record["agent_id"] == 17
        ]
        assert agent.pv.value_for_exchange.call_args.args[0] == 4
        results.append(submitted)
    assert results[0] == results[1]


@pytest.mark.parametrize(
    ("bid", "ask", "valuation_calls"),
    [(None, 101, 1), (99, None, 1), (102, 101, 2), (0, 101, 2)],
)
def test_compact_evidence_preserves_unusable_book_fallback(monkeypatch, bid, ask, valuation_calls):
    agent, market = scenario(monkeypatch)
    controller, views = prepare(market, 1)
    book = OrderBookView(
        bids=() if bid is None else (PriceLevel(Decimal(bid), 20, 1),),
        asks=() if ask is None else (PriceLevel(Decimal(ask), 20, 1),),
    )
    views = MappingProxyType({7: replace(views[7], order_book=book)})
    seen = []
    isolate(agent, seen)
    with (
        controller.phase(TickPhase.DECISION),
        controller.actor(17),
        logical_tick(day=0, tick=1),
    ):
        MarketMessageRouter.dispatch(
            agent, {7: market}, views, agent_id=17, day=0, tick=1, session_ticks=40
        )
    assert seen[0].order_flow == ()
    (evidence,) = seen[0].hbl_evidence
    assert evidence.execution_count == 1
    assert evidence.belief is None
    # When both quotes exist the old path evaluated private value once
    # before rejecting the book; preserve even this call sequence.
    assert agent.pv.value_for_exchange.call_count == valuation_calls
    (submitted,) = [
        record for record in market._submitted_order_records.values() if record["agent_id"] == 17
    ]
    assert submitted["quantity"] == 1


def test_public_feed_cache_reset_on_new_session():
    market = venue()
    market.add_orders([order(market, 1, 0, side=BUY, price=100, quantity=10)])
    market.step(0)
    controller, _ = prepare(market, 1)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        old = capture(market, 1)
    market.current_day = 1
    market._submitted_order_records.clear()
    market._order_arrivals.clear()
    market._executions.clear()
    market._order_cancellations.clear()
    market._order_remainders.clear()
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=123, asset_id=7)
    controller, _ = prepare(market, 1)
    with controller.phase(TickPhase.DECISION), controller.actor(1):
        new = capture(market, 1)
    assert new.day == 1 and new.orders == () and new.execution_count == 0
    assert old.day == 0 and len(old.orders) == 1


def test_incremental_flow_matches_full_audit_reconstruction_and_reuses_records() -> None:
    market = venue()
    market.add_orders(
        [
            order(market, 1, 0, side=BUY, price=100, quantity=100),
            order(market, 2, 0, side=SELL, price=110, quantity=7, valid_until=2),
        ]
    )
    market.step(0)
    previous = None
    retained = 0
    for tick in range(1, 10):
        controller, _ = prepare(market, tick)
        with controller.phase(TickPhase.DECISION), controller.actor(1):
            for lookback in (1, 3, 100):
                expected = OrderFlowPublisher._capture(market, day=0, tick=tick, lookback=lookback)
                actual = capture(market, tick, lookback=lookback)
                assert repr(actual) == repr(expected)
            if previous is not None:
                old = {item.sequence: item for item in previous.orders}
                for item in actual.orders:
                    if item.sequence in old and item == old[item.sequence]:
                        assert item is old[item.sequence]
                        retained += 1
            previous = actual
        # Partial matches, book expiry, and new arrivals move the rolling window.
        market.add_orders(
            [
                order(market, 2, tick, side=SELL, price=99, quantity=2, counter=tick + 1),
                order(
                    market,
                    1,
                    tick,
                    side=BUY,
                    price=90,
                    quantity=5,
                    counter=tick + 1,
                    valid_until=tick + 1,
                ),
            ]
        )
        market.step(tick)
    assert retained > 0
