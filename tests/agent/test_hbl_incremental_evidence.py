"""Incremental public evidence must equal a complete rebuild at every tick."""

from dataclasses import replace
from decimal import Decimal
from random import Random
from struct import pack

import pytest

from marketsim.agent.helpers.hbl_belief import HistoricalBelief, IncrementalHistoricalBelief
from marketsim.agent.helpers.hbl_optimizer import HBLPriceOptimizer
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.market.market_data.shared_observations import HBLBeliefCache, SharedObservations
from marketsim.market.price import Price
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.utils.phase_timings import PhaseTimings
from tests.agent.test_hbl_belief_optimization import FullHistoryReference


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("grace", (0.1, 2.5, 3.7, 100.0))
def test_sliding_windows_match_every_prefix_and_quote(seed: int, grace: float) -> None:
    rng = Random(seed)
    cache = IncrementalHistoricalBelief(day=3, asset_id=7, grace_period=grace)
    optimizer = HBLPriceOptimizer(
        buy_upper_mid_shade=0.99,
        buy_half_shade=0.5,
        sell_upper_mid_shade=0.99,
        sell_half_shade=0.5,
    )
    sequence = 0
    orders: list[OrderFlowOrder] = []
    for tick in range(1, 41):
        # Each completed tick exposes new arrivals, and may update old orders.
        # Remove whole historical ticks, including some first-seen price keys.
        start_tick = max(0, tick - 8 - (tick % 3))
        orders = [order for order in orders if order.tick >= start_tick]
        for side in (BUY, SELL, rng.choice((BUY, SELL))):
            sequence += 1
            orders.append(
                OrderFlowOrder(
                    sequence,
                    tick - 1,
                    side,
                    Decimal(rng.choice(("99.9", "100.00", "100.0", "100.1"))),
                    rng.choice((1, 3, 10, 101, 2**53 + 1)),
                )
            )
        for index in rng.sample(range(len(orders)), min(5, len(orders))):
            order = orders[index]
            if not order.remaining_quantity:
                continue
            quantity = rng.randint(1, order.remaining_quantity)
            if rng.randrange(2):
                orders[index] = replace(
                    order,
                    fills=order.fills + (OrderFlowFill(tick - 1, order.price, quantity),),
                )
            else:
                orders[index] = replace(
                    order,
                    cancellations=order.cancellations
                    + (OrderFlowCancellation(tick - 1, quantity),),
                )
        flow = OrderFlowView(7, 3, tick, start_tick, 25 + tick, tuple(orders))
        actual = cache.capture(flow)
        expected = HistoricalBelief(flow, grace_period=grace)
        assert PrivateObservationTransport._exact_equal(actual, expected)
        reference = FullHistoryReference(flow, grace_period=grace)
        for side in (BUY, SELL):
            evidence = actual.for_side(side)
            for index, wanted in (
                (evidence.success, reference.success[side]),
                (evidence.rejection, reference.rejection[side]),
            ):
                assert tuple(p.as_tuple() for p in index.prices) == tuple(
                    p.as_tuple() for p in wanted[0]
                )
                assert tuple(pack("!d", p) for p in index.prefix) == tuple(
                    pack("!d", p) for p in wanted[1]
                )
            for price in (Decimal("99.8"), Decimal("100.0"), Decimal("100.2")):
                assert pack("!d", actual.probability(price, side)) == pack(
                    "!d", reference.probability(price, side)
                )
            args = dict(
                side=side,
                flow=flow,
                estimate=Price(100),
                private_value=(seed - 3) / 10,
                best_buy=99.9,
                best_ask=100.1,
                grace_period=grace,
            )
            assert PrivateObservationTransport._exact_equal(
                optimizer.optimize(**args, belief=actual), optimizer.optimize(**args)
            )
        # No evicted lifecycle objects are retained by the incremental builder.
        assert cache._orders is flow.orders
        assert set(cache._entries) == {id(order) for order in flow.orders}


def test_clock_dependent_weights_settle_and_immutable_belief_can_be_reused() -> None:
    orders = (
        OrderFlowOrder(
            1,
            0,
            BUY,
            Decimal("100.00"),
            30,
            cancellations=(OrderFlowCancellation(0, 3), OrderFlowCancellation(1, 5)),
        ),
        OrderFlowOrder(
            2,
            0,
            SELL,
            Decimal("100.0"),
            5,
            fills=(OrderFlowFill(1, Decimal("100.0"), 5),),
        ),
    )
    flow = OrderFlowView(7, 0, 2, 0, 25, orders)
    cache = IncrementalHistoricalBelief(day=0, asset_id=7, grace_period=3.7)
    before = cache.capture(flow)
    aging = cache.capture(replace(flow, tick=3))
    assert not PrivateObservationTransport._exact_equal(before, aging)
    capped = cache.capture(replace(flow, tick=4))
    assert cache.capture(replace(flow, tick=5)) is capped
    assert PrivateObservationTransport._exact_equal(
        capped, HistoricalBelief(replace(flow, tick=5), grace_period=3.7)
    )
    # Equal Decimal prices with different representations, or a new object
    # with a changed lifecycle, must not reuse a stale contribution.
    changed = replace(
        flow,
        tick=6,
        orders=(
            replace(
                orders[0], price=Decimal("100.0"), fills=(OrderFlowFill(5, Decimal("100.00"), 3),)
            ),
            orders[1],
        ),
    )
    actual = cache.capture(changed)
    assert actual is not capped
    assert PrivateObservationTransport._exact_equal(
        actual, HistoricalBelief(changed, grace_period=3.7)
    )


@pytest.mark.parametrize("kind", ("arrival", "side", "fill", "cancel", "quantity"))
def test_invalid_replacement_does_not_commit_partial_cache(kind: str) -> None:
    order = OrderFlowOrder(1, 0, BUY, Decimal(100), 10)
    flow = OrderFlowView(7, 0, 1, 0, 25, (order,))
    cache = IncrementalHistoricalBelief(day=0, asset_id=7, grace_period=2.5)
    before = cache.capture(flow)
    changes = {
        "arrival": {"tick": 2},
        "side": {"order_type": 0},
        "fill": {"fills": (OrderFlowFill(2, Decimal(100), 1),)},
        "cancel": {"cancellations": (OrderFlowCancellation(2, 1),)},
        "quantity": {"fills": (OrderFlowFill(1, Decimal(100), 11),)},
    }
    invalid = replace(flow, tick=2, orders=(order, replace(order, **changes[kind])))
    with pytest.raises(ValueError) as error:
        cache.capture(invalid)
    with pytest.raises(ValueError, match=str(error.value)):
        HistoricalBelief(invalid, grace_period=2.5)
    assert cache.tick == 1
    assert cache._belief is before
    assert cache._orders is flow.orders
    assert set(cache._entries) == {id(order)}
    for wrong in (flow, replace(flow, tick=2, day=1), replace(flow, tick=2, asset_id=8)):
        with pytest.raises(RuntimeError, match="newer window"):
            cache.capture(wrong)
    later = replace(flow, tick=2)
    assert PrivateObservationTransport._exact_equal(
        cache.capture(later), HistoricalBelief(later, grace_period=2.5)
    )


def test_session_cache_isolated_by_asset_policy_eligibility_and_tick() -> None:
    flow = OrderFlowView(
        7,
        0,
        4,
        0,
        25,
        (OrderFlowOrder(1, 0, BUY, Decimal(99), 5), OrderFlowOrder(2, 0, SELL, Decimal(101), 7)),
    )
    session = HBLBeliefCache(day=0)
    timings = PhaseTimings(enabled=True)
    shared = SharedObservations(day=0, tick=4, hbl_cache=session, timings=timings)
    first = shared.hbl_evidence(flow, lookback=25, grace_period=2.5)
    assert shared.hbl_evidence(flow, lookback=25, grace_period=2.5) is first
    different_grace = shared.hbl_evidence(flow, lookback=25, grace_period=7.5)
    different_window = shared.hbl_evidence(flow, lookback=10, grace_period=2.5)
    different_asset = shared.hbl_evidence(replace(flow, asset_id=8), lookback=25, grace_period=2.5)
    assert len(session._windows) == 4
    for other in (different_grace, different_window, different_asset):
        assert other.belief is not first.belief
    assert timings._stats["decision.observations.hbl_evidence.belief"].calls == 4
    with pytest.raises(RuntimeError, match="Conflicting"):
        shared.hbl_evidence(replace(flow), lookback=25, grace_period=2.5)
    flow = replace(flow, tick=5)
    next_tick = SharedObservations(day=0, tick=5, hbl_cache=session)
    second = next_tick.hbl_evidence(flow, lookback=25, grace_period=2.5)
    assert second is not first and second.tick == 5
    assert second.belief is first.belief
    assert (
        next_tick.hbl_evidence(flow, lookback=10, grace_period=2.5, book_eligible=False).belief
        is None
    )
    assert next_tick.hbl_evidence(flow, lookback=30, grace_period=2.5).belief is None
    # Once a policy has been absent for a tick, its previous window is evicted.
    flow = replace(flow, tick=6)
    third = SharedObservations(day=0, tick=6, hbl_cache=session).hbl_evidence(
        flow, lookback=25, grace_period=2.5
    )
    assert third.belief is second.belief
    assert len(session._windows) == 1
    # A gap is a cold rebuild, not a reuse of another observation clock.
    flow = replace(flow, tick=8)
    fourth = SharedObservations(day=0, tick=8, hbl_cache=session).hbl_evidence(
        flow, lookback=25, grace_period=2.5
    )
    assert fourth.belief is not third.belief
    assert PrivateObservationTransport._exact_equal(fourth.belief, third.belief)
    with pytest.raises(RuntimeError, match="another session"):
        SharedObservations(day=1, tick=0, hbl_cache=session)
    with pytest.raises(RuntimeError, match="newer tick"):
        session.capture(replace(flow, tick=7), lookback=25, grace_period=2.5)
