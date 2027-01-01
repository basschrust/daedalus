"""Exact differential checks for the one-sided HBL index and price-level memory."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from decimal import Decimal
from itertools import accumulate
from random import Random
from struct import pack

import pytest

from marketsim.agent.helpers import hbl_optimizer
from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.agent.helpers.hbl_optimizer import HBLPriceOptimizer
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.market.price import Price


class FullHistoryReference:
    """Independent two-sided reference, retaining the original accumulation order."""

    def __init__(
        self, flow: OrderFlowView, *, grace_period: float, side: int | None = None
    ) -> None:
        self.memory = {
            s: sorted(
                (order for order in flow.orders if order.order_type == s),
                key=lambda order: order.price,
                reverse=s == SELL,
            )
            for s in (BUY, SELL)
        }
        success = {s: defaultdict(float) for s in (BUY, SELL)}
        rejection = {s: defaultdict(float) for s in (BUY, SELL)}
        for order in flow.orders:
            success[-order.order_type][order.price] += order.quantity
            for fill in order.fills:
                success[order.order_type][fill.price] += fill.quantity
            weighted = order.remaining_quantity * min(1.0, (flow.tick - order.tick) / grace_period)
            for cancel in order.cancellations:
                weighted += cancel.quantity * min(1.0, (cancel.tick - order.tick) / grace_period)
            rejection[order.order_type][order.price] += weighted
        self.success = {s: self._prefix(weights) for s, weights in success.items()}
        self.rejection = {s: self._prefix(weights) for s, weights in rejection.items()}

    @staticmethod
    def _prefix(weights: dict) -> tuple:
        pairs = sorted(weights.items())
        return tuple(p for p, _ in pairs), (0.0, *accumulate(w for _, w in pairs))

    @staticmethod
    def _total(index: tuple, price: Decimal, *, at_most: bool) -> float:
        prices, prefix = index
        if at_most:
            return prefix[bisect_right(prices, price)]
        return max(0.0, prefix[-1] - prefix[bisect_left(prices, price)])

    def probability(self, price: Decimal | float, side: int) -> float:
        price = Price(price)
        successful = self._total(self.success[side], price, at_most=side == BUY)
        if successful == 0:
            return 0.0
        rejected = self._total(self.rejection[side], price, at_most=side == SELL)
        return successful / (successful + rejected)

    def order_price_bounds(self, side: int) -> tuple[Decimal, Decimal]:
        prices = self.memory[side]
        if side == BUY:
            return prices[0].price, prices[-1].price
        return prices[-1].price, prices[0].price

    def worst_order(self, side: int) -> tuple[Decimal, float]:
        # Original binary search over the complete sorted order list, including
        # duplicates. The index under test must give the exact same boundary.
        memory = self.memory[side]
        low, high = 0, len(memory)
        while low < high:
            mid = (low + high) // 2
            if self._total(self.success[side], Price(memory[mid].price), at_most=side == BUY) == 0:
                low = mid + 1
            else:
                high = mid
        if low:
            return memory[low - 1].price, 0.0
        return memory[0].price, self.probability(memory[0].price, side)


def make_flow(seed: int, count: int = 150) -> OrderFlowView:
    rng = Random(seed)
    orders = []
    for index in range(count):
        side = BUY if index == 0 else SELL if index == 1 else rng.choice((BUY, SELL))
        # Deliberately duplicate prices and include sub-cent input to exercise
        # Price quantization at the query boundary, not in the evidence index.
        price = Decimal(99950 + rng.randrange(101)) / 1000
        tick = rng.randrange(19)
        quantity = (
            rng.choice((1, 3, 10, 101, 2**53 + 1)) if seed % 7 == 0 else rng.randrange(1, 500)
        )
        filled = rng.randrange(quantity + 1)
        cancelled = rng.randrange(quantity - filled + 1)
        fills = (
            (OrderFlowFill(rng.randrange(tick, 20), price + Decimal("0.001"), filled),)
            if filled
            else ()
        )
        cancellations = (
            (OrderFlowCancellation(rng.randrange(tick, 20), cancelled),) if cancelled else ()
        )
        orders.append(OrderFlowOrder(index + 1, tick, side, price, quantity, fills, cancellations))
    return OrderFlowView(7, 0, 20, 0, 25, tuple(orders))


def assert_float_equal(actual: float, expected: float) -> None:
    assert pack(">d", actual) == pack(">d", expected)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("side", [BUY, SELL])
def test_one_sided_belief_matches_full_history(seed: int, side: int) -> None:
    flow = make_flow(seed)
    grace = (0.1, 2.5, 3.7, 100.0)[seed % 4]
    expected = FullHistoryReference(flow, grace_period=grace)
    actual = HistoricalBelief(flow, grace_period=grace, side=side)
    two_sided = HistoricalBelief(flow, grace_period=grace)
    assert (actual.buy is not None, actual.sell is not None) == (side == BUY, side == SELL)
    for belief in (actual, two_sided):
        # Even cancellation-weight roundoff must match the old prefix exactly.
        for index, reference in (
            (belief.for_side(side).success, expected.success[side]),
            (belief.for_side(side).rejection, expected.rejection[side]),
        ):
            assert index.prices == reference[0]
            assert len(index.prefix) == len(reference[1])
            for observed, wanted in zip(index.prefix, reference[1], strict=True):
                assert_float_equal(observed, wanted)
        assert belief.order_price_bounds(side) == expected.order_price_bounds(side)
        assert belief.worst_order(side) == expected.worst_order(side)
        for price in (Decimal(99), Decimal(101), *(order.price for order in flow.orders)):
            assert_float_equal(belief.probability(price, side), expected.probability(price, side))


@pytest.mark.parametrize("side", [BUY, SELL])
@pytest.mark.parametrize("case", ["arrival", "fill", "cancel", "quantity"])
def test_unused_side_still_validates_entire_lifecycle(side: int, case: str) -> None:
    tick = 3
    fills = ()
    cancellations = ()
    if case == "arrival":
        tick = 5
    elif case == "fill":
        fills = (OrderFlowFill(5, Decimal(100), 1),)
    elif case == "cancel":
        cancellations = (OrderFlowCancellation(5, 1),)
    else:
        fills = (OrderFlowFill(3, Decimal(100), 11),)
    order = OrderFlowOrder(1, tick, -side, Decimal(100), 10, fills, cancellations)
    flow = OrderFlowView(7, 0, 5, 0, 1, (order,))
    with pytest.raises(ValueError):
        HistoricalBelief(flow, grace_period=2.5, side=side)


@pytest.mark.parametrize("side", [BUY, SELL])
def test_all_filled_and_duplicate_price_levels_are_retained(side: int) -> None:
    flow = OrderFlowView(
        7,
        0,
        5,
        0,
        3,
        tuple(
            OrderFlowOrder(i, 0, side, Decimal(price), 1, (OrderFlowFill(1, Decimal(price), 1),))
            for i, price in enumerate(("99", "99", "100", "101", "101"), 1)
        ),
    )
    actual = HistoricalBelief(flow, grace_period=2.5, side=side)
    reference = FullHistoryReference(flow, grace_period=2.5)
    assert actual.order_price_bounds(side) == (Decimal(99), Decimal(101))
    assert actual.worst_order(side) == reference.worst_order(side)
    assert actual.for_side(side).rejection.prefix == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("side", [BUY, SELL])
def test_quotes_match_full_history_reference(monkeypatch: pytest.MonkeyPatch, side: int) -> None:
    optimizer = HBLPriceOptimizer(
        buy_upper_mid_shade=0.99,
        buy_half_shade=0.5,
        sell_upper_mid_shade=0.99,
        sell_half_shade=0.5,
    )
    for seed in range(12):
        # Exercise historical limits inside/outside the spread, crossed
        # historical quotes, locked books, fallback and surplus extrapolation.
        for bid, ask in [(99.5, 99.8), (99.98, 100.02), (100.2, 100.5), (100.0, 100.0)]:
            kwargs = dict(
                side=side,
                flow=make_flow(seed, count=40),
                estimate=Price(100),
                private_value=(seed - 6) / 10,
                best_buy=bid,
                best_ask=ask,
                grace_period=2.5,
            )
            actual = optimizer.optimize(**kwargs)
            with monkeypatch.context() as context:
                context.setattr(hbl_optimizer, "HistoricalBelief", FullHistoryReference)
                expected = optimizer.optimize(**kwargs)
            assert type(actual) is type(expected)
            if actual is not None:
                assert type(actual[0]) is type(expected[0])
                assert_float_equal(float(actual[0]), float(expected[0]))
                assert_float_equal(actual[1], expected[1])


@pytest.mark.parametrize("side", [BUY, SELL])
def test_sequential_fractional_rejections_and_zero_success_boundary(side: int) -> None:
    orders = (
        OrderFlowOrder(
            1,
            0,
            side,
            Decimal("99.00" if side == BUY else "101.00"),
            30,
            cancellations=(OrderFlowCancellation(1, 3), OrderFlowCancellation(3, 5)),
        ),
        OrderFlowOrder(
            2,
            1,
            side,
            Decimal("99.00" if side == BUY else "101.00"),
            30,
            cancellations=(OrderFlowCancellation(1, 7),),
        ),
        OrderFlowOrder(
            3,
            2,
            side,
            Decimal("100.01" if side == BUY else "99.99"),
            30,
            fills=(OrderFlowFill(2, Decimal(100), 3), OrderFlowFill(3, Decimal(100), 7)),
            cancellations=(OrderFlowCancellation(2, 3), OrderFlowCancellation(4, 8)),
        ),
        OrderFlowOrder(4, 0, -side, Decimal(100), 10),
    )
    flow = OrderFlowView(7, 0, 5, 0, 2, orders)
    reference = FullHistoryReference(flow, grace_period=7.3)
    actual = HistoricalBelief(flow, grace_period=7.3, side=side)
    zero_price = orders[0].price
    assert actual.worst_order(side) == reference.worst_order(side) == (zero_price, 0.0)
    for observed, expected in zip(
        actual.for_side(side).rejection.prefix, reference.rejection[side][1], strict=True
    ):
        assert_float_equal(observed, expected)
    for price in (orders[0].price, orders[2].price, Decimal(100)):
        assert_float_equal(actual.probability(price, side), reference.probability(price, side))
