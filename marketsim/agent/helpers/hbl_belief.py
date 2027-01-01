"""HBL belief estimator using only anonymous, completed public order flow."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate

from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.order_flow_view import OrderFlowView
from marketsim.market.price import Price


@dataclass(frozen=True, slots=True)
class _PriceTotals:
    prices: tuple[Decimal, ...]
    prefix: tuple[float, ...]

    @classmethod
    def build(cls, weights: Mapping[Decimal, float]) -> _PriceTotals:
        pairs = sorted(weights.items())
        if not pairs:
            return cls((), (0.0,))
        prices, volumes = zip(*pairs)
        # Keep the original ascending, sequential floating-point prefix sum.
        return cls(prices, (0.0, *accumulate(volumes)))

    def at_most(self, price: Decimal) -> float:
        return self.prefix[bisect_right(self.prices, price)]

    def at_least(self, price: Decimal) -> float:
        return max(0.0, self.prefix[-1] - self.prefix[bisect_left(self.prices, price)])


@dataclass(frozen=True, slots=True)
class _SideEvidence:
    success: _PriceTotals
    rejection: _PriceTotals


@dataclass(frozen=True, slots=True, init=False)
class HistoricalBelief:
    """Volume-weighted success/rejection evidence, indexed from a frozen public history.

    Opposite-side arrivals and actual same-side fills are success evidence.
    Unfilled quantities contribute rejection evidence at their limit price,
    weighted by elapsed exposure (capped by the grace period). A cancellation
    stops the exposure clock; a subsequent order by an unknown participant
    does not. No eventual outcome beyond the snapshot cutoff is used.
    """

    buy: _SideEvidence | None
    sell: _SideEvidence | None

    def __init__(
        self, flow: OrderFlowView, *, grace_period: float, side: int | None = None
    ) -> None:
        if not math.isfinite(grace_period) or grace_period <= 0:
            raise ValueError("HBL grace period must be positive")
        if side is not None and side not in (BUY, SELL):
            raise ValueError("Invalid HBL belief side")
        # A quote needs only one side. The two-sided inspection API remains
        # available, but the decision path does not build unused price indexes.
        sides = (BUY, SELL) if side is None else (side,)
        success = {s: defaultdict(float) for s in sides}
        rejection = {s: defaultdict(float) for s in sides}
        for order in flow.orders:
            if not 0 <= order.tick < flow.tick:
                raise ValueError("HBL order arrival is not historical")
            if order.order_type not in (BUY, SELL):
                raise ValueError("Invalid HBL order side")

            opposite = success.get(-order.order_type)
            own = success.get(order.order_type)
            rejected = rejection.get(order.order_type)
            if opposite is not None:
                opposite[order.price] += order.quantity

            # Validate every lifecycle, including the side we are not quoting.
            # Count fills during the existing traversal, not once more via
            # OrderFlowOrder.remaining_quantity.
            filled = 0
            for fill in order.fills:
                if not order.tick <= fill.tick < flow.tick:
                    raise ValueError("HBL fill is not historical")
                filled += fill.quantity
                if own is not None:
                    own[fill.price] += fill.quantity
            remaining = order.quantity - filled - order.cancelled_quantity
            if remaining < 0:
                raise ValueError("Invalid HBL order lifecycle quantities")

            weighted = (
                remaining * min(1.0, (flow.tick - order.tick) / grace_period)
                if rejected is not None
                else 0.0
            )

            for cancel in order.cancellations:
                if not order.tick <= cancel.tick < flow.tick:
                    raise ValueError("HBL cancellation is not historical")

                if rejected is not None:
                    weighted += cancel.quantity * min(
                        1.0, (cancel.tick - order.tick) / grace_period
                    )

            if rejected is not None:
                rejected[order.price] += weighted

        # Only immutable values leave the builder; the accumulation dictionaries
        # are local to this invocation and cannot leak into a decision worker.
        for name, direction in (("buy", BUY), ("sell", SELL)):
            evidence = (
                _SideEvidence(
                    _PriceTotals.build(success[direction]),
                    _PriceTotals.build(rejection[direction]),
                )
                if direction in sides
                else None
            )
            object.__setattr__(self, name, evidence)

    def for_side(self, side: int) -> _SideEvidence:
        evidence = self.buy if side == BUY else self.sell if side == SELL else None
        if evidence is None:
            raise ValueError("HBL evidence does not contain requested side")
        return evidence

    def order_price_bounds(self, side: int) -> tuple[Decimal, Decimal]:
        """Lowest and highest historical order limit, including filled orders."""
        prices = self.for_side(side).rejection.prices
        return prices[0], prices[-1]

    def _successful(self, price: Decimal, side: int) -> float:
        evidence = self.for_side(side).success
        return evidence.at_most(price) if side == BUY else evidence.at_least(price)

    def probability(self, price: Decimal | float, side: int) -> float:
        price = Price(price)
        successful = self._successful(price, side)
        if successful == 0:
            return 0.0
        evidence = self.for_side(side).rejection
        rejected = evidence.at_least(price) if side == BUY else evidence.at_most(price)
        return successful / (successful + rejected)

    def worst_order(self, side: int) -> tuple[Decimal, float]:
        """Most competitive zero-success point in price-ordered memory.

        The rejection index already contains every distinct order limit.
        Duplicated limits cannot change a zero-success boundary; searching
        the indexed levels avoids sorting all orders a second time.
        """
        prices = self.for_side(side).rejection.prices
        if side == SELL:
            prices = prices[::-1]
        low, high = 0, len(prices)
        while low < high:
            mid = (low + high) // 2
            if self._successful(Price(prices[mid]), side) == 0:
                low = mid + 1
            else:
                high = mid
        if low:
            return prices[low - 1], 0.0
        return prices[0], self.probability(prices[0], side)
