"""HBL belief estimator using only anonymous, completed public order flow."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate

from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.order_flow_view import OrderFlowOrder, OrderFlowView
from marketsim.market.price import Price


@dataclass(frozen=True, slots=True)
class _PriceTotals:
    prices: tuple[Decimal, ...]
    prefix: tuple[float, ...]

    @classmethod
    def build(cls, weights: Mapping[Decimal, float]) -> _PriceTotals:
        pairs = sorted(weights.items())
        return cls(tuple(p for p, _ in pairs), (0.0, *accumulate(w for _, w in pairs)))

    def at_most(self, price: Decimal) -> float:
        return self.prefix[bisect_right(self.prices, price)]

    def at_least(self, price: Decimal) -> float:
        return max(0.0, self.prefix[-1] - self.prefix[bisect_left(self.prices, price)])


class HistoricalBelief:
    """Volume-weighted success/rejection evidence, indexed once per decision.

    Opposite-side arrivals and actual same-side fills are success evidence.
    Unfilled quantities contribute rejection evidence at their limit price,
    weighted by elapsed exposure (capped by the grace period). A cancellation
    stops the exposure clock; a subsequent order by an unknown participant
    does not. No eventual outcome beyond the snapshot cutoff is used.
    """

    def __init__(self, flow: OrderFlowView, *, grace_period: float) -> None:
        if not math.isfinite(grace_period) or grace_period <= 0:
            raise ValueError("HBL grace period must be positive")
        success = {BUY: defaultdict(float), SELL: defaultdict(float)}
        rejection = {BUY: defaultdict(float), SELL: defaultdict(float)}
        for order in flow.orders:
            if not 0 <= order.tick < flow.tick:
                raise ValueError("HBL order arrival is not historical")
            success[-order.order_type][order.price] += order.quantity
            for fill in order.fills:
                if not order.tick <= fill.tick < flow.tick:
                    raise ValueError("HBL fill is not historical")
                success[order.order_type][fill.price] += fill.quantity
            remaining = order.remaining_quantity
            if remaining < 0:
                raise ValueError("Invalid HBL order lifecycle quantities")
            weighted = remaining * min(1.0, (flow.tick - order.tick) / grace_period)
            for cancel in order.cancellations:
                if not order.tick <= cancel.tick < flow.tick:
                    raise ValueError("HBL cancellation is not historical")
                weighted += cancel.quantity * min(1.0, (cancel.tick - order.tick) / grace_period)
            rejection[order.order_type][order.price] += weighted
        self._success = {side: _PriceTotals.build(weights) for side, weights in success.items()}
        self._rejection = {side: _PriceTotals.build(weights) for side, weights in rejection.items()}

    def _successful(self, price: Decimal, side: int) -> float:
        evidence = self._success[side]
        return evidence.at_most(price) if side == BUY else evidence.at_least(price)

    def probability(self, price: Decimal | float, side: int) -> float:
        price = Price(price)
        successful = self._successful(price, side)
        if successful == 0:
            return 0.0
        evidence = self._rejection[side]
        rejected = evidence.at_least(price) if side == BUY else evidence.at_most(price)
        return successful / (successful + rejected)

    def worst_order(self, memory: Sequence[OrderFlowOrder], side: int) -> tuple[Decimal, float]:
        """Most competitive zero-success point in a price-ordered memory.

        BUY memory is ascending, SELL memory descending. If every point has
        success evidence, use the least competitive point and its belief.
        """
        low, high = 0, len(memory)
        while low < high:
            mid = (low + high) // 2
            if self._successful(Price(memory[mid].price), side) == 0:
                low = mid + 1
            else:
                high = mid
        if low:
            return memory[low - 1].price, 0.0
        return memory[0].price, self.probability(memory[0].price, side)
