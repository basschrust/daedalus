"""HBL belief estimator using only anonymous, completed public order flow."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate
from typing import NamedTuple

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

        object.__setattr__(self, "buy", self._side_evidence(BUY, success, rejection))
        object.__setattr__(self, "sell", self._side_evidence(SELL, success, rejection))

    @staticmethod
    def _side_evidence(
        side: int,
        success: Mapping[int, Mapping[Decimal, float]],
        rejection: Mapping[int, Mapping[Decimal, float]],
    ) -> _SideEvidence | None:
        # Both builders use the original ascending, sequential prefix sum.
        if side not in success:
            return None
        return _SideEvidence(_PriceTotals.build(success[side]), _PriceTotals.build(rejection[side]))

    @classmethod
    def _from_weights(
        cls,
        *,
        success: Mapping[int, Mapping[Decimal, float]],
        rejection: Mapping[int, Mapping[Decimal, float]],
    ) -> HistoricalBelief:
        belief = object.__new__(cls)
        object.__setattr__(belief, "buy", cls._side_evidence(BUY, success, rejection))
        object.__setattr__(belief, "sell", cls._side_evidence(SELL, success, rejection))
        return belief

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


class _AgingRejection(NamedTuple):
    """Immutable terms needed until a remaining exposure reaches its cap."""

    remaining: int
    cancellation_weights: tuple[float, ...]


# A fixed contribution is just its original float; it needs no further state.
type _OrderEvidence = float | _AgingRejection


class IncrementalHistoricalBelief:
    """Session-local builder for one public market/window/policy.

    Retain only the previous visible window. Immutable order identity proves
    that its lifecycle has not changed; aging remains clock-dependent until
    the rejection is fixed. Each changed belief still aggregates in original
    arrival/fill order. Incremental subtraction of floating totals is unsafe.
    """

    def __init__(self, *, day: int, asset_id: int, grace_period: float) -> None:
        if not math.isfinite(grace_period) or grace_period <= 0:
            raise ValueError("HBL grace period must be positive")
        self.day = day
        self.asset_id = asset_id
        self.grace_period = grace_period
        self.tick = -1
        # Identity-only lookup, never economic ordering. _orders retains
        # strong references, so an address cannot alias a different order.
        self._entries: dict[int, _OrderEvidence] = {}
        self._orders: tuple[OrderFlowOrder, ...] = ()
        self._belief: HistoricalBelief | None = None
        self._fixed = False

    def capture(self, flow: OrderFlowView) -> HistoricalBelief:
        if (flow.day, flow.asset_id) != (self.day, self.asset_id) or flow.tick <= self.tick:
            raise RuntimeError(
                "Incremental HBL evidence requires a newer window in its own session"
            )
        # No changed or aging orders: a fresh observation clock can reuse the
        # entire immutable belief. The enclosing HBLBeliefView is still new.
        if (
            self._fixed
            and self._belief is not None
            and len(flow.orders) == len(self._orders)
            and all(a is b for a, b in zip(flow.orders, self._orders, strict=True))
        ):
            self.tick = flow.tick
            return self._belief

        success = {BUY: defaultdict(float), SELL: defaultdict(float)}
        rejection = {BUY: defaultdict(float), SELL: defaultdict(float)}
        entries: dict[int, _OrderEvidence] = {}
        fixed = True
        previous = self._entries
        grace = self.grace_period
        tick = flow.tick
        for order in flow.orders:
            identity = id(order)
            entry = previous.get(identity)
            side = order.order_type
            if entry is None:
                if not 0 <= order.tick < tick:
                    raise ValueError("HBL order arrival is not historical")
                if side not in (BUY, SELL):
                    raise ValueError("Invalid HBL order side")
            # Success inputs are integers, but the original totals are floats.
            # Do not regroup even these contributions: quantities can exceed
            # the exact integer range of binary64. First-seen Decimal key
            # representations (including scale) must also remain unchanged.
            success[-side][order.price] += order.quantity
            own = success[side]
            if entry is not None:
                for fill in order.fills:
                    own[fill.price] += fill.quantity
                if isinstance(entry, float):
                    weighted = entry
                else:
                    factor = min(1.0, (tick - order.tick) / grace)
                    weighted = entry.remaining * factor
                    # Start with current remaining exposure, then add each
                    # cancellation in original order. Never sum them separately.
                    for contribution in entry.cancellation_weights:
                        weighted += contribution
                    if factor == 1.0:
                        entry = weighted
                    else:
                        fixed = False
            else:
                # A replacement immutable order object means new lifecycle
                # evidence (including price representation). Validate it in
                # the same pass that adds its individual fill contributions.
                filled = 0
                for fill in order.fills:
                    if not order.tick <= fill.tick < tick:
                        raise ValueError("HBL fill is not historical")
                    filled += fill.quantity
                    own[fill.price] += fill.quantity
                remaining = order.quantity - filled
                if order.cancellations:
                    remaining -= order.cancelled_quantity
                if remaining < 0:
                    raise ValueError("Invalid HBL order lifecycle quantities")
                factor = min(1.0, (tick - order.tick) / grace)
                weighted = remaining * factor
                capped = remaining == 0 or factor == 1.0
                weights = []
                for cancel in order.cancellations:
                    if not order.tick <= cancel.tick < tick:
                        raise ValueError("HBL cancellation is not historical")
                    contribution = cancel.quantity * min(1.0, (cancel.tick - order.tick) / grace)
                    weighted += contribution
                    if not capped:
                        weights.append(contribution)
                if capped:
                    entry = weighted
                else:
                    entry = _AgingRejection(remaining, tuple(weights))
                    fixed = False
            entries[identity] = entry
            rejection[side][order.price] += weighted

        belief = HistoricalBelief._from_weights(success=success, rejection=rejection)
        # Commit only after the entire new window has been validated.
        self._entries = entries
        self._orders = flow.orders
        self._fixed = fixed
        self._belief = belief
        self.tick = tick
        return belief
