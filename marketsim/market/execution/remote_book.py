"""Coordinator-owned read-side projection of a worker-owned matching book."""

from __future__ import annotations

import math
from collections.abc import Iterator
from decimal import Decimal

from marketsim.market.execution.book_updates import BookPhase, RestingBookDelta
from marketsim.market.fourheap.order import Order


class RemoteBook:
    """A session-local replica. Only a validated phase-barrier delta can update it.

    Two insertion-ordered dictionaries preserve the original FourHeap
    traversal (buys then sells) without transmitting unchanged orders,
    sorting, or copying the complete book.
    """

    def __init__(self, *, market_id: int, day: int) -> None:
        self.market_id = market_id
        self.day = day
        self.midprices: dict[int, Decimal | float] = {}
        self._sides: dict[int, dict[int, Order]] = {1: {}, -1: {}}
        self._best_bid: Decimal | float = -math.inf
        self._best_ask: Decimal | float = math.inf
        self._next_tick = 0
        self._next_phase: BookPhase = "prepare"

    def _check_clock(self, *, delta: RestingBookDelta) -> None:
        if (delta.asset_id, delta.day, delta.tick, delta.phase) != (
            self.market_id,
            self.day,
            self._next_tick,
            self._next_phase,
        ):
            raise ValueError("Resting book delta clock or identity disagrees")

    def validate(self, *, delta: RestingBookDelta) -> None:
        """Validate a complete delta without changing the observation replica."""
        self._check_clock(delta=delta)
        buys, sells = self._sides[1], self._sides[-1]
        removed = set(delta.changes.removed_ids)
        if len(removed) != len(delta.changes.removed_ids) or any(
            identity not in buys and identity not in sells for identity in removed
        ):
            raise ValueError("Resting book delta has duplicate or unknown removals")
        buy_count = len(buys) - sum(identity in buys for identity in removed)
        sell_count = len(sells) - sum(identity in sells for identity in removed)
        seen: set[int] = set()
        for order in delta.changes.upserts:
            identity = order.order_id
            if (
                identity in seen
                or type(identity) is not int
                or identity < 0
                or order.asset_id != self.market_id
                or order.day != self.day
                or order.time > delta.tick
                or order.order_type not in (1, -1)
                or order.quantity <= 0
                or order.executed_price is not None
                or order.matched_with is not None
            ):
                raise ValueError("Invalid resting order in book delta")
            seen.add(identity)
            if identity not in removed:
                if identity in self._sides[-order.order_type]:
                    raise ValueError("Resting order changed side without removal")
                if identity in self._sides[order.order_type]:
                    continue
            if order.order_type == 1:
                buy_count += 1
            else:
                sell_count += 1
        if (
            type(delta.order_count) is not int
            or buy_count + sell_count != delta.order_count
            or (buy_count == 0 and delta.best_bid != -math.inf)
            or (sell_count == 0 and delta.best_ask != math.inf)
            or (buy_count > 0 and not (math.isfinite(delta.best_bid) and delta.best_bid > 0))
            or (sell_count > 0 and not (math.isfinite(delta.best_ask) and delta.best_ask > 0))
        ):
            raise ValueError("Resting book delta count or empty-side quotes disagree")

    def publish(self, *, delta: RestingBookDelta, midprice: Decimal | float | None) -> None:
        """Apply a delta already validated at the all-market barrier."""
        self._check_clock(delta=delta)
        for identity in delta.changes.removed_ids:
            if identity in self._sides[1]:
                del self._sides[1][identity]
            else:
                del self._sides[-1][identity]
        for order in delta.changes.upserts:
            self._sides[order.order_type][order.order_id] = order
        self._best_bid = delta.best_bid
        self._best_ask = delta.best_ask
        if midprice is not None:
            self.midprices[delta.tick] = midprice
        if delta.phase == "prepare":
            self._next_phase = "match"
        else:
            self._next_tick += 1
            self._next_phase = "prepare"

    def resting_orders(self, *, side: int | None = None) -> Iterator[Order]:
        if side not in (None, 1, -1):
            raise ValueError("Invalid resting-order side")
        if side in (None, 1):
            yield from self._sides[1].values()
        if side in (None, -1):
            yield from self._sides[-1].values()

    def get_best_bid(self) -> Decimal | float:
        return self._best_bid

    def get_best_ask(self) -> Decimal | float:
        return self._best_ask

    def get_ask_at_volume(self, volume: int) -> Decimal | float:
        return self._price_at_volume(volume=volume, side=-1)

    def get_bid_at_volume(self, volume: int) -> Decimal | float:
        return self._price_at_volume(volume=volume, side=1)

    def _price_at_volume(self, *, volume: int, side: int) -> Decimal | float:
        orders = sorted(
            self.resting_orders(side=side),
            key=lambda order: (-side * order.price, order.order_id),
        )
        cumulative = 0
        for order in orders:
            cumulative += order.quantity
            if cumulative >= volume:
                return -(-order.price) if side == 1 else order.price
        return -side * math.inf
