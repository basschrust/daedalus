"""Read-side projection of a worker-owned matching book.

Only live resting orders cross the process boundary, never heaps, tombstones,
agent maps or the session's cumulative audit. This object cannot match orders.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal

from marketsim.market.execution.matching import MatchingBook
from marketsim.market.fourheap.order import Order


@dataclass(frozen=True, slots=True)
class RestingBookFrame:
    orders: tuple[Order, ...]
    best_bid: Decimal | float
    best_ask: Decimal | float

    @staticmethod
    def capture(*, book: MatchingBook) -> RestingBookFrame:
        return RestingBookFrame(
            orders=tuple(book.resting_orders()),
            best_bid=book.get_best_bid(),
            best_ask=book.get_best_ask(),
        )


class RemoteBook:
    """Coordinator-owned observation replica; mutations occur only in workers."""

    def __init__(self, *, market_id: int) -> None:
        self.market_id = market_id
        self.midprices: dict[int, Decimal | float] = {}
        self._frame = RestingBookFrame((), -math.inf, math.inf)

    def publish(
        self, *, frame: RestingBookFrame | None, tick: int, midprice: Decimal | float | None
    ) -> None:
        if frame is not None:
            self._frame = frame
        if midprice is not None:
            self.midprices[tick] = midprice

    def resting_orders(self, *, side: int | None = None) -> Iterator[Order]:
        if side not in (None, 1, -1):
            raise ValueError("Invalid resting-order side")
        return (order for order in self._frame.orders if side is None or order.order_type == side)

    def get_best_bid(self) -> Decimal | float:
        return self._frame.best_bid

    def get_best_ask(self) -> Decimal | float:
        return self._frame.best_ask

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
