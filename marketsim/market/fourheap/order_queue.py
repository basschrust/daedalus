from __future__ import annotations

import heapq
import math
from copy import copy
from decimal import Decimal
from typing import TYPE_CHECKING

from marketsim.market.execution.book_updates import RestingOrderChanges
from marketsim.market.fourheap.order import MatchedOrder

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order
    from marketsim.market.price import Price


class _RestingOrderJournal:
    """Enabled only on worker-owned unmatched queues.

    Track net mutations, not full order snapshots. Published membership
    distinguishes a real deletion from an arrival filled in the same phase.
    The insertion-ordered dirty map reproduces remove/reinsert ordering.
    """

    def __init__(self, *, orders: dict[int, Order]) -> None:
        self._published: set[int] = set()
        self._removed: dict[int, None] = {}
        self._dirty: dict[int, None] = dict.fromkeys(orders)

    def upsert(self, *, order_id: int) -> None:
        self._dirty[order_id] = None

    def remove(self, *, order_id: int) -> None:
        self._dirty.pop(order_id, None)
        if order_id in self._published:
            self._published.remove(order_id)
            self._removed[order_id] = None

    def drain(self, *, orders: dict[int, Order]) -> RestingOrderChanges:
        changes = RestingOrderChanges(
            removed_ids=tuple(self._removed),
            # Only changed live entries are copied. The resulting order values
            # must not alias later book mutations, even for an in-process caller.
            upserts=tuple(copy(orders[identity]) for identity in self._dirty),
        )
        self._published.update(self._dirty)
        self._removed.clear()
        self._dirty.clear()
        return changes


class OrderQueue:
    def __init__(self, is_max_heap: bool = False, is_matched: bool = False) -> None:
        self.is_max_heap = is_max_heap
        self.is_matched = is_matched

        self.size = 0
        self.heap = []
        self.order_dict = {}
        self.deleted_ids = set()
        self._resting_journal: _RestingOrderJournal | None = None

    def start_resting_replication(self) -> None:
        if self.is_matched or self._resting_journal is not None:
            raise RuntimeError("Resting replication requires an untracked unmatched queue")
        self._resting_journal = _RestingOrderJournal(orders=self.order_dict)

    def drain_resting_changes(self) -> RestingOrderChanges:
        if self._resting_journal is None:
            raise RuntimeError("Resting replication has not started")
        return self._resting_journal.drain(orders=self.order_dict)

    def add_order(
        self,
        order: Order,
        executed_price: Price | None = None,
        executed_mode: str | None = None,
        matched_with: int | None = None,
    ) -> None:
        price = order.price if not self.is_max_heap else -order.price
        order_id = order.order_id
        if self.contains(order_id):
            self.order_dict[order_id].merge_order(order.quantity)
            # this may be a problem if we want to merge with order already executed
            # so - in unmatched heaps - no problem
            # - in matched heaps - well, in continuous mode there should not be such a situation?
            if self.is_matched:
                raise  # to confirm that for matched it never happens, but somehow for not matched it doesn't happen either
        else:
            heapq.heappush(self.heap, (price, order.order_id))
            self.order_dict[order.order_id] = order
            if self.is_matched:
                assert order.executed_price is None, (
                    f"Order {order.order_id} already executed at {order.executed_price}"
                )
                assert order.matched_with is None, (
                    f"Order {order.order_id} already matched with {order.matched_with}"
                )
            if self.is_matched:
                order.executed_price = (
                    executed_price  # hmm, the price from the other side peek which is not
                )
                # available here... so we pass it here :)
                order.executed_mode = executed_mode
                order.matched_with = matched_with
        self.size += order.quantity
        if self._resting_journal is not None:
            self._resting_journal.upsert(order_id=order_id)

    def peek(self) -> Price | float:
        # float is only because of +/- math.inf  Price type covers all finite values
        c = -1 if self.is_max_heap else 1
        # Return infinity if empty
        if self.is_empty() or len(self.heap) == 0:
            return c * math.inf

        # Clean up deleted orders
        try:
            while len(self.heap) > 0 and self.heap[0][1] in self.deleted_ids:
                heapq.heappop(self.heap)
                if len(self.heap) == 0:
                    return c * math.inf
        except IndexError:
            return c * math.inf

        # If we get here, heap should have at least one valid element
        if len(self.heap) == 0:
            return c * math.inf

        return c * self.heap[0][0]

    def peek_order(self) -> Order | None:
        if self.is_empty() or len(self.heap) == 0:
            return None
        # Safely clean up deleted orders
        try:
            while len(self.heap) > 0 and self.heap[0][1] in self.deleted_ids:
                heapq.heappop(self.heap)
            # Check if heap is now empty
            if len(self.heap) == 0:
                return None
            order_id = self.heap[0][1]
            return self.order_dict[order_id]
        except (IndexError, KeyError):
            return None

    def peek_order_id(self) -> float | None:
        if self.is_empty() or len(self.heap) == 0:
            return None
        try:
            return self.heap[0][1]
        except IndexError:
            return None

    def clear(self) -> None:
        if self._resting_journal is not None:
            for order_id in self.order_dict:
                self._resting_journal.remove(order_id=order_id)
        self.heap = []
        self.order_dict = {}
        self.deleted_ids = set()
        self.size = 0

    def market_clear(self, *, current_time: int, price: Price | None = None) -> list[MatchedOrder]:
        # AK TODO: rename to match_orders ?
        if price is not None:
            raise  # to ensure we never pass the price from external var
        if self.is_matched:
            matched_orders = []
            for _, order_id in self.heap:
                if order_id not in self.deleted_ids:
                    order = self.order_dict[order_id]
                    price = (
                        price if price is not None else order.executed_price
                    )  # somehow it didn't work properly before?
                    volume = order.quantity
                    cash = int(volume) * Decimal(price) * order.order_type
                    matched_orders.append(
                        MatchedOrder(
                            price=order.executed_price,
                            cash=cash,
                            volume=volume,
                            day=order.day,
                            time=current_time,
                            order=order,
                        )
                    )
            self.clear()
            return matched_orders
        return []

    def is_empty(self) -> bool:
        return self.size <= 0 or len(self.heap) == 0

    def count(self) -> int:
        return self.size

    def remove(self, order_id: int) -> None:
        if self.contains(order_id):
            self.deleted_ids.add(order_id)
            self.size -= self.order_dict[
                order_id
            ].quantity  # ?? AK - so what does the size contain?
            # is it the size of the queue or the size of the order?
            # the size is the sum of quantities on one side of LOB?

            # Clean up top of heap if needed
            try:
                # Only try to clean up if there are items in the heap
                if len(self.heap) > 0:
                    # Use direct access to heap instead of peek_order which could cause recursion
                    while len(self.heap) > 0 and self.heap[0][1] in self.deleted_ids:
                        heapq.heappop(self.heap)
            except (KeyError, AttributeError, IndexError):
                pass

            # Remove from order dict
            del self.order_dict[order_id]
            if self._resting_journal is not None:
                self._resting_journal.remove(order_id=order_id)

    def contains(self, order_id: int) -> bool:
        return order_id in self.order_dict

    # TODO: mark as deprecated, let's use the pop_best_order only
    def push_to(self) -> Order | None:
        return self.pop_best_order()

    def pop_best_order(self) -> Order | None:
        while self.heap:
            price, order_id = heapq.heappop(self.heap)
            if order_id not in self.deleted_ids:
                order = self.order_dict[order_id]
                self.size -= order.quantity
                del self.order_dict[order.order_id]
                if self._resting_journal is not None:
                    self._resting_journal.remove(order_id=order_id)

                # Make sure the new top of heap is not a removed order
                try:
                    while len(self.heap) > 0 and self.heap[0][1] in self.deleted_ids:
                        heapq.heappop(self.heap)
                except IndexError:
                    pass

                return order
        return None

    def __str__(self) -> str:
        s = ""
        for _, order_id in self.heap:
            if order_id not in self.deleted_ids:
                order = self.order_dict[order_id]
                s += str(order) + "\n"

        return s
