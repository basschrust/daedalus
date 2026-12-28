"""Derived owner-partitioned resting observations; never a matching ledger."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from marketsim.market.fourheap.exchange_events import OwnOrderObservation
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from marketsim.market.execution.matching import MatchingBook
    from marketsim.market.execution.remote_book import RemoteBook


class RestingObservationIndex:
    """One reader of the book's existing mutation journal per market/session.

    The first drain seeds the index. Subsequent drains contain only net
    mutations since the previous decision barrier (matching and expiry).
    No mutable Order or peer partition escapes the instrument.
    """

    def __init__(self, *, book: MatchingBook | RemoteBook, day: int) -> None:
        self.book = book
        self.day = day
        self.tick: int | None = None
        self._owners: dict[int, int] = {}
        self._orders: dict[int, dict[int, OwnOrderObservation]] = defaultdict(dict)
        self._sorted: dict[int, tuple[tuple[OwnOrderObservation, ...], int | None]] = {}
        book.start_resting_replication()

    def refresh(self, *, tick: int) -> None:
        if self.tick == tick:
            return
        if self.tick is not None and tick < self.tick:
            raise RuntimeError("Resting observation clock moved backwards")
        changes = self.book.drain_resting_changes()
        for identity in changes.removed_ids:
            self._remove(order_id=identity)
        for order in changes.upserts:
            # A changed root/remainder is replaced, never modified in place.
            self._remove(order_id=order.order_id)
            if order.quantity > 0:
                owner = order.agent_id
                self._owners[order.order_id] = owner
                self._orders[owner][order.order_id] = OwnOrderObservation.from_order(
                    order, awaiting_arrival=False
                )
                self._sorted.pop(owner, None)
        self.tick = tick

    def _remove(self, *, order_id: int) -> None:
        owner = self._owners.pop(order_id, None)
        if owner is not None:
            orders = self._orders[owner]
            del orders[order_id]
            if not orders:
                del self._orders[owner]
            self._sorted.pop(owner, None)

    def for_owner(self, *, agent_id: int, tick: int) -> tuple[OwnOrderObservation, ...]:
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != self.day:
            raise RuntimeError("Resting observations require their owner's managed session")
        self.refresh(tick=tick)
        return self._visible(agent_id=agent_id, tick=tick)

    def owner_partitions(self, *, tick: int) -> dict[int, tuple[OwnOrderObservation, ...]]:
        """Sparse exchange-side publication; never accessible in an actor scope."""
        context = TickContext.require_coordinator_decision(tick=tick)
        if context.day != self.day:
            raise RuntimeError("Resting observations belong to another session")
        self.refresh(tick=tick)
        return {
            owner: visible
            for owner in self._orders
            if (visible := self._visible(agent_id=owner, tick=tick))
        }

    def _visible(self, *, agent_id: int, tick: int) -> tuple[OwnOrderObservation, ...]:
        cached = self._sorted.get(agent_id)
        if cached is None:
            orders = self._orders.get(agent_id)
            if not orders:
                return ()
            result = tuple(orders[identity] for identity in sorted(orders))
            earliest_expiry = min(
                (order.valid_until for order in result if order.valid_until is not None),
                default=None,
            )
            cached = (result, earliest_expiry)
            self._sorted[agent_id] = cached
        result, earliest_expiry = cached
        # The venue normally removes expired orders during preparation.
        # Preserve the old observation filter even if an expiry remains live.
        if earliest_expiry is None or earliest_expiry >= tick:
            return result
        return tuple(
            order for order in result if order.valid_until is None or order.valid_until >= tick
        )
