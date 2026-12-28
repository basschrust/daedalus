"""Backend-neutral, session-local resting book replication messages."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order

BookPhase = Literal["prepare", "match"]


@dataclass(frozen=True, slots=True)
class RestingOrderChanges:
    """Net changes since the previous drain, in book traversal order.

    Removals precede upserts. An ID in both is a remove/reinsert, so it
    moves to the end of its side's insertion order. Existing upserts
    retain their position. Transient orders never have to cross IPC.
    """

    removed_ids: tuple[int, ...]
    upserts: tuple[Order, ...]


@dataclass(frozen=True, slots=True)
class RestingBookDelta:
    """One complete preparation or execution boundary, not a matching book."""

    asset_id: int
    day: int
    tick: int
    phase: BookPhase
    changes: RestingOrderChanges
    order_count: int
    best_bid: Decimal | float
    best_ask: Decimal | float


class RestingOrderJournal:
    """One consumer of changes to a resting-book side.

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
