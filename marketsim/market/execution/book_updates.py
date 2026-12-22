"""Backend-neutral, session-local resting book replication messages."""

from __future__ import annotations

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
