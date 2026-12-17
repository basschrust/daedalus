"""Anonymous order-level public history, cut off before the decision tick."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class OrderFlowFill:
    tick: int
    price: Decimal
    quantity: int


@dataclass(frozen=True, slots=True)
class OrderFlowCancellation:
    tick: int
    quantity: int


@dataclass(frozen=True, slots=True)
class OrderFlowOrder:
    """One actual arrival with completed lifecycle observations.

    sequence is a dense exchange-local arrival ordinal, NOT an internal order ID
    (the latter encodes its owner's identity). Split descendants are aggregated
    into their original arrival; no participant or counterparty IDs are exposed.
    """

    sequence: int
    tick: int
    order_type: int
    price: Decimal
    quantity: int
    fills: tuple[OrderFlowFill, ...] = ()
    cancellations: tuple[OrderFlowCancellation, ...] = ()

    @property
    def executed_quantity(self) -> int:
        return sum(fill.quantity for fill in self.fills)

    @property
    def cancelled_quantity(self) -> int:
        return sum(cancel.quantity for cancel in self.cancellations)

    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.executed_quantity - self.cancelled_quantity


@dataclass(frozen=True, slots=True)
class OrderFlowView:
    """Arrival window anchored to the last N completed executions.

    All observed event ticks are strictly earlier than the decision tick. The market book snapshot can also
    reflect venue-driven expiry in PREPARATION of the current tick.
    """

    asset_id: int
    day: int
    tick: int
    start_tick: int
    execution_count: int
    orders: tuple[OrderFlowOrder, ...]
