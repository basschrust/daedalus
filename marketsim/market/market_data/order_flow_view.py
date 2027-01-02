"""Anonymous order-level public history, cut off before the decision tick."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from marketsim.market.order_side import BUY, SELL

if TYPE_CHECKING:
    from marketsim.agent.helpers.hbl_belief import HistoricalBelief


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

    @property
    def has_both_sides(self) -> bool:
        return any(order.order_type == BUY for order in self.orders) and any(
            order.order_type == SELL for order in self.orders
        )


@dataclass(frozen=True, slots=True)
class HBLBeliefView:
    """Immutable public evidence, identified by its exact window and policy.

    No positions, private values, chosen sides or order decisions are stored.
    A missing belief is an explicit fallback observation (unusable book or
    insufficient two-sided history), not a missing market subscription.
    Raw order flow remains independently available to subscribed strategies.
    """

    asset_id: int
    day: int
    tick: int
    start_tick: int
    execution_count: int
    lookback: int
    grace_period: float
    belief: HistoricalBelief | None

    def require_policy(self, *, day: int, tick: int, lookback: int, grace_period: float) -> None:
        if (
            (self.day, self.tick, self.lookback, self.grace_period)
            != (day, tick, lookback, grace_period)
            or not 0 <= self.start_tick <= tick
            or self.execution_count < 0
            or (
                self.belief is not None
                and (
                    self.execution_count < lookback
                    or self.belief.buy is None
                    or self.belief.sell is None
                )
            )
        ):
            raise ValueError("Shared HBL evidence disagrees with observation or policy")

    def require_flow(self, flow: OrderFlowView, *, lookback: int, grace_period: float) -> None:
        if (
            self.asset_id,
            self.day,
            self.tick,
            self.start_tick,
            self.execution_count,
            self.lookback,
            self.grace_period,
        ) != (
            flow.asset_id,
            flow.day,
            flow.tick,
            flow.start_tick,
            flow.execution_count,
            lookback,
            grace_period,
        ):
            raise ValueError("Shared HBL evidence disagrees with observation or policy")
