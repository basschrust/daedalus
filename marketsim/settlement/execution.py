"""Detached instructions for financially settling completed exchange fills.

These are transient messages, not another execution ledger. The exchange's
canonical one-row-per-match audit and order lineage remain authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import MatchedOrder
    from marketsim.market.instruments.security import Security


@dataclass(frozen=True, slots=True, kw_only=True)
class SettlementTerms:
    asset_id: int
    instrument_class: str
    currency: str
    multiplier: Decimal
    margin_rate: Decimal

    @classmethod
    def from_market(cls, *, market: Security) -> SettlementTerms:
        kind = market.instrument_class
        return cls(
            asset_id=market.asset_id,
            instrument_class=kind,
            currency=market.currency,
            multiplier=(
                Decimal(str(market.multiplier)) if kind in ("future", "option") else Decimal(1)
            ),
            margin_rate=Decimal(str(market.margin_rate)) if kind == "future" else Decimal(0),
        )

    def __post_init__(self) -> None:
        if type(self.asset_id) is not int or self.asset_id < 0:
            raise ValueError("Invalid settlement asset identity")
        if type(self.instrument_class) is not str or self.instrument_class not in (
            "stock",
            "etf",
            "future",
            "option",
        ):
            raise ValueError(f"Unsupported settlement instrument: {self.instrument_class}")
        if type(self.currency) is not str or not self.currency:
            raise ValueError("Settlement requires a currency")
        if (
            type(self.multiplier) is not Decimal
            or not self.multiplier.is_finite()
            or self.multiplier <= 0
            or type(self.margin_rate) is not Decimal
            or not self.margin_rate.is_finite()
            or self.margin_rate < 0
        ):
            raise ValueError("Invalid settlement multiplier or margin rate")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionLeg:
    day: int
    tick: int
    asset_id: int
    agent_id: int
    order_id: int
    counterparty_order_id: int
    side: int
    quantity: int
    price: Decimal

    @classmethod
    def from_match(cls, *, matched_order: MatchedOrder) -> ExecutionLeg:
        order = matched_order.order
        return cls(
            day=matched_order.day,
            tick=matched_order.time,
            asset_id=order.asset_id,
            agent_id=order.agent_id,
            order_id=order.order_id,
            counterparty_order_id=order.matched_with,
            side=order.order_type,
            quantity=int(order.quantity),
            price=Decimal(matched_order.price),
        )

    def __post_init__(self) -> None:
        for value in (
            self.day,
            self.tick,
            self.asset_id,
            self.agent_id,
            self.order_id,
            self.counterparty_order_id,
        ):
            if type(value) is not int or value < 0:
                raise ValueError(
                    "Execution identities and logical time must be nonnegative integers"
                )
        if self.order_id == self.counterparty_order_id:
            raise ValueError("A match requires distinct order IDs")
        if (
            type(self.side) is not int
            or self.side not in (-1, 1)
            or type(self.quantity) is not int
            or self.quantity <= 0
        ):
            raise ValueError("Invalid executed side or quantity")
        if type(self.price) is not Decimal or not self.price.is_finite() or self.price <= 0:
            raise ValueError("Execution price must be positive finite Decimal")


@dataclass(frozen=True, slots=True, kw_only=True)
class SettlementBatch:
    day: int
    tick: int
    terms: SettlementTerms
    legs: tuple[ExecutionLeg, ...]

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.day, self.tick)):
            raise ValueError("Invalid settlement batch logical time")
        if type(self.terms) is not SettlementTerms or type(self.legs) is not tuple:
            raise TypeError("Settlement batch must contain detached terms and a tuple of fills")
        by_order: dict[int, ExecutionLeg] = {}
        for leg in self.legs:
            if type(leg) is not ExecutionLeg or (leg.day, leg.tick, leg.asset_id) != (
                self.day,
                self.tick,
                self.terms.asset_id,
            ):
                raise ValueError("Settlement leg belongs to another market or tick")
            if leg.order_id in by_order:
                raise ValueError("Duplicate settlement leg in batch")
            by_order[leg.order_id] = leg
        # A self-trade is valid: two distinct order IDs may have the same owner.
        # Never settle a one-sided or inconsistent match.
        for leg in self.legs:
            peer = by_order.get(leg.counterparty_order_id)
            if peer is None or (
                peer.counterparty_order_id != leg.order_id
                or peer.side != -leg.side
                or peer.quantity != leg.quantity
                or peer.price != leg.price
            ):
                raise ValueError("Unbalanced or inconsistent execution counterparties")
