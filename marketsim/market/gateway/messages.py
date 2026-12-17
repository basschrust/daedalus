"""Immutable participant-to-exchange messages. No mutable matching Order leaves a gateway."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from marketsim.market.fourheap.exchange_events import Command
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import order_owner, root_order_id


@dataclass(frozen=True, slots=True, kw_only=True)
class OrderInstruction:
    agent_id: int
    asset_id: int
    day: int
    time: int
    order_id: int
    order_type: int
    quantity: int
    price: Decimal
    valid_until: int | None = None

    def __post_init__(self) -> None:
        for name in ("agent_id", "asset_id", "day", "time", "order_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            order_owner(self.order_id) != self.agent_id
            or root_order_id(self.order_id) != self.order_id
        ):
            raise ValueError("Instruction requires a root order ID owned by the submitting agent")
        if type(self.order_type) is not int or self.order_type not in (-1, 1):
            raise ValueError("order_type must be BUY (1) or SELL (-1)")
        if type(self.quantity) is not int or not 0 < self.quantity < 1 << 31:
            raise ValueError("Quantity must be a positive INTEGER")
        try:
            price = Decimal(str(self.price))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("Invalid order price") from exc
        if not price.is_finite() or price <= 0:
            raise ValueError("Order price must be positive and finite")
        price = Decimal(Price(price))
        if not price.is_finite() or price <= 0:
            raise ValueError("Rounded order price must be positive and finite")
        object.__setattr__(self, "price", price)
        if self.valid_until is not None and (
            type(self.valid_until) is not int or self.valid_until < self.time
        ):
            raise ValueError("Validity must not precede the arrival tick")


Instruction = OrderInstruction | Command


@dataclass(frozen=True, slots=True)
class SubmissionReceipt:
    """Local acceptance only: not a venue acknowledgement, fill or guarantee."""

    agent_id: int
    asset_id: int
    day: int
    arrival_tick: int
    instruction_id: int | str
    status: str = "BUFFERED"
