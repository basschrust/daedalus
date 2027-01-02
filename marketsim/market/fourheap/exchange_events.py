"""Exchange commands; requests are immutable and identified by the producer.

Order remains the legacy submission event. Commands are scheduled for an
exchange arrival tick, not applied at request creation. A cancel/replace targets
an original root ID (not the exchange's internal split/remainder ID).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import order_owner, root_order_id


@dataclass(frozen=True, kw_only=True)
class ExchangeCommand:
    agent_id: int
    asset_id: int
    day: int
    time: int
    request_id: str

    def __post_init__(self) -> None:
        for name in ("agent_id", "asset_id", "day", "time"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            not isinstance(self.request_id, str)
            or not self.request_id
            or self.request_id != self.request_id.strip()
        ):
            raise ValueError("request_id must be a nonempty, stripped semantic identifier")

    @property
    def identity(self) -> tuple[int, str]:
        """Unique per agent/market/day/tick, independent of submission order."""
        return self.agent_id, self.request_id


def _root_id(value: int) -> None:
    if type(value) is not int or not 0 <= value < 1 << 62:
        raise ValueError("Expected an agent-owned root order ID")


@dataclass(frozen=True, kw_only=True)
class CancelOrder(ExchangeCommand):
    root_order_id: int

    def __post_init__(self) -> None:
        super().__post_init__()
        _root_id(self.root_order_id)


@dataclass(frozen=True, kw_only=True)
class CancelAllOrders(ExchangeCommand):
    """Cancel owned resting orders, optionally restricted to a decision scope.

    Without a scope, cancel every owned order resting at arrival, including
    same-tick submissions. ``resting_before_tick`` protects new quotes from
    a withdrawal of old quotes. ``root_order_ids`` targets explicitly known
    orders (including their split descendants). Never cancel unarrived orders.
    """

    resting_before_tick: int | None = None
    root_order_ids: tuple[int, ...] | None = None
    reason: str = "AGENT_WITHDRAWAL"

    def __post_init__(self) -> None:
        super().__post_init__()
        cutoff = self.resting_before_tick
        if cutoff is not None and (type(cutoff) is not int or not 0 <= cutoff <= self.time):
            raise ValueError("Withdrawal cutoff must be an integer no later than arrival")
        if self.root_order_ids is not None:
            if not isinstance(self.root_order_ids, tuple):
                raise TypeError("Withdrawal root IDs must be an immutable tuple")
            for value in self.root_order_ids:
                _root_id(value)
            object.__setattr__(self, "root_order_ids", tuple(sorted(set(self.root_order_ids))))
        if self.reason not in {"AGENT_WITHDRAWAL", "STRATEGY_REPLACED"}:
            raise ValueError("Unsupported withdrawal reason")


@dataclass(frozen=True)
class OwnOrderObservation:
    """Detached immutable view of an agent's own outstanding instruction."""

    order_id: int
    root_order_id: int
    order_type: int
    quantity: int
    time: int
    valid_until: int | None
    awaiting_arrival: bool

    @classmethod
    def from_order(cls, order: Order, *, awaiting_arrival: bool) -> OwnOrderObservation:
        return cls(
            order_id=order.order_id,
            root_order_id=order.root_order_id,
            order_type=order.order_type,
            quantity=int(order.quantity),
            time=order.time,
            valid_until=order.valid_until,
            awaiting_arrival=awaiting_arrival,
        )


@dataclass(frozen=True, kw_only=True)
class ModifyOrder(ExchangeCommand):
    """Cancel/replace an existing root as a new exchange arrival.

    new_total_quantity is total desired size for the *target* root, inclusive of
    its already executed quantity. None retains the live remaining size.
    The replacement has a fresh agent-owned root ID and carries only the new
    outstanding quantity. A price-only change cannot restore prior fills.
    """

    root_order_id: int
    replacement_order_id: int
    new_price: Price | None = None
    new_total_quantity: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _root_id(self.root_order_id)
        _root_id(self.replacement_order_id)
        if self.root_order_id == self.replacement_order_id:
            raise ValueError("Replacement needs a fresh root order ID")
        if (
            order_owner(self.replacement_order_id) != self.agent_id
            or root_order_id(self.replacement_order_id) != self.replacement_order_id
        ):
            raise ValueError("Replacement ID must be a root allocated by the requesting agent")
        if self.new_price is None and self.new_total_quantity is None:
            raise ValueError("Modification must specify price or total quantity")
        if self.new_price is not None:
            price = Price(self.new_price)
            if price <= 0:
                raise ValueError("Modification price must be positive")
            object.__setattr__(self, "new_price", price)
        if self.new_total_quantity is not None and (
            type(self.new_total_quantity) is not int or not 0 <= self.new_total_quantity < 1 << 31
        ):
            raise ValueError("Modification total quantity must be a nonnegative INTEGER")


Command = CancelOrder | CancelAllOrders | ModifyOrder
COMMAND_TYPES = (CancelOrder, CancelAllOrders, ModifyOrder)


@dataclass(frozen=True)
class CommandResult:
    """An exchange acknowledgement, including unsuccessful arrivals."""

    command: Command
    status: str
    reason: str
    cancelled_order_ids: tuple[int, ...] = ()
    cancelled_quantity: int = 0
    replacement_order_id: int | None = None
    replacement_quantity: int = 0
    event_seq: int | None = None


class CommandBook(Protocol):
    """The book operations needed by cancellation and replacement."""

    def resting_orders_for_owner(
        self, *, agent_id: int, root_order_ids: tuple[int, ...] | None = None
    ) -> Iterable[Order]: ...

    def remove(self, order_id: int, *, reason: str, tick: int | None = None) -> None: ...


class ExchangeCommandExecutor:
    """Apply one control arrival using only local exchange state."""

    @staticmethod
    def apply(
        *,
        book: CommandBook,
        registered_ids: Collection[int],
        records: Mapping[int, dict],
        asset_id: int,
        day: int,
        command: Command,
        tick: int,
    ) -> tuple[CommandResult, Order | None]:
        """Resolve roots against the current resting book, not a market or agent."""
        if (command.asset_id, command.day, command.time) != (asset_id, day, tick):
            raise ValueError("Exchange command does not belong to this market/day/tick")
        if command.agent_id not in registered_ids:
            return CommandResult(command, "REJECTED", "UNKNOWN_AGENT"), None

        if isinstance(command, CancelAllOrders):
            live = book.resting_orders_for_owner(
                agent_id=command.agent_id, root_order_ids=command.root_order_ids
            )
            selected = sorted(
                (
                    order
                    for order in live
                    if (
                        command.resting_before_tick is None
                        or order.time < command.resting_before_tick
                    )
                ),
                key=lambda order: order.order_id,
            )
            if not selected:
                return CommandResult(command, "NO_OP", "NO_LIVE_ORDERS"), None
            result = CommandResult(
                command,
                "APPLIED",
                "CANCELLED",
                tuple(order.order_id for order in selected),
                sum(order.quantity for order in selected),
            )
            for order in selected:
                book.remove(order.order_id, reason=command.reason, tick=tick)
            return result, None

        # A partial fill creates a child ID. Resolve via the stable root ID.
        matches = tuple(
            book.resting_orders_for_owner(
                agent_id=command.agent_id, root_order_ids=(command.root_order_id,)
            )
        )
        if not matches:
            # Includes already executed, cancelled, expired, unknown and not-yet-
            # arrived roots, and attempts to cancel another agent's orders. No
            # distinction is exposed that would leak another owner's information.
            return CommandResult(command, "REJECTED", "NO_LIVE_ROOT"), None
        if len(matches) != 1:
            raise AssertionError("Multiple live remainders for one root order")
        order = matches[0]
        quantity = int(order.quantity)
        if quantity <= 0 or order.executed_price is not None:
            raise AssertionError("Invalid resting order")
        if isinstance(command, CancelOrder):
            book.remove(order.order_id, reason="AGENT_WITHDRAWAL", tick=tick)
            return CommandResult(command, "APPLIED", "CANCELLED", (order.order_id,), quantity), None

        if not isinstance(command, ModifyOrder):
            raise TypeError("Unsupported exchange command")
        original = records.get(command.root_order_id)
        if original is None or original["agent_id"] != command.agent_id:
            raise AssertionError("Live root lacks its immutable submission record")
        filled = int(original["quantity"]) - quantity
        if filled < 0:
            raise AssertionError("Live root exceeds originally submitted quantity")
        new_quantity = (
            quantity if command.new_total_quantity is None else command.new_total_quantity - filled
        )
        if new_quantity < 0:
            return CommandResult(command, "REJECTED", "TOTAL_BELOW_EXECUTED"), None
        new_price = order.price if command.new_price is None else command.new_price
        if new_quantity == quantity and new_price == order.price:
            return CommandResult(command, "NO_OP", "UNCHANGED"), None
        if command.replacement_order_id in records:
            return CommandResult(command, "REJECTED", "REPLACEMENT_ID_USED"), None
        if new_quantity >= 1 << 31:
            return CommandResult(command, "REJECTED", "QUANTITY_OUT_OF_RANGE"), None

        # Validate/build the new order before changing the old book. It is an
        # independent root, not a split child; root conservation stays meaningful.
        replacement = None
        if new_quantity:
            replacement = Order(
                order_id=command.replacement_order_id,
                price=new_price,
                order_type=order.order_type,
                quantity=new_quantity,
                agent_id=command.agent_id,
                asset_id=command.asset_id,
                day=command.day,
                time=tick,
                valid_until=order.valid_until,
            )
        book.remove(order.order_id, reason="STRATEGY_REPLACED", tick=tick)
        return CommandResult(
            command,
            "APPLIED",
            "REPLACED" if replacement is not None else "REDUCED_TO_EXECUTED",
            (order.order_id,),
            quantity,
            replacement.order_id if replacement is not None else None,
            new_quantity,
        ), replacement


class CommandVenue(Protocol):
    """Compatibility surface for direct standalone command callers."""

    asset_id: int
    current_day: int
    agents: Mapping[int, object]
    order_book: CommandBook
    _submitted_order_records: Mapping[int, dict]


def apply_command(
    market: CommandVenue, command: Command, *, tick: int
) -> tuple[CommandResult, Order | None]:
    """Legacy standalone adapter; managed execution uses ExchangeCommandExecutor."""
    return ExchangeCommandExecutor.apply(
        book=market.order_book,
        registered_ids=market.agents,
        records=getattr(market, "_submitted_order_records", {}),
        asset_id=market.asset_id,
        day=market.current_day,
        command=command,
        tick=tick,
    )
