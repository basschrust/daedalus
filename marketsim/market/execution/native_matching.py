"""Opt-in, in-process Rust matching prototype; never selected by the simulator."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import NamedTuple

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.book_updates import RestingOrderChanges, RestingOrderJournal
from marketsim.market.execution.matching import (
    MarketBatch,
    MatchingBook,
    MatchResult,
    OrderedMatchingBackend,
    SubmissionSummary,
)
from marketsim.market.execution.resting_order_index import RestingOrderIndex
from marketsim.market.fourheap.exchange_events import COMMAND_TYPES
from marketsim.market.fourheap.fourheap import FourHeap
from marketsim.market.fourheap.order import MatchedOrder, Order
from marketsim.market.price import Price
from marketsim.native.numeric import NativeNumericBridge, NumericBatch
from marketsim.utils.distributed_ids import CHILD_FLAG, SEQUENCE_BITS, MarketChildIds
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickPhase

type OrderWire = tuple[
    int, int, int, int, int | None, int, int, int, int, int, int | None, int | None
]

# Response v2 contains only identities, quantities, prices and child IDs.
# The static order fields are already held in the validated OrderWire.
type FillWire = tuple[int, int, int, int, int | None, int | None]
type LegWire = tuple[int, int, int, bool, int]
type RestingWire = tuple[int, int]
type InsertReply = tuple[list[FillWire], RestingWire | None, int]


class NativeOrderCodec:
    """Validate and encode the exact fixed-layout native matching order."""

    @staticmethod
    def require_context() -> None:
        context = getcontext()
        # A Price can contain eleven digits (100000000.00). The reference
        # heap computes negated keys and quote arithmetic in this context.
        if context.prec < 11 or context.Emax < 8 or context.Emin > -2:
            raise ValueError("Native matcher requires a Decimal context supporting exact cents")

    @staticmethod
    def encode(order: Order) -> OrderWire:
        if order.executed_price is not None or order.matched_with is not None:
            raise AssertionError("Previously matched order re-entering book")
        if type(order.price) is not Price:
            raise TypeError("Native matching requires a quantized Price")
        parts = order.price.as_tuple()
        if parts.sign or parts.exponent != -2:
            raise ValueError("Native matching requires positive prices at scale two")
        # Accumulate the exact Decimal coefficient, without text conversion,
        # context-dependent arithmetic, or a binary64 intermediate.
        if len(parts.digits) > 19:
            raise OverflowError("price cents outside the interchange range")
        cents = 0
        for digit in parts.digits:
            cents = cents * 10 + digit

        # Validate the fixed matching layout directly. NumericBatch is a
        # general nullable scalar codec; constructing and discarding its four
        # groups here adds no information. Retain its exact signed BIGINT
        # bounds and type checks, including for optional identifiers.
        asset, agent, identity, root, parent = (
            order.asset_id,
            order.agent_id,
            order.order_id,
            order.root_order_id,
            order.parent_id,
        )
        side, quantity = order.order_type, order.quantity
        day, tick, expiry, seq = order.day, order.time, order.valid_until, order.seq_num
        for value in (asset, agent, identity, root, day, tick):
            if type(value) is not int:
                if value is None:
                    raise ValueError("Native matching requires complete order identity")
                raise TypeError("id must be an exact int")
            if not 0 <= value < 1 << 63:
                raise OverflowError("id outside the interchange range")
        for value in (parent, expiry, seq):
            if value is not None:
                if type(value) is not int:
                    raise TypeError("id must be an exact int")
                if not 0 <= value < 1 << 63:
                    raise OverflowError("id outside the interchange range")
        for value in (side, quantity):
            if type(value) is not int:
                raise TypeError("integer must be an exact int")
            if not -(1 << 63) <= value < 1 << 63:
                raise OverflowError("integer outside the interchange range")
        if cents >= 1 << 63:
            raise OverflowError("price cents outside the interchange range")
        if not 0 < cents <= 10_000_000_000 or side not in (1, -1):
            raise ValueError("Invalid native matching price or side")
        if quantity <= 0:
            raise ValueError("Native insertion requires positive quantity")
        if (
            root >= CHILD_FLAG
            or (parent is None and identity != root)
            or (parent is not None and identity in (parent, root))
            or seq == 0
        ):
            raise ValueError("Invalid native matching order lineage")
        return (asset, agent, identity, root, parent, side, quantity, cents, day, tick, expiry, seq)

    @staticmethod
    def price(cents: int) -> Price:
        # Construct without any float or context-sensitive scaling operation.
        return Price(Decimal(f"{cents // 100}.{cents % 100:02d}"))

    @staticmethod
    def decode(wire: OrderWire) -> Order:
        return _OrderSnapshot(wire, NativeOrderCodec.price(wire[7])).make_order()


@dataclass(frozen=True, slots=True)
class _OrderSnapshot:
    """One validated limit-order wire and its exact, immutable Price.

    Internal only: capture after full ingress validation, or derive from a
    checked native split. Never reuse an unchecked or mutable input wire.
    """

    wire: OrderWire
    price: Price

    @staticmethod
    def capture(order: Order) -> _OrderSnapshot:
        return _OrderSnapshot(NativeOrderCodec.encode(order), order.price)

    def require_current(self, order: Order) -> None:
        """Detect mutation without repeating price conversion or width checks.

        The exact integer types/ranges have already been checked on ingress.
        Compare both values and types (True == 1 is not wire equivalence).
        Price is immutable; only a reassigned price needs a value check.
        """
        if order.executed_price is not None or order.matched_with is not None:
            raise AssertionError("Previously matched order re-entering book")
        if order.price is not self.price and (
            type(order.price) is not Price or order.price.as_tuple() != self.price.as_tuple()
        ):
            raise RuntimeError("Validated native order price changed")
        current = (
            order.asset_id,
            order.agent_id,
            order.order_id,
            order.root_order_id,
            order.parent_id,
            order.order_type,
            order.quantity,
            self.wire[7],
            order.day,
            order.time,
            order.valid_until,
            order.seq_num,
        )
        # The same immutable scalar objects normally survive from capture to
        # consumption. Equal but separately constructed exact integers are
        # also valid. Check type before equality for any reassigned field.
        for value, expected in zip(current, self.wire, strict=True):
            if value is not expected and (type(value) is not type(expected) or value != expected):
                raise RuntimeError("Validated native order fields changed")

    def split(self, *, quantity: int, child_id: int | None) -> _OrderSnapshot | None:
        """Derive a remainder from validated immutable fields and a native child ID."""
        source = self.wire
        outstanding = source[6] - quantity
        if child_id is None:
            if outstanding:
                raise RuntimeError("Native fill omitted a remainder")
            return None
        if (
            outstanding <= 0
            or type(child_id) is not int
            or not CHILD_FLAG <= child_id < 1 << 63
            or child_id == source[2]
        ):
            raise RuntimeError("Native remainder disagrees with the order snapshot")
        # Only identity, parent and outstanding quantity change on a split.
        # All other metadata and the immutable Price come from ingress.
        wire = (*source[:2], child_id, source[3], source[2], source[5], outstanding, *source[7:])
        return _OrderSnapshot(wire, self.price)

    def make_order(self, *, quantity: int | None = None) -> Order:
        """Materialize a detached order, optionally with its verified fill quantity.

        Only the matching adapter supplies the override after validating a
        native fill. The source snapshot itself always remains unchanged.
        """
        asset, agent, identity, root, parent, side, outstanding, _, day, tick, expiry, seq = (
            self.wire
        )
        return Order(
            asset_id=asset,
            agent_id=agent,
            order_id=identity,
            root_order_id=root,
            parent_id=parent,
            order_type=side,
            quantity=outstanding if quantity is None else quantity,
            price=self.price,
            day=day,
            time=tick,
            valid_until=expiry,
            seq_num=seq,
        )


class _MatchedLeg(NamedTuple):
    """Immutable verified fill metadata, sharing its original order snapshot."""

    snapshot: _OrderSnapshot
    quantity: int
    price: Price
    cents: int
    arrived: bool
    other: int


class RustMatchingBook:
    """Authoritative Rust book plus a Python read-side resting projection.

    The projection is changed only by the native operation's response. It
    preserves reference insertion-order traversal for expiry and publication.
    Command lookup uses a derived live index. It never decides a match.
    """

    def __init__(
        self, *, engine, asset_id: int, child_ids: MarketChildIds, audit: ExchangeAudit
    ) -> None:
        if child_ids.market_id != asset_id or audit.asset_id != asset_id:
            raise ValueError("Book, child allocator and audit must belong to the same market")
        self.market_id = asset_id
        self.child_ids = child_ids
        self.current_arrival_seq: int | None = None
        self.midprices: dict[int, Decimal | float] = defaultdict(Price)
        self._engine = engine
        self._audit = audit
        self._sides: dict[int, dict[int, Order]] = {1: {}, -1: {}}
        self._indexes = {side: RestingOrderIndex() for side in self._sides}
        # Derived snapshots, not a second matcher: membership follows the
        # corresponding resting projection and never outlives its entries.
        self._resting_wires: dict[int, _OrderSnapshot] = {}
        self._matched_legs: dict[int, _MatchedLeg] = {}
        self._prepared: dict[int, _OrderSnapshot] | None = None
        self._journals: dict[int, RestingOrderJournal] | None = None
        self._failed = False

    def __getstate__(self) -> dict:
        raise TypeError("Prototype native books do not support process/checkpoint serialization")

    def _require_ready(self) -> None:
        if self._failed:
            raise RuntimeError("Native book failed; discard it instead of retrying or falling back")
        NativeOrderCodec.require_context()

    def bind_audit(self, *, audit: ExchangeAudit) -> None:
        if audit.asset_id != self.market_id:
            raise ValueError("Exchange audit belongs to another market")
        self._audit = audit

    def start_resting_replication(self) -> None:
        self._require_ready()
        if self._journals is not None:
            raise RuntimeError("Resting replication has already started")
        self._journals = {
            side: RestingOrderJournal(orders=orders) for side, orders in self._sides.items()
        }

    def drain_resting_changes(self) -> RestingOrderChanges:
        self._require_ready()
        if self._journals is None:
            raise RuntimeError("Resting replication has not started")
        buys = self._journals[1].drain(orders=self._sides[1])
        sells = self._journals[-1].drain(orders=self._sides[-1])
        return RestingOrderChanges(
            removed_ids=buys.removed_ids + sells.removed_ids,
            upserts=buys.upserts + sells.upserts,
        )

    def resting_orders(self, *, side: int | None = None) -> Iterator[Order]:
        self._require_ready()
        if side not in (None, 1, -1):
            raise ValueError("Invalid resting-order side")
        for selected in (1, -1) if side is None else (side,):
            for order in self._sides[selected].values():
                # Do not let a caller mutate the Rust-owned resting state.
                yield copy(order)

    def resting_orders_for_owner(
        self, *, agent_id: int, root_order_ids: tuple[int, ...] | None = None
    ) -> Iterator[Order]:
        self._require_ready()
        for side in (1, -1):
            orders = self._sides[side]
            for identity in self._indexes[side].order_ids(
                agent_id=agent_id, root_order_ids=root_order_ids
            ):
                # Preserve the detached read contract, but copy only targets.
                yield copy(orders[identity])

    def resting_order_count(self) -> int:
        self._require_ready()
        count = self._engine.resting_count()
        if count != len(self._sides[1]) + len(self._sides[-1]) or count != len(self._resting_wires):
            self._failed = True
            raise RuntimeError("Native resting projection count disagrees")
        return count

    @contextmanager
    def _prepare_batch(self, batch: MarketBatch) -> Iterator[None]:
        """Validate all positive arrivals before execution; consume each once."""
        if self._prepared is not None:
            raise RuntimeError("Native batch is already active")
        prepared = {
            id(event): _OrderSnapshot.capture(event)
            for event in batch.events
            if isinstance(event, Order) and event.quantity > 0
        }
        self._prepared = prepared
        try:
            yield
            if prepared:
                self._failed = True
                raise RuntimeError("Native batch did not consume all prepared arrivals")
        finally:
            # Even pre-execution failures cannot leak wires into a later batch.
            self._prepared = None

    def _take_wire(self, order: Order) -> _OrderSnapshot:
        prepared = self._prepared.pop(id(order), None) if self._prepared is not None else None
        if prepared is None:
            # Direct insertion or a new replacement created by a command.
            return _OrderSnapshot.capture(order)
        prepared.require_current(order)
        return prepared

    def _upsert(self, order: Order, snapshot: _OrderSnapshot) -> None:
        identity = order.order_id
        if identity in self._resting_wires or identity in self._matched_legs:
            raise RuntimeError("Duplicate native projection identity")
        self._sides[order.order_type][identity] = order
        self._resting_wires[identity] = snapshot
        self._indexes[order.order_type].add(order)
        if self._journals is not None:
            self._journals[order.order_type].upsert(order_id=identity)

    def _delete(self, *, side: int, identity: int) -> tuple[Order, _OrderSnapshot]:
        previous = self._sides[side][identity]
        snapshot = self._resting_wires[identity]
        snapshot.require_current(previous)
        self._indexes[side].remove(previous)
        del self._sides[side][identity]
        del self._resting_wires[identity]
        if self._journals is not None:
            self._journals[side].remove(order_id=identity)
        return previous, snapshot

    def _record_leg(
        self,
        *,
        order: Order,
        snapshot: _OrderSnapshot,
        quantity: int,
        price: Price,
        cents: int,
        arrived: bool,
        other: int,
    ) -> None:
        identity = snapshot.wire[2]
        if identity in self._matched_legs or identity in self._resting_wires:
            raise RuntimeError("Duplicate native matched identity")
        # A fill changes only the quantity of the source fragment. Keep
        # its immutable snapshot and the verified fill quantity separately,
        # rather than allocating another snapshot and twelve-field wire.
        self._matched_legs[identity] = _MatchedLeg(snapshot, quantity, price, cents, arrived, other)
        # Preserve the mutation of the actual owned order for the caller and
        # the audit. Clear constructs a detached settlement order only once.
        order.quantity = quantity
        self._matched(order, price=price, mode="arrived" if arrived else "waited", other=other)

    @staticmethod
    def _matched(order: Order, *, price: Price, mode: str, other: int) -> Order:
        order.executed_price = price
        order.executed_mode = mode
        order.matched_with = other
        return order

    def insert(self, order: Order, trading_phase: str = "continuous") -> None:
        TickContext.require(TickPhase.EXECUTION, asset_id=self.market_id)
        self._require_ready()
        if trading_phase != "continuous":
            raise ValueError(
                "Native prototype supports only the existing continuous insert operation"
            )
        if order.asset_id != self.market_id:
            raise ValueError("Cross-asset order detected")
        if order.quantity <= 0:
            raise ValueError("Native insertion requires positive quantity")
        incoming = self._take_wire(order)
        allocator = self.child_ids.snapshot()
        try:
            reply = self._engine.insert(
                incoming.wire,
                CHILD_FLAG | (self.market_id << SEQUENCE_BITS),
                allocator["next_sequence"],
                1 << SEQUENCE_BITS,
            )
            next_sequence = self._apply_insert_reply(
                order=order,
                incoming=incoming,
                reply=reply,
                expected_sequence=allocator["next_sequence"],
                trading_phase=trading_phase,
            )
            self.child_ids.advance_to(
                snapshot={"market_id": self.market_id, "next_sequence": next_sequence}
            )
        except Exception:
            # There is no transactional cross-language rollback. If a reply
            # cannot be applied, stop before any barrier may publish it.
            self._failed = True
            raise

    def _apply_insert_reply(
        self,
        *,
        order: Order,
        incoming: _OrderSnapshot,
        reply: InsertReply,
        expected_sequence: int,
        trading_phase: str,
    ) -> int:
        # Apply responses in their logical arrival order, whether they came
        # from a scalar call or a single native run.
        fills, resting, next_sequence = reply
        # Validate the allocator cursor and every child in its exact allocation
        # order. The shared allocator is advanced once at the end of the run;
        # no command can allocate or observe its state inside that run.
        if (
            type(next_sequence) is not int
            or not expected_sequence <= next_sequence <= 1 << SEQUENCE_BITS
        ):
            raise RuntimeError("Invalid native child allocator cursor")
        child_base = CHILD_FLAG | (self.market_id << SEQUENCE_BITS)
        active_order: Order | None = order
        active: _OrderSnapshot | None = incoming
        for arrival_id, waiting_id, quantity, price_cents, arrival_child, waiting_child in fills:
            if active is None or active_order is None:
                raise RuntimeError("Native fill has no remaining arrival")
            if (
                type(arrival_id) is not int
                or arrival_id != active.wire[2]
                or type(waiting_id) is not int
                or type(quantity) is not int
                or type(price_cents) is not int
            ):
                raise RuntimeError("Native fill disagrees with the arrival snapshot")
            previous = self._resting_wires.get(waiting_id)
            if previous is None:
                raise RuntimeError("Native fill references an unknown resting order")
            if (
                active.wire[5] != -previous.wire[5]
                or quantity != min(active.wire[6], previous.wire[6])
                or quantity <= 0
                or price_cents != previous.wire[7]
                or active.wire[5] * (active.wire[7] - price_cents) < 0
            ):
                raise RuntimeError("Native fill disagrees with the resting projection")

            # Validate child presence, ownership and allocation order before
            # mutating the Python projection. Quantity conservation follows
            # directly from the two validated snapshots and the fill amount.
            next_arrival = active.split(quantity=quantity, child_id=arrival_child)
            next_waiting = previous.split(quantity=quantity, child_id=waiting_child)
            for child in (next_arrival, next_waiting):
                if child is not None:
                    if (
                        expected_sequence >= 1 << SEQUENCE_BITS
                        or child.wire[2] != child_base + expected_sequence
                    ):
                        raise RuntimeError("Native child allocation sequence disagrees")
                    expected_sequence += 1
            waiting, _ = self._delete(side=previous.wire[5], identity=waiting_id)
            price = previous.price
            remainder = None
            if next_arrival is not None:
                remainder = next_arrival.make_order()
                self._audit.record_order_event("remainder", remainder)
            if next_waiting is not None:
                waiting_remainder = next_waiting.make_order()
                self._audit.record_order_event("remainder", waiting_remainder)
                self._upsert(waiting_remainder, next_waiting)
            self._record_leg(
                order=active_order,
                snapshot=active,
                quantity=quantity,
                price=price,
                cents=price_cents,
                arrived=True,
                other=waiting_id,
            )
            self._record_leg(
                order=waiting,
                snapshot=previous,
                quantity=quantity,
                price=price,
                cents=price_cents,
                arrived=False,
                other=arrival_id,
            )
            self._audit.record_execution(
                active_order,
                waiting,
                price,
                quantity,
                self.current_arrival_seq,
                trading_phase,
            )
            active_order, active = remainder, next_arrival
        expected_resting = None if active is None else (active.wire[2], active.wire[6])
        # Do not rely on tuple equality alone (bool is a subclass of int).
        if resting != expected_resting or (
            resting is not None
            and (
                type(resting) is not tuple
                or type(resting[0]) is not int
                or type(resting[1]) is not int
            )
        ):
            raise RuntimeError("Native resting arrival disagrees with the fill sequence")
        if active is not None and active_order is not None:
            self._upsert(active_order, active)
        if expected_sequence != next_sequence:
            raise RuntimeError("Native child allocator cursor disagrees with fills")
        return next_sequence

    def _insert_run(
        self, *, orders: list[Order], tick: int, clear_each: bool
    ) -> list[MatchedOrder]:
        TickContext.require(TickPhase.EXECUTION, asset_id=self.market_id, tick=tick)
        self._require_ready()
        if not orders:
            return []
        for order in orders:
            if order.asset_id != self.market_id or order.time != tick or order.quantity <= 0:
                raise ValueError("Invalid native arrival run")
        snapshots = [self._take_wire(order) for order in orders]
        allocator = self.child_ids.snapshot()
        try:
            replies = self._engine.insert_many(
                tuple(snapshot.wire for snapshot in snapshots),
                CHILD_FLAG | (self.market_id << SEQUENCE_BITS),
                allocator["next_sequence"],
                1 << SEQUENCE_BITS,
                clear_each,
            )
            if len(replies) != len(orders):
                raise RuntimeError("Native arrival run reply count disagrees")
            matched: list[MatchedOrder] = []
            next_sequence = allocator["next_sequence"]
            for order, snapshot, (reply, legs) in zip(orders, snapshots, replies, strict=True):
                # Native state is ahead only inside this private run. Rebuild
                # the projection and ledger before another command or phase
                # can observe the book. Never record all arrivals in advance.
                self.current_arrival_seq = self._audit.record_arrival(order=order, tick=tick)
                next_sequence = self._apply_insert_reply(
                    order=order,
                    incoming=snapshot,
                    reply=reply,
                    expected_sequence=next_sequence,
                    trading_phase="continuous",
                )
                if clear_each:
                    if legs is None:
                        raise RuntimeError("Native arrival run omitted a continuous clear")
                    matched.extend(self._apply_clear_reply(legs=legs, current_time=tick))
                elif legs is not None:
                    raise RuntimeError("Native arrival run unexpectedly cleared discrete orders")
            self.child_ids.advance_to(
                snapshot={"market_id": self.market_id, "next_sequence": next_sequence}
            )
            return matched
        except Exception:
            # One or more native arrivals may already have committed.
            # Do not publish, retry or fall back on this book.
            self._failed = True
            raise

    def remove(
        self, order_id: int, *, reason: str = "AGENT_WITHDRAWAL", tick: int | None = None
    ) -> None:
        TickContext.require(
            TickPhase.PREPARATION, TickPhase.EXECUTION, asset_id=self.market_id, tick=tick
        )
        self._require_ready()
        NumericBatch(ids=(order_id,)).to_wire()
        try:
            wire = self._engine.remove(order_id)
            if wire is None:
                if order_id in self._resting_wires:
                    raise RuntimeError("Native cancellation omitted a live order")
                return
            if wire[2] != order_id:
                raise RuntimeError("Native cancellation returned a different identity")
            previous, snapshot = self._delete(side=wire[5], identity=order_id)
            if snapshot.wire != wire:
                raise RuntimeError("Native cancellation differs from resting projection")
            self._audit.record_order_event("cancelled", previous, reason, tick)
        except Exception:
            self._failed = True
            raise

    def cancel_outdated_orders(self, current_time: int) -> None:
        TickContext.require(TickPhase.PREPARATION, asset_id=self.market_id, tick=current_time)
        self._require_ready()
        # Reuse the reference expiry policy and its sell-before-buy order.
        # Actual book removals are executed by Rust.
        for side in (-1, 1):
            expired = [
                order.order_id
                for order in self._sides[side].values()
                if order.valid_until is not None and order.valid_until < current_time
            ]
            for identity in expired:
                self.remove(identity, reason="VALIDITY_EXPIRED", tick=current_time)

    def market_clear(
        self, current_time: int, trading_phase: str = "continuous"
    ) -> list[MatchedOrder]:
        TickContext.require(TickPhase.EXECUTION, asset_id=self.market_id, tick=current_time)
        self._require_ready()
        if trading_phase != "continuous":
            raise ValueError(
                "Native prototype supports only the existing continuous clear operation"
            )
        try:
            return self._apply_clear_reply(legs=self._engine.clear(), current_time=current_time)
        except Exception:
            self._failed = True
            raise

    def _apply_clear_reply(self, *, legs: list[LegWire], current_time: int) -> list[MatchedOrder]:
        result: list[MatchedOrder] = []
        cash_prices: dict[int, Decimal] = {}
        for identity, quantity, cents, arrived, other in legs:
            if (
                type(identity) is not int
                or type(quantity) is not int
                or type(cents) is not int
                or type(arrived) is not bool
                or type(other) is not int
            ):
                raise RuntimeError("Native clear contains invalid field types")
            leg = self._matched_legs.pop(identity, None)
            if (
                leg is None
                or leg.quantity != quantity
                or leg.cents != cents
                or leg.arrived != arrived
                or leg.other != other
            ):
                raise RuntimeError("Native clear disagrees with recorded fill")
            # Native heap traversal is authoritative. Reuse verified
            # values, not the original caller-owned mutated object.
            order = leg.snapshot.make_order(quantity=leg.quantity)
            price = leg.price
            self._matched(order, price=price, mode="arrived" if arrived else "waited", other=other)
            # Compatibility: OrderQueue.market_clear retains the first
            # executed price in a side's clear for the cash expression.
            # Preserve this existing behaviour, even for multi-price
            # sweeps. Changing it belongs to a separate economic review.
            side = order.order_type
            cash_price = cash_prices.get(side)
            if cash_price is None:
                # Strip the Price subclass only once per side and clear.
                # This is an exact Decimal conversion, not price arithmetic.
                cash_price = cash_prices[side] = Decimal(price)
            result.append(
                MatchedOrder(
                    price=price,
                    cash=leg.quantity * cash_price * side,
                    volume=order.quantity,
                    day=order.day,
                    time=current_time,
                    order=order,
                )
            )
        if self._matched_legs:
            raise RuntimeError("Native clear omitted matched legs")
        return result

    @staticmethod
    def _quote(cents: int | None, *, side: int) -> Decimal | float:
        if cents is None:
            return -side * math.inf
        price = NativeOrderCodec.price(cents)
        return Decimal(price) if side == 1 else price

    def get_best_bid(self) -> Decimal | float:
        self._require_ready()
        return self._quote(self._engine.best_bid(), side=1)

    def get_best_ask(self) -> Decimal | float:
        self._require_ready()
        return self._quote(self._engine.best_ask(), side=-1)

    def get_bid_at_volume(self, volume: int) -> Decimal | float:
        self._require_ready()
        NumericBatch(integers=(volume,)).to_wire()
        return self._quote(self._engine.at_volume(1, volume), side=1)

    def get_ask_at_volume(self, volume: int) -> Decimal | float:
        self._require_ready()
        NumericBatch(integers=(volume,)).to_wire()
        return self._quote(self._engine.at_volume(-1, volume), side=-1)

    def update_midprice(self, current_time: int, lookback: int = 14) -> None:
        self._require_ready()
        # The reference implementation reads only quotes, clock and history.
        # Reuse it verbatim, including half-cent and historical-average values.
        FourHeap.update_midprice(self, current_time=current_time, lookback=lookback)


class RustMatchingBackend(OrderedMatchingBackend):
    """Explicitly constructed prototype, sharing validation and command policy."""

    # Bound input buffering without imposing an economic batch boundary.
    # A single large sweep can still produce many fills, just as before.
    _MAX_ARRIVAL_RUN = 512

    def __init__(self) -> None:
        module = NativeNumericBridge.require().module
        version = getattr(module, "MATCHING_CONTRACT_VERSION", None)
        batch_version = getattr(module, "MATCHING_BATCH_CONTRACT_VERSION", None)
        native_book = getattr(module, "NativeBook", None)
        if (
            type(version) is not int
            or version != 2
            or type(batch_version) is not int
            or batch_version != 2
            or not callable(native_book)
            or not callable(getattr(native_book, "insert_many", None))
        ):
            raise RuntimeError(
                "Incompatible daedalus_native matching extension; rebuild native wheel for compact matching replies"
            )
        self._native = module

    def __getstate__(self) -> dict:
        raise TypeError("Prototype native backend is in-process only")

    def create_book(
        self, *, asset_id: int, child_ids: MarketChildIds, audit: ExchangeAudit
    ) -> RustMatchingBook:
        NativeOrderCodec.require_context()
        return RustMatchingBook(
            engine=self._native.NativeBook(asset_id),
            asset_id=asset_id,
            child_ids=child_ids,
            audit=audit,
        )

    def match(
        self, *, batch: MarketBatch, book: MatchingBook, audit: ExchangeAudit, timings: PhaseTimings
    ) -> MatchResult:
        if not isinstance(book, RustMatchingBook):
            raise TypeError("Rust matching requires a RustMatchingBook")
        book._require_ready()
        if batch.market_type not in ("continuous", "discrete"):
            raise ValueError("Unsupported native market type")
        # Fail before applying an earlier arrival if a later order lacks an
        # exact wire encoding. The shared driver still validates all clocks.
        with book._prepare_batch(batch):
            return super().match(batch=batch, book=book, audit=audit, timings=timings)

    def _execute_events(
        self, *, batch: MarketBatch, book: MatchingBook, audit: ExchangeAudit, timings: PhaseTimings
    ) -> tuple[list[MatchedOrder], list[SubmissionSummary]]:
        if not isinstance(book, RustMatchingBook):
            raise TypeError("Rust matching requires a RustMatchingBook")
        pending: list[Order] = []
        matched: list[MatchedOrder] = []
        replacements: list[SubmissionSummary] = []
        try:
            for batch_seq, order in enumerate(batch.events, start=1):
                if isinstance(order, COMMAND_TYPES):
                    # Every command sees all earlier fills and live remainders.
                    # This includes rejected commands and commands with no effect.
                    self._flush_run(
                        book=book, batch=batch, pending=pending, matched=matched, timings=timings
                    )
                    order = self._apply_command(
                        batch=batch,
                        book=book,
                        audit=audit,
                        timings=timings,
                        command=order,
                        batch_seq=batch_seq,
                        replacements=replacements,
                    )
                    if order is None:
                        continue
                if order.quantity <= 0:
                    continue
                # A replacement is itself the next ordered arrival; following
                # ordinary orders can share its run until the next command.
                pending.append(order)
                if len(pending) >= self._MAX_ARRIVAL_RUN:
                    self._flush_run(
                        book=book, batch=batch, pending=pending, matched=matched, timings=timings
                    )
            self._flush_run(
                book=book, batch=batch, pending=pending, matched=matched, timings=timings
            )
            return matched, replacements
        except Exception:
            # Earlier runs/commands may have committed; never resume a failed
            # exchange phase even if the current run was rejected early.
            book._failed = True
            raise

    @staticmethod
    def _flush_run(
        *,
        book: RustMatchingBook,
        batch: MarketBatch,
        pending: list[Order],
        matched: list[MatchedOrder],
        timings: PhaseTimings,
    ) -> None:
        if pending:
            # Diagnostic call count changes from individual arrivals to
            # native runs; the inclusive stage time covers both directions.
            with timings.measure("execution.market_step.insert_and_clear"):
                matched.extend(
                    book._insert_run(
                        orders=pending,
                        tick=batch.tick,
                        clear_each=batch.market_type == "continuous",
                    )
                )
            pending.clear()
