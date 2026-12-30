"""Opt-in, in-process Rust matching prototype; never selected by the simulator."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from decimal import Decimal, getcontext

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

type FillWire = tuple[OrderWire, OrderWire, int, OrderWire | None, OrderWire | None]
type LegWire = tuple[OrderWire, int, bool, int]
type InsertReply = tuple[list[FillWire], OrderWire | None, int]


class NativeOrderCodec:
    """Fixed-scale encoding exclusively for the already validated Order.price."""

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
        cents = int("".join(str(digit) for digit in parts.digits))
        # Reuse the scalar contract's exact type/width checks rather than
        # accepting implicit numeric coercion or inventing a second ID range.
        NumericBatch(
            ids=(
                order.asset_id,
                order.agent_id,
                order.order_id,
                order.root_order_id,
                order.parent_id,
                order.day,
                order.time,
                order.valid_until,
                order.seq_num,
            ),
            integers=(order.order_type, order.quantity, cents),
        ).to_wire()
        if not 0 < cents <= 10_000_000_000 or order.order_type not in (1, -1):
            raise ValueError("Invalid native matching price or side")
        if any(
            value is None
            for value in (
                order.asset_id,
                order.agent_id,
                order.order_id,
                order.root_order_id,
                order.day,
                order.time,
            )
        ):
            raise ValueError("Native matching requires complete order identity")
        if (
            order.root_order_id >= CHILD_FLAG
            or (order.parent_id is None and order.order_id != order.root_order_id)
            or (
                order.parent_id is not None
                and order.order_id in (order.parent_id, order.root_order_id)
            )
            or order.seq_num == 0
        ):
            raise ValueError("Invalid native matching order lineage")
        return (
            order.asset_id,
            order.agent_id,
            order.order_id,
            order.root_order_id,
            order.parent_id,
            order.order_type,
            order.quantity,
            cents,
            order.day,
            order.time,
            order.valid_until,
            order.seq_num,
        )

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
        if current != self.wire or any(
            type(value) is not type(expected)
            for value, expected in zip(current, self.wire, strict=True)
        ):
            raise RuntimeError("Validated native order fields changed")

    def split(self, filled: OrderWire, remainder: OrderWire | None) -> _OrderSnapshot | None:
        """Check native fill identity, quantity conservation and child lineage."""
        source = self.wire
        if (
            filled[:6] != source[:6]
            or filled[7:] != source[7:]
            or type(filled[6]) is not int
            or not 0 < filled[6] <= source[6]
        ):
            raise RuntimeError("Native fill disagrees with the order snapshot")
        outstanding = source[6] - filled[6]
        if remainder is None:
            if outstanding:
                raise RuntimeError("Native fill omitted a remainder")
            return None
        if (
            outstanding <= 0
            or remainder[:2] != source[:2]
            or remainder[3:6] != (source[3], source[2], source[5])
            or remainder[7:] != source[7:]
            or type(remainder[6]) is not int
            or remainder[6] != outstanding
            or type(remainder[2]) is not int
            or not CHILD_FLAG <= remainder[2] < 1 << 63
            or remainder[2] == source[2]
        ):
            raise RuntimeError("Native remainder disagrees with the order snapshot")
        return _OrderSnapshot(remainder, self.price)

    def make_order(self) -> Order:
        asset, agent, identity, root, parent, side, quantity, _, day, tick, expiry, seq = self.wire
        return Order(
            asset_id=asset,
            agent_id=agent,
            order_id=identity,
            root_order_id=root,
            parent_id=parent,
            order_type=side,
            quantity=quantity,
            price=self.price,
            day=day,
            time=tick,
            valid_until=expiry,
            seq_num=seq,
        )


@dataclass(frozen=True, slots=True)
class _MatchedLeg:
    """Verified fill metadata until the native heap emits the settlement leg."""

    order: _OrderSnapshot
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
        wire: OrderWire,
        limit: Price,
        price: Price,
        cents: int,
        arrived: bool,
        other: int,
    ) -> None:
        identity = wire[2]
        if identity in self._matched_legs or identity in self._resting_wires:
            raise RuntimeError("Duplicate native matched identity")
        self._matched_legs[identity] = _MatchedLeg(
            _OrderSnapshot(wire, limit), price, cents, arrived, other
        )
        # Preserve the mutation of the actual owned order for the caller and
        # the audit. Clear constructs a detached settlement order only once.
        order.quantity = wire[6]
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
        for arriving_wire, waiting_wire, price_cents, arrival_rest, waiting_rest in fills:
            if active is None or active_order is None:
                raise RuntimeError("Native fill has no remaining arrival")
            next_arrival = active.split(arriving_wire, arrival_rest)
            waiting, previous = self._delete(side=waiting_wire[5], identity=waiting_wire[2])
            next_waiting = previous.split(waiting_wire, waiting_rest)
            if (
                arriving_wire[6] != waiting_wire[6]
                or arriving_wire[5] != -waiting_wire[5]
                or price_cents != waiting_wire[7]
            ):
                raise RuntimeError("Native fill disagrees with the resting projection")

            for child in (next_arrival, next_waiting):
                if child is not None:
                    if child.wire[2] != child_base + expected_sequence:
                        raise RuntimeError("Native child allocation sequence disagrees")
                    expected_sequence += 1
            # Both the limit and executed prices are already exact Price
            # objects. Construct a new order only for a new child ID.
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
                wire=arriving_wire,
                limit=active.price,
                price=price,
                cents=price_cents,
                arrived=True,
                other=waiting_wire[2],
            )
            self._record_leg(
                order=waiting,
                wire=waiting_wire,
                limit=previous.price,
                price=price,
                cents=price_cents,
                arrived=False,
                other=arriving_wire[2],
            )
            self._audit.record_execution(
                active_order,
                waiting,
                price,
                arriving_wire[6],
                self.current_arrival_seq,
                trading_phase,
            )
            # The same child can appear in the next fill or in the final
            # resting response. Never decode it a second time.
            active_order, active = remainder, next_arrival
        if (None if active is None else active.wire) != resting:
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
        cash_prices: dict[int, Price] = {}
        for wire, cents, arrived, other in legs:
            leg = self._matched_legs.pop(wire[2], None)
            if leg is None or (leg.order.wire, leg.cents, leg.arrived, leg.other) != (
                wire,
                cents,
                arrived,
                other,
            ):
                raise RuntimeError("Native clear disagrees with recorded fill")
            # Native heap traversal is authoritative. Reuse verified
            # values, not the original caller-owned mutated object.
            order = leg.order.make_order()
            price = leg.price
            self._matched(order, price=price, mode="arrived" if arrived else "waited", other=other)
            # Compatibility: OrderQueue.market_clear retains the first
            # executed price in a side's clear for the cash expression.
            # Preserve this existing behaviour, even for multi-price
            # sweeps. Changing it belongs to a separate economic review.
            cash_price = cash_prices.setdefault(order.order_type, price)
            result.append(
                MatchedOrder(
                    price=price,
                    cash=int(order.quantity) * Decimal(cash_price) * order.order_type,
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
            or version != 1
            or type(batch_version) is not int
            or batch_version != 1
            or not callable(native_book)
            or not callable(getattr(native_book, "insert_many", None))
        ):
            raise RuntimeError(
                "Incompatible daedalus_native matching extension; rebuild native wheel for batching"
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
