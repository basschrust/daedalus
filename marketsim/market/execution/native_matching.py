"""Opt-in, in-process Rust matching prototype; never selected by the simulator."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from copy import copy
from decimal import Decimal, getcontext

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.book_updates import RestingOrderChanges, RestingOrderJournal
from marketsim.market.execution.matching import (
    MarketBatch,
    MatchingBook,
    MatchResult,
    OrderedMatchingBackend,
)
from marketsim.market.execution.resting_order_index import RestingOrderIndex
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
        asset, agent, identity, root, parent, side, quantity, cents, day, tick, expiry, seq = wire
        return Order(
            asset_id=asset,
            agent_id=agent,
            order_id=identity,
            root_order_id=root,
            parent_id=parent,
            order_type=side,
            quantity=quantity,
            price=NativeOrderCodec.price(cents),
            day=day,
            time=tick,
            valid_until=expiry,
            seq_num=seq,
        )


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
        if count != len(self._sides[1]) + len(self._sides[-1]):
            self._failed = True
            raise RuntimeError("Native resting projection count disagrees")
        return count

    def _upsert(self, order: Order) -> None:
        orders = self._sides[order.order_type]
        index = self._indexes[order.order_type]
        previous = orders.get(order.order_id)
        if previous is not None:
            index.remove(previous)
        orders[order.order_id] = order
        index.add(order)
        if self._journals is not None:
            self._journals[order.order_type].upsert(order_id=order.order_id)

    def _delete(self, order: Order) -> Order:
        previous = self._sides[order.order_type].pop(order.order_id)
        self._indexes[order.order_type].remove(previous)
        if self._journals is not None:
            self._journals[order.order_type].remove(order_id=order.order_id)
        return previous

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
        wire = NativeOrderCodec.encode(order)
        snapshot = self.child_ids.snapshot()
        try:
            fills, resting, next_sequence = self._engine.insert(
                wire,
                CHILD_FLAG | (self.market_id << SEQUENCE_BITS),
                snapshot["next_sequence"],
                1 << SEQUENCE_BITS,
            )
            # One namespace and one lifetime allocator, even though Rust
            # allocates the deterministic split sequence within the insertion.
            self.child_ids.advance_to(
                snapshot={"market_id": self.market_id, "next_sequence": next_sequence}
            )
            for arriving_wire, waiting_wire, price_cents, arrival_rest, waiting_rest in fills:
                arriving = NativeOrderCodec.decode(arriving_wire)
                waiting = NativeOrderCodec.decode(waiting_wire)
                previous = self._delete(waiting)
                previous_wire = NativeOrderCodec.encode(previous)
                if (
                    previous_wire[:6] != waiting_wire[:6]
                    or previous_wire[7:] != waiting_wire[7:]
                    or waiting.quantity != arriving.quantity
                    or previous.quantity
                    != waiting.quantity + (waiting_rest[6] if waiting_rest else 0)
                ):
                    raise RuntimeError("Native fill disagrees with the resting projection")
                price = NativeOrderCodec.price(price_cents)
                if arrival_rest is not None:
                    self._audit.record_order_event(
                        "remainder", NativeOrderCodec.decode(arrival_rest)
                    )
                if waiting_rest is not None:
                    remainder = NativeOrderCodec.decode(waiting_rest)
                    self._audit.record_order_event("remainder", remainder)
                    self._upsert(remainder)
                self._matched(arriving, price=price, mode="arrived", other=waiting.order_id)
                self._matched(waiting, price=price, mode="waited", other=arriving.order_id)
                # Preserve the original owned resting object's mutation, just
                # as FourHeap does when a later arrival consumes that object.
                previous.quantity = waiting.quantity
                self._matched(previous, price=price, mode="waited", other=arriving.order_id)
                # Retain reference mutation of the owned incoming object.
                if arriving.order_id == order.order_id:
                    order.quantity = arriving.quantity
                    self._matched(order, price=price, mode="arrived", other=waiting.order_id)
                self._audit.record_execution(
                    arriving,
                    waiting,
                    price,
                    arriving.quantity,
                    self.current_arrival_seq,
                    trading_phase,
                )
            if resting is not None:
                self._upsert(order if not fills else NativeOrderCodec.decode(resting))
        except Exception:
            # There is no transactional cross-language rollback. If a reply
            # cannot be applied, stop before any barrier may publish it.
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
                return
            order = NativeOrderCodec.decode(wire)
            previous = self._delete(order)
            if NativeOrderCodec.encode(previous) != wire:
                raise RuntimeError("Native cancellation differs from resting projection")
            self._audit.record_order_event("cancelled", order, reason, tick)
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
            result = []
            cash_prices: dict[int, Price] = {}
            for wire, cents, arrived, other in self._engine.clear():
                order = NativeOrderCodec.decode(wire)
                price = NativeOrderCodec.price(cents)
                self._matched(
                    order, price=price, mode="arrived" if arrived else "waited", other=other
                )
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
            return result
        except Exception:
            self._failed = True
            raise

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
    """Explicitly constructed prototype, using the existing ordered batch driver."""

    def __init__(self) -> None:
        module = NativeNumericBridge.require().module
        version = getattr(module, "MATCHING_CONTRACT_VERSION", None)
        if (
            type(version) is not int
            or version != 1
            or not callable(getattr(module, "NativeBook", None))
        ):
            raise RuntimeError(
                "Incompatible daedalus_native matching extension; rebuild native wheel"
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
        for event in batch.events:
            if isinstance(event, Order) and event.quantity > 0:
                NativeOrderCodec.encode(event)
        return super().match(batch=batch, book=book, audit=audit, timings=timings)
