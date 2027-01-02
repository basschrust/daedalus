"""Differential matching tests against the unchanged Python reference backend."""

from __future__ import annotations

import json
import random
import sys
from decimal import Context, Decimal, localcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MarketBatch, MatchingBackend, PythonMatchingBackend
from marketsim.market.execution.native_matching import (
    NativeOrderCodec,
    RustMatchingBackend,
    _OrderSnapshot,
)
from marketsim.market.fourheap.exchange_events import CancelAllOrders, CancelOrder, ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.native.numeric import NativeNumericBridge
from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_MARKET_ID,
    SEQUENCE_BITS,
    MarketChildIds,
    OwnedOrderIds,
)
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext
from tests.market.test_native_matching_contract import MatchingContractVector


@pytest.fixture(scope="module")
def rust_backend() -> RustMatchingBackend:
    if NativeNumericBridge.load_optional() is None:
        pytest.skip("Optional native extension is not installed")
    # An installed stale or incompatible wheel must fail, not skip.
    return RustMatchingBackend()


def test_explicit_native_backend_without_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "daedalus_native", None)
    with pytest.raises(RuntimeError, match="not installed"):
        RustMatchingBackend()
    # The reference matching backend remains independently usable.
    book = PythonMatchingBackend().create_book(
        asset_id=0, child_ids=MarketChildIds(0), audit=ExchangeAudit(0, 0)
    )
    assert book.resting_order_count() == 0


def test_stale_native_extension_is_not_matching_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    old = ModuleType("daedalus_native")
    old.ABI_VERSION = old.NUMERIC_CONTRACT_VERSION = 1
    old.roundtrip_numeric_v1 = lambda wire: wire
    monkeypatch.setitem(sys.modules, "daedalus_native", old)
    with pytest.raises(RuntimeError, match="rebuild native wheel"):
        RustMatchingBackend()


def test_scalar_only_native_extension_requires_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    old = ModuleType("daedalus_native")
    old.ABI_VERSION = old.NUMERIC_CONTRACT_VERSION = old.MATCHING_CONTRACT_VERSION = 1
    old.roundtrip_numeric_v1 = lambda wire: wire
    old.NativeBook = lambda asset: None
    monkeypatch.setitem(sys.modules, "daedalus_native", old)
    with pytest.raises(RuntimeError, match="rebuild native wheel for compact matching replies"):
        RustMatchingBackend()


def test_full_reply_batch_extension_requires_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    old = ModuleType("daedalus_native")
    old.ABI_VERSION = old.NUMERIC_CONTRACT_VERSION = old.MATCHING_CONTRACT_VERSION = 1
    old.MATCHING_BATCH_CONTRACT_VERSION = 1
    old.roundtrip_numeric_v1 = lambda wire: wire
    old.NativeBook = type("NativeBook", (), {"insert_many": lambda self: None})
    monkeypatch.setitem(sys.modules, "daedalus_native", old)
    with pytest.raises(RuntimeError, match="rebuild native wheel for compact matching replies"):
        RustMatchingBackend()


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_rust_matches_existing_golden_transcript(
    mode: str, rust_backend: RustMatchingBackend
) -> None:
    expected = json.loads(
        Path(__file__).with_name("native_matching_contract_v1.json").read_text(encoding="utf-8")
    )
    with localcontext(Context(prec=28)):
        assert MatchingContractVector.run(mode=mode, backend=rust_backend) == expected[mode]


class MarketScenario:
    """Same ordered stream, independently generated for each implementation."""

    ASSET = MAX_MARKET_ID  # Exercise the highest child-order namespace.
    DAY = 3
    OWNERS = (0, 1, 2, 3, 4)

    def __init__(self, backend: MatchingBackend, *, mode: str, seed: int) -> None:
        self.backend = backend
        self.mode = mode
        self.rng = random.Random(seed)  # Test fixture only, independent of production RNG.
        self.child_ids = MarketChildIds(self.ASSET, next_sequence=(1 << 40) + 99)
        self.audit = ExchangeAudit(self.ASSET, self.DAY)
        self.book = backend.create_book(
            asset_id=self.ASSET, child_ids=self.child_ids, audit=self.audit
        )
        self.book.start_resting_replication()
        self.owners = {agent: OwnedOrderIds(owner_id=agent) for agent in self.OWNERS}
        self.roots = {agent: [] for agent in self.OWNERS}

    def order(
        self,
        *,
        agent: int,
        side: int,
        cents: int,
        quantity: int,
        tick: int,
        expiry: int | None = None,
    ) -> Order:
        identity = self.owners[agent].next_root()
        self.roots[agent].append(identity)
        return Order(
            asset_id=self.ASSET,
            agent_id=agent,
            order_id=identity,
            day=self.DAY,
            time=tick,
            order_type=side,
            quantity=quantity,
            price=NativeOrderCodec.price(cents),
            valid_until=expiry,
        )

    def events(self, tick: int) -> list:
        if tick == 0:
            # Several equal-price resting bids entered out of ID order, followed
            # by multiple fills at several prices; this forces split lineage
            # depth and a non-sorted internal matched heap in discrete mode.
            events = [
                self.order(
                    agent=agent,
                    side=1,
                    cents=10000 + (agent % 2),
                    quantity=3 + agent,
                    tick=tick,
                    expiry=tick + 1,
                )
                for agent in reversed(self.OWNERS)
            ]
            events += [
                self.order(agent=1, side=-1, cents=9999, quantity=13, tick=tick),
                self.order(agent=2, side=-1, cents=9998, quantity=12, tick=tick),
                self.order(agent=3, side=-1, cents=10002, quantity=7, tick=tick),
                self.order(agent=0, side=1, cents=10005, quantity=3, tick=tick),
            ]
            return events
        if tick % 13 == 0:
            return []
        rows = []
        for number in range(self.rng.randrange(5, 23)):
            agent = self.rng.choice(self.OWNERS)
            action = self.rng.randrange(8)
            common = dict(
                asset_id=self.ASSET,
                day=self.DAY,
                time=tick,
                agent_id=agent,
                request_id=f"{tick}-{number}",
            )
            if action == 0:
                rows.append(CancelAllOrders(**common, resting_before_tick=tick))
            elif action == 1 and self.roots[agent]:
                rows.append(CancelOrder(**common, root_order_id=self.rng.choice(self.roots[agent])))
            elif action == 2 and self.roots[agent]:
                root = self.rng.choice(self.roots[agent])
                fresh = self.owners[agent].next_root()
                self.roots[agent].append(fresh)
                rows.append(
                    ModifyOrder(
                        **common,
                        root_order_id=root,
                        replacement_order_id=fresh,
                        new_price=NativeOrderCodec.price(self.rng.randrange(9995, 10010)),
                        new_total_quantity=self.rng.randrange(1, 21),
                    )
                )
            else:
                expiry = None if action % 2 else tick + self.rng.randrange(0, 7)
                rows.append(
                    self.order(
                        agent=agent,
                        side=self.rng.choice((-1, 1)),
                        tick=tick,
                        cents=self.rng.randrange(9995, 10010),
                        quantity=self.rng.randrange(1, 21),
                        expiry=expiry,
                    )
                )
        return rows

    def snapshot(self) -> dict:
        value = MatchingContractVector.value
        return {
            "resting": value(list(self.book.resting_orders())),
            "count": self.book.resting_order_count(),
            "quotes": value((self.book.get_best_bid(), self.book.get_best_ask())),
            "depth": value(
                [
                    (self.book.get_bid_at_volume(volume), self.book.get_ask_at_volume(volume))
                    for volume in (1, 3, 8, 21, 100, 2**31 - 1)
                ]
            ),
            "midprices": value(dict(self.book.midprices)),
            "allocator": self.child_ids.snapshot(),
        }

    def run_tick(self, tick: int) -> dict:
        value = MatchingContractVector.value
        self.audit.tick = tick
        with TickContext.worker_preparation(day=self.DAY, tick=tick, asset_id=self.ASSET):
            self.book.cancel_outdated_orders(current_time=tick)
            preparation = value(self.book.drain_resting_changes())
        pre_snapshot = self.snapshot()
        events = self.events(tick)
        for seq, order in enumerate(events, 1):
            if isinstance(order, Order):
                order.seq_num = seq
                self.audit.register_submission(order=order)
        batch = MarketBatch(
            self.ASSET, self.DAY, tick, self.mode, frozenset(self.OWNERS), tuple(events)
        )
        with TickContext.worker_execution(day=self.DAY, tick=tick, asset_id=self.ASSET):
            result = self.backend.match(
                batch=batch, book=self.book, audit=self.audit, timings=PhaseTimings()
            )
        return {
            "preparation": preparation,
            "pre_snapshot": pre_snapshot,
            "result": value(result),
            "input_after_match": value(events),
            "delta": value(self.book.drain_resting_changes()),
            "snapshot": self.snapshot(),
            "audit": value(self.audit),
        }


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
@pytest.mark.parametrize("seed", [31, 419, 6302])
def test_seeded_differential_stream(
    mode: str, seed: int, rust_backend: RustMatchingBackend
) -> None:
    with localcontext(Context(prec=28)):
        reference = MarketScenario(PythonMatchingBackend(), mode=mode, seed=seed)
        candidate = MarketScenario(rust_backend, mode=mode, seed=seed)
        for tick in range(60):
            assert candidate.run_tick(tick) == reference.run_tick(tick), (
                f"{mode}, seed={seed}, tick={tick}"
            )
        assert len(reference.audit.executions) > 100
        assert reference.audit.remainders
        assert reference.audit.command_results
        assert reference.audit.cancellations


def test_books_are_isolated_and_projection_is_detached(rust_backend: RustMatchingBackend) -> None:
    a = MarketScenario(rust_backend, mode="continuous", seed=1)
    b = MarketScenario(rust_backend, mode="continuous", seed=2)
    a.run_tick(0)
    assert a.book.resting_order_count() > 0
    assert b.book.resting_order_count() == 0 and not b.audit.executions
    saved = a.snapshot()
    next(iter(a.book.resting_orders())).quantity = 9999
    assert a.snapshot() == saved


def test_bad_batch_identity_is_rejected_before_mutating(rust_backend: RustMatchingBackend) -> None:
    scenario = MarketScenario(rust_backend, mode="continuous", seed=1)
    scenario.audit.tick = 0
    first = scenario.order(agent=1, side=1, cents=10000, quantity=1, tick=0)
    other = scenario.order(agent=2, side=-1, cents=10000, quantity=1, tick=0)
    first.seq_num, other.seq_num = 1, 2
    other.asset_id -= 1
    batch = MarketBatch(
        scenario.ASSET, scenario.DAY, 0, "continuous", frozenset(scenario.OWNERS), (first, other)
    )
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        with pytest.raises(ValueError, match="another market"):
            rust_backend.match(
                batch=batch, book=scenario.book, audit=scenario.audit, timings=PhaseTimings()
            )
    assert not scenario.audit.arrivals and scenario.book.resting_order_count() == 0


def test_native_split_exhaustion_does_not_apply_partial_sweep(
    rust_backend: RustMatchingBackend,
) -> None:
    # Exercise the native entry point itself: two partial fills would require
    # more than the remaining child namespace capacity.
    engine = rust_backend._native.NativeBook(7)
    base = CHILD_FLAG | (7 << SEQUENCE_BITS)
    quantity = 1
    for identity in (1, 2):
        wire = (7, 0, identity, identity, None, -1, quantity, 10000, 0, 0, None, identity)
        engine.insert(wire, base, 0, 1 << SEQUENCE_BITS)
    sweep = (7, 0, 3, 3, None, 1, 4, 10000, 0, 1, None, 1)
    with pytest.raises(OverflowError, match="capacity exhausted"):
        engine.insert(sweep, base, (1 << SEQUENCE_BITS) - 1, 1 << SEQUENCE_BITS)
    assert engine.resting_count() == 2
    assert engine.best_ask() == 10000 and engine.best_bid() is None
    assert not engine.clear()


def test_exact_price_contract_rejects_fractional_cent() -> None:
    order = Order(
        asset_id=0,
        agent_id=0,
        order_id=1,
        order_type=1,
        quantity=1,
        price=Decimal("100.005"),
        day=0,
        time=0,
    )
    with pytest.raises(TypeError, match="quantized Price"):
        NativeOrderCodec.encode(order)


def test_native_decimal_context_guard(rust_backend: RustMatchingBackend) -> None:
    with localcontext(Context(prec=8)), pytest.raises(ValueError, match="exact cents"):
        rust_backend.create_book(asset_id=1, child_ids=MarketChildIds(1), audit=ExchangeAudit(1, 0))


def test_native_wire_rejects_bad_types_and_foreign_allocator(
    rust_backend: RustMatchingBackend,
) -> None:
    with pytest.raises(TypeError):
        rust_backend._native.NativeBook(True)
    engine = rust_backend._native.NativeBook(7)
    base = CHILD_FLAG | (7 << SEQUENCE_BITS)
    valid = (7, 0, 1, 1, None, 1, 5, 10000, 0, 0, None, 1)
    with pytest.raises(TypeError):
        engine.insert((*valid[:6], True, *valid[7:]), base, 0, 1 << SEQUENCE_BITS)
    with pytest.raises(TypeError):
        engine.insert(valid, base, False, 1 << SEQUENCE_BITS)
    with pytest.raises(ValueError, match="child range"):
        engine.insert(valid, base + (1 << SEQUENCE_BITS), 0, 1 << SEQUENCE_BITS)
    assert engine.resting_count() == 0
    engine.insert(valid, base, 0, 1 << SEQUENCE_BITS)
    with pytest.raises(ValueError, match="duplicate"):
        engine.insert(valid, base, 0, 1 << SEQUENCE_BITS)
    assert engine.resting_count() == 1


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_price_quantity_and_last_child_bounds(mode: str, rust_backend: RustMatchingBackend) -> None:
    def run(backend: MatchingBackend) -> dict:
        asset = MAX_MARKET_ID
        allocator = MarketChildIds(asset, next_sequence=(1 << SEQUENCE_BITS) - 1)
        audit = ExchangeAudit(asset, 0, 0)
        book = backend.create_book(asset_id=asset, child_ids=allocator, audit=audit)
        book.start_resting_replication()
        owners = (OwnedOrderIds(owner_id=0), OwnedOrderIds(owner_id=1))
        events = tuple(
            Order(
                asset_id=asset,
                agent_id=agent,
                order_id=owners[agent].next_root(),
                order_type=side,
                price=Price(Decimal("100000000.00")),
                quantity=quantity,
                day=0,
                time=0,
                seq_num=seq,
            )
            for seq, (agent, side, quantity) in enumerate(
                ((0, -1, 2**31 - 1), (1, 1, 2**31 - 2)), 1
            )
        )
        for order in events:
            audit.register_submission(order=order)
        batch = MarketBatch(asset, 0, 0, mode, frozenset((0, 1)), events)
        with TickContext.worker_execution(day=0, tick=0, asset_id=asset):
            result = backend.match(batch=batch, book=book, audit=audit, timings=PhaseTimings())
        resting = tuple(book.resting_orders())
        assert len(resting) == 1 and resting[0].order_id == (1 << 63) - 1
        assert (
            resting[0].quantity == 1 and allocator.snapshot()["next_sequence"] == 1 << SEQUENCE_BITS
        )
        return MatchingContractVector.value((result, audit, resting, book.drain_resting_changes()))

    assert run(rust_backend) == run(PythonMatchingBackend())


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_wire_reuse_across_sweeps_commands_and_expiry(
    mode: str, rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode=mode, seed=1)
    book = scenario.book
    own = scenario.order
    first = own(agent=0, side=-1, cents=10000, quantity=2, tick=0)
    second = own(agent=1, side=-1, cents=10100, quantity=3, tick=0)
    sweep = own(agent=2, side=1, cents=10200, quantity=7, tick=0)
    partial = own(agent=3, side=-1, cents=10100, quantity=1, tick=0)
    resting = own(agent=4, side=-1, cents=10300, quantity=3, tick=0, expiry=0)
    replacement_id = scenario.owners[2].next_root()
    modify = ModifyOrder(
        asset_id=scenario.ASSET,
        day=scenario.DAY,
        time=0,
        agent_id=2,
        request_id="replace",
        root_order_id=sweep.order_id,
        replacement_order_id=replacement_id,
        new_price=Price(99),
        new_total_quantity=7,
    )
    cancel = CancelOrder(
        asset_id=scenario.ASSET,
        day=scenario.DAY,
        time=0,
        agent_id=2,
        request_id="cancel",
        root_order_id=replacement_id,
    )
    events = (first, second, sweep, partial, resting, modify, cancel)
    scenario.audit.tick = 0
    for seq, event in enumerate(events, 1):
        if isinstance(event, Order):
            event.seq_num = seq
            scenario.audit.register_submission(order=event)
    batch = MarketBatch(scenario.ASSET, scenario.DAY, 0, mode, frozenset(scenario.OWNERS), events)
    # Ordinary ingress and command-generated replacement each encode once.
    # No encode on fill/cancel of a validated resting order, and no decode
    # or Price construction on the fill/clear path.
    with (
        patch.object(book, "_engine", wraps=book._engine) as engine,
        patch.object(book.child_ids, "advance_to", wraps=book.child_ids.advance_to) as advance,
        patch.object(NativeOrderCodec, "encode", wraps=NativeOrderCodec.encode) as encode,
        patch.object(NativeOrderCodec, "decode", side_effect=AssertionError("redundant decode")),
        patch.object(
            _OrderSnapshot, "make_order", autospec=True, side_effect=_OrderSnapshot.make_order
        ) as make_order,
        TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET),
    ):
        result = rust_backend.match(
            batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
        )
        assert len(result.replacement_submissions) == 1
        assert encode.call_count == 6
        # The modify observes the live child after five consecutive arrivals;
        # the cancel observes its replacement after a second run.
        assert [len(call.args[0]) for call in engine.insert_many.call_args_list] == [5, 1]
        assert all(
            call.args[4] is (mode == "continuous") for call in engine.insert_many.call_args_list
        )
        assert not engine.insert.called
        assert engine.clear.call_count == 1
        assert engine.remove.call_count == 2
        assert advance.call_count == 2
        assert len(scenario.audit.executions) == 3
        assert len(scenario.audit.remainders) == 3
        assert len(result.matched_orders) == 6
        assert make_order.call_count == len(scenario.audit.remainders) + len(result.matched_orders)
        assert book._prepared is None and not book._matched_legs
        assert set(book._resting_wires) == {resting.order_id}
        assert sweep.quantity == 2 and sweep.executed_price is first.price
        assert all(
            leg.order is not sweep and leg.order is not first for leg in result.matched_orders
        )
        assert {leg.price for leg in result.matched_orders} == {Price(100), Price(101), Price(102)}

    with (
        patch.object(NativeOrderCodec, "encode", side_effect=AssertionError("expiry re-encode")),
        patch.object(NativeOrderCodec, "decode", side_effect=AssertionError("expiry decode")),
        TickContext.worker_preparation(day=scenario.DAY, tick=1, asset_id=scenario.ASSET),
    ):
        book.cancel_outdated_orders(current_time=1)
        assert not book._resting_wires
        assert book.resting_order_count() == 0
        assert resting.order_id in scenario.audit.cancellations


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("price", Decimal("100.01"), TypeError),
        ("quantity", True, TypeError),
        ("quantity", 1 << 63, OverflowError),
        ("seq_num", 0, ValueError),
    ],
)
def test_invalid_late_wire_does_not_consume_or_retain_earlier_arrival(
    field: str, value: object, error: type[Exception], rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode="continuous", seed=1)
    scenario.audit.tick = 0
    first = scenario.order(agent=1, side=1, cents=10000, quantity=1, tick=0)
    invalid = scenario.order(agent=2, side=-1, cents=10000, quantity=1, tick=0)
    first.seq_num, invalid.seq_num = 1, 2
    original = getattr(invalid, field)
    setattr(invalid, field, value)
    batch = MarketBatch(
        scenario.ASSET, scenario.DAY, 0, "continuous", frozenset(scenario.OWNERS), (first, invalid)
    )
    book = scenario.book
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        with pytest.raises(error):
            rust_backend.match(batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings())
        assert book._prepared is None
        assert not book._resting_wires and not book._matched_legs
        assert not scenario.audit.arrivals and not scenario.audit.executions
        assert book.resting_order_count() == 0
        setattr(invalid, field, original)
        result = rust_backend.match(
            batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
        )
        assert len(result.matched_orders) == 2
        assert book._prepared is None and not book._matched_legs


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_ingress_preflight_crosses_command_barriers(
    mode: str, rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode=mode, seed=1)
    scenario.audit.tick = 0
    first = scenario.order(agent=1, side=1, cents=10000, quantity=1, tick=0)
    late = scenario.order(agent=2, side=-1, cents=10000, quantity=1, tick=0)
    first.seq_num, late.seq_num = 1, 3
    cancel = CancelOrder(
        asset_id=scenario.ASSET,
        day=scenario.DAY,
        time=0,
        agent_id=1,
        request_id="cancel-first",
        root_order_id=first.order_id,
    )
    batch = MarketBatch(
        scenario.ASSET,
        scenario.DAY,
        0,
        mode,
        frozenset(scenario.OWNERS),
        (first, cancel, late),
    )
    late.valid_until = True
    book = scenario.book
    cursor = book.child_ids.snapshot()
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        with patch.object(book, "_engine", wraps=book._engine) as engine:
            with pytest.raises(TypeError, match="exact int"):
                rust_backend.match(
                    batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
                )
            assert not engine.insert_many.called and not engine.remove.called
        assert not scenario.audit.arrivals and not scenario.audit.command_results
        assert not scenario.audit.cancellations and not scenario.audit.executions
        assert book.child_ids.snapshot() == cursor
        assert book._prepared is None and book.resting_order_count() == 0
        late.valid_until = None
        result = rust_backend.match(
            batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
        )
        assert not result.matched_orders
        assert first.order_id in scenario.audit.cancellations
        assert [row.status for row in scenario.audit.command_results] == ["APPLIED"]
        assert [order.order_id for order in book.resting_orders()] == [late.order_id]


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_nonpositive_arrivals_keep_reference_skip_semantics(
    mode: str, rust_backend: RustMatchingBackend
) -> None:
    def replay(backend: MatchingBackend) -> dict:
        scenario = MarketScenario(backend, mode=mode, seed=1)
        scenario.audit.tick = 0
        events = tuple(
            scenario.order(agent=1, side=1, cents=10000, quantity=quantity, tick=0)
            for quantity in (0, -1, 1)
        )
        for seq, event in enumerate(events, 1):
            event.seq_num = seq
        batch = MarketBatch(
            scenario.ASSET, scenario.DAY, 0, mode, frozenset(scenario.OWNERS), events
        )
        with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
            result = backend.match(
                batch=batch, book=scenario.book, audit=scenario.audit, timings=PhaseTimings()
            )
        assert len(scenario.audit.arrivals) == 1
        return MatchingContractVector.value(
            (result, scenario.audit, tuple(scenario.book.resting_orders()))
        )

    assert replay(rust_backend) == replay(PythonMatchingBackend())


def test_resting_snapshot_detects_mutation_and_poisoned_book(
    rust_backend: RustMatchingBackend,
) -> None:
    scenario = MarketScenario(rust_backend, mode="continuous", seed=1)
    book = scenario.book
    order = scenario.order(agent=1, side=1, cents=10000, quantity=1, tick=0)
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        book.insert(order)
        # Equality alone is not sufficient: True equals 1, but is not a
        # valid wire integer. Corruption must never be published or retried.
        order.quantity = True
        with pytest.raises(RuntimeError, match="fields changed"):
            book.remove(order.order_id)
        with pytest.raises(RuntimeError, match="discard"):
            book.resting_order_count()


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "price", "identity", "quantity", "counterparty", "flag", "bool"]
)
def test_native_clear_requires_exact_recorded_legs(
    fault: str, rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode="discrete", seed=1)
    book = scenario.book
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        book.insert(scenario.order(agent=1, side=-1, cents=10000, quantity=2, tick=0))
        book.insert(scenario.order(agent=2, side=1, cents=10000, quantity=2, tick=0))
        engine = book._engine
        legs = engine.clear()
        if fault == "missing":
            legs = legs[:-1]
        elif fault == "extra":
            legs.append(legs[0])
        else:
            identity, quantity, cents, arrived, other = legs[0]
            legs[0] = (
                identity + 1 if fault == "identity" else identity,
                quantity + 1 if fault == "quantity" else quantity,
                cents + 1 if fault == "price" else cents,
                not arrived if fault == "flag" else int(arrived) if fault == "bool" else arrived,
                other + 1 if fault == "counterparty" else other,
            )
        # Inject an inconsistent native reply after the operation has
        # mutated the native heap. The adapter may not fall back or retry.
        with patch.object(book, "_engine") as broken:
            broken.clear.return_value = legs
            with pytest.raises(RuntimeError, match="Native clear"):
                book.market_clear(current_time=0)
        with pytest.raises(RuntimeError, match="discard"):
            book.resting_order_count()


@pytest.mark.parametrize(
    "fault",
    [
        "quantity",
        "zero",
        "bool",
        "lineage",
        "missing_child",
        "extra_child",
        "foreign_child",
        "arrival",
        "waiting",
        "price",
        "resting",
        "resting_quantity",
    ],
)
def test_native_fill_requires_valid_split_and_final_projection(
    fault: str, rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode="continuous", seed=1)
    book = scenario.book
    with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
        book.insert(scenario.order(agent=1, side=-1, cents=10000, quantity=2, tick=0))
        incoming = scenario.order(agent=2, side=1, cents=10000, quantity=3, tick=0)
        engine = book._engine

        def corrupted_insert(*args: object) -> tuple:
            fills, resting, next_sequence = engine.insert(*args)
            arrival, waiting, quantity, cents, arrival_child, waiting_child = fills[0]
            assert arrival_child is not None
            if fault == "quantity":
                quantity += 1
            elif fault == "zero":
                quantity = 0
            elif fault == "bool":
                quantity = True
            elif fault == "lineage":
                arrival_child += 1
            elif fault == "missing_child":
                arrival_child = None
            elif fault == "extra_child":
                waiting_child = arrival_child + 1
            elif fault == "foreign_child":
                arrival_child -= 1 << SEQUENCE_BITS
            elif fault == "arrival":
                arrival += 1
            elif fault == "waiting":
                waiting += 1
            elif fault == "price":
                cents += 1
            elif fault == "resting":
                resting = None
            elif fault == "resting_quantity":
                resting = (resting[0], resting[1] + 1)
            fills[0] = (arrival, waiting, quantity, cents, arrival_child, waiting_child)
            return fills, resting, next_sequence

        with patch.object(book, "_engine", wraps=engine) as broken:
            broken.insert.side_effect = corrupted_insert
            with pytest.raises(RuntimeError, match="Native (fill|remainder|resting|child)"):
                book.insert(incoming)
        with pytest.raises(RuntimeError, match="discard"):
            book.resting_order_count()


def test_compact_native_reply_contains_only_dynamic_fields(
    rust_backend: RustMatchingBackend,
) -> None:
    """Freeze the actual FFI reply layout independently of the Python adapter."""
    market = 7
    base = CHILD_FLAG | (market << SEQUENCE_BITS)
    capacity = 1 << SEQUENCE_BITS
    engine = rust_backend._native.NativeBook(market)
    sell = (market, 80, 1, 1, None, -1, 5, 10000, 3, 10, 12, 1)
    buy = (market, 81, 2, 2, None, 1, 2, 10100, 3, 10, None, 2)
    assert engine.insert(sell, base, 0, capacity) == ([], (1, 5), 0)
    assert engine.insert(buy, base, 0, capacity) == ([(2, 1, 2, 10000, None, base)], None, 1)
    assert engine.clear() == [(2, 2, 10000, True, 1), (1, 2, 10000, False, 2)]
    # Removal still uses the original full wire; verify Rust retained the
    # immutable fields including the root, parent, owner, expiry and clock.
    assert engine.remove(base) == (market, 80, base, 1, 1, -1, 3, 10000, 3, 10, 12, 1)
    assert engine.resting_count() == 0


@pytest.mark.parametrize("clear_each", [True, False])
def test_native_arrival_run_matches_scalar_api(
    clear_each: bool, rust_backend: RustMatchingBackend
) -> None:
    market = 7
    base = CHILD_FLAG | (market << SEQUENCE_BITS)
    capacity = 1 << SEQUENCE_BITS
    start = (1 << 40) + 99
    wires = tuple(
        (market, owner, identity, identity, None, side, quantity, price, 0, 0, None, identity)
        for identity, (owner, side, quantity, price) in enumerate(
            [
                (0, -1, 2, 10000),
                (1, -1, 3, 10100),
                (2, 1, 7, 10200),
                (3, -1, 1, 10100),
                (0, -1, 1, 10200),
                (1, 1, 2, 9900),
            ],
            1,
        )
    )
    scalar = rust_backend._native.NativeBook(market)
    batched = rust_backend._native.NativeBook(market)
    expected = []
    cursor = start
    for wire in wires:
        reply = scalar.insert(wire, base, cursor, capacity)
        cursor = reply[2]
        expected.append((reply, scalar.clear() if clear_each else None))
    actual = batched.insert_many(wires, base, start, capacity, clear_each)
    assert actual == expected
    assert batched.clear() == scalar.clear()
    assert batched.resting_count() == scalar.resting_count() == 1
    assert batched.best_bid() == scalar.best_bid() == 9900
    assert batched.best_ask() == scalar.best_ask() is None
    assert batched.remove(wires[-1][2]) == scalar.remove(wires[-1][2])


@pytest.mark.parametrize("fault", ["quantity", "asset", "mode", "container"])
def test_native_arrival_run_prevalidates_later_input(
    fault: str, rust_backend: RustMatchingBackend
) -> None:
    market = 7
    base = CHILD_FLAG | (market << SEQUENCE_BITS)
    capacity = 1 << SEQUENCE_BITS
    engine = rust_backend._native.NativeBook(market)
    first = (market, 0, 1, 1, None, 1, 5, 10000, 0, 0, None, 1)
    second = (market, 1, 2, 2, None, -1, 5, 10000, 0, 0, None, 2)
    wires = (first, second)
    clear_each = True
    if fault == "quantity":
        wires = (first, (*second[:6], True, *second[7:]))
    elif fault == "asset":
        wires = (first, (market + 1, *second[1:]))
    elif fault == "mode":
        clear_each = 1
    else:
        wires = list(wires)
    with pytest.raises((TypeError, ValueError)):
        engine.insert_many(wires, base, 0, capacity, clear_each)
    assert engine.resting_count() == 0
    assert not engine.clear()
    # Pure input failures have not mutated the native book.
    assert len(engine.insert_many((first, second), base, 0, capacity, True)) == 2
    assert engine.resting_count() == 0


def test_native_partial_batch_failure_poisoned_book(rust_backend: RustMatchingBackend) -> None:
    market = 7
    base = CHILD_FLAG | (market << SEQUENCE_BITS)
    capacity = 1 << SEQUENCE_BITS
    engine = rust_backend._native.NativeBook(market)
    sell = (market, 0, 1, 1, None, -1, 1, 10000, 0, 0, None, 1)
    buy = (market, 1, 2, 2, None, 1, 2, 10000, 0, 0, None, 2)
    # First arrival commits. Second would need a new child beyond capacity.
    with pytest.raises(OverflowError, match="capacity exhausted"):
        engine.insert_many((sell, buy), base, capacity, capacity, True)
    operations = (
        engine.resting_count,
        engine.best_bid,
        engine.best_ask,
        engine.clear,
        lambda: engine.remove(1),
        lambda: engine.at_volume(1, 1),
        lambda: engine.insert(sell, base, 0, capacity),
        lambda: engine.insert_many((sell,), base, 0, capacity, True),
    )
    for operation in operations:
        with pytest.raises(RuntimeError, match="discard"):
            operation()


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
@pytest.mark.parametrize("limit", [1, 2])
def test_native_chunk_boundaries_never_change_economics(
    mode: str, limit: int, rust_backend: RustMatchingBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rust_backend, "_MAX_ARRIVAL_RUN", limit)
    reference = MarketScenario(PythonMatchingBackend(), mode=mode, seed=419)
    candidate = MarketScenario(rust_backend, mode=mode, seed=419)
    for tick in range(25):
        assert candidate.run_tick(tick) == reference.run_tick(tick)


@pytest.mark.parametrize("fault", ["missing", "extra", "reordered", "clear", "cursor"])
def test_native_inconsistent_batch_reply_fails_closed(
    fault: str, rust_backend: RustMatchingBackend
) -> None:
    scenario = MarketScenario(rust_backend, mode="continuous", seed=1)
    book = scenario.book
    scenario.audit.tick = 0
    events = tuple(
        scenario.order(agent=agent, side=-1, cents=10000, quantity=2, tick=0) for agent in (1, 2)
    )
    for seq, order in enumerate(events, 1):
        order.seq_num = seq
        scenario.audit.register_submission(order=order)
    batch = MarketBatch(
        scenario.ASSET, scenario.DAY, 0, "continuous", frozenset(scenario.OWNERS), events
    )
    engine = book._engine

    def corrupt(*args: object) -> list:
        replies = engine.insert_many(*args)
        if fault == "missing":
            return replies[:-1]
        if fault == "extra":
            return replies + [replies[-1]]
        if fault == "reordered":
            return list(reversed(replies))
        reply, legs = replies[0]
        if fault == "clear":
            replies[0] = (reply, None)
        else:
            fills, resting, cursor = reply
            replies[0] = ((fills, resting, cursor + 1), legs)
        return replies

    with (
        patch.object(book, "_engine", wraps=engine) as broken,
        TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET),
    ):
        broken.insert_many.side_effect = corrupt
        with pytest.raises(RuntimeError, match="Native"):
            rust_backend.match(batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings())
        assert book._prepared is None
        with pytest.raises(RuntimeError, match="discard"):
            book.resting_order_count()
        with pytest.raises(RuntimeError, match="discard"):
            book.drain_resting_changes()
        with pytest.raises(RuntimeError, match="discard"):
            rust_backend.match(batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings())


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_native_default_chunk_limit_on_large_sealed_batch(
    mode: str, rust_backend: RustMatchingBackend
) -> None:
    def run(backend: MatchingBackend) -> dict:
        scenario = MarketScenario(backend, mode=mode, seed=1)
        scenario.audit.tick = 0
        events = tuple(
            scenario.order(
                agent=number % len(scenario.OWNERS),
                side=1 if number % 2 else -1,
                cents=10000 + number % 3,
                quantity=1 + number % 5,
                tick=0,
            )
            for number in range(1025)
        )
        for seq, order in enumerate(events, 1):
            order.seq_num = seq
            scenario.audit.register_submission(order=order)
        batch = MarketBatch(
            scenario.ASSET, scenario.DAY, 0, mode, frozenset(scenario.OWNERS), events
        )
        book = scenario.book
        with TickContext.worker_execution(day=scenario.DAY, tick=0, asset_id=scenario.ASSET):
            if isinstance(backend, RustMatchingBackend):
                with patch.object(book, "_engine", wraps=book._engine) as engine:
                    result = backend.match(
                        batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
                    )
                    assert [len(call.args[0]) for call in engine.insert_many.call_args_list] == [
                        512,
                        512,
                        1,
                    ]
                    assert not engine.insert.called and engine.clear.call_count == 1
            else:
                result = backend.match(
                    batch=batch, book=book, audit=scenario.audit, timings=PhaseTimings()
                )
        return MatchingContractVector.value(
            (result, scenario.audit, scenario.snapshot(), book.drain_resting_changes(), events)
        )

    assert run(rust_backend) == run(PythonMatchingBackend())
