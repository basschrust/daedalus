"""Contract tests for the isolated matching job, including real spawn transport."""

from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MarketBatch, MatchResult, PythonMatchingBackend
from marketsim.market.fourheap import EventQueue, FourHeap, Order
from marketsim.market.fourheap.exchange_events import ModifyOrder
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext


def _order(
    *, market_id: int, agent_id: int, order_id: int, side: int, quantity: int, tick: int
) -> Order:
    return Order(
        asset_id=market_id,
        agent_id=agent_id,
        order_id=order_id,
        order_type=side,
        day=0,
        time=tick,
        quantity=quantity,
        price=Price(100),
        valid_until=tick + 5,
    )


def _run(*, batch: MarketBatch, book: FourHeap, audit: ExchangeAudit) -> tuple[int, dict]:
    """The actual production backend, without constructing a Security or Simulator."""
    with TickContext.worker_execution(day=batch.day, tick=batch.tick, asset_id=batch.asset_id):
        result = PythonMatchingBackend().match(
            batch=batch, book=book, audit=audit, timings=PhaseTimings()
        )
    # Compare complete values; Order equality by design compares only the ID.
    return os.getpid(), {
        "result": asdict(result),
        "audit": asdict(audit),
        "resting": [vars(order).copy() for order in book.resting_orders()],
        "midprices": dict(book.midprices),
        "allocator": book.child_ids.snapshot(),
    }


def _job(*, market_id: int, mode: str) -> tuple[MarketBatch, FourHeap, ExchangeAudit]:
    audit = ExchangeAudit(asset_id=market_id, day=0, tick=0)
    book = FourHeap(market_id=market_id, child_ids=MarketChildIds(market_id))
    book.bind_audit(audit=audit)
    # Independent logical identities per venue.
    buyer, seller = 2 * market_id, 2 * market_id + 1
    buy_ids, sell_ids = OwnedOrderIds(owner_id=buyer), OwnedOrderIds(owner_id=seller)
    original = _order(
        market_id=market_id,
        agent_id=buyer,
        order_id=buy_ids.next_root(),
        side=1,
        quantity=100,
        tick=0,
    )
    sell = _order(
        market_id=market_id,
        agent_id=seller,
        order_id=sell_ids.next_root(),
        side=-1,
        quantity=40,
        tick=1,
    )
    queue = EventQueue(asset_id=market_id, rand_seed=73)
    for order in (original, sell):
        audit.register_submission(order=order)
        queue.schedule_activity(order)
    for tick in (0, 1):
        audit.tick = tick
        batch = MarketBatch(
            market_id, 0, tick, mode, frozenset((buyer, seller)), tuple(queue.get_activities(tick))
        )
        _run(batch=batch, book=book, audit=audit)
    # Transfer a real resting child with an existing lineage and allocator state.
    # Increase the root total, causing a replacement after its first partial fill.
    command = ModifyOrder(
        agent_id=buyer,
        asset_id=market_id,
        day=0,
        time=2,
        request_id="replace",
        root_order_id=original.order_id,
        replacement_order_id=buy_ids.next_root(),
        new_total_quantity=125,
    )
    next_sell = _order(
        market_id=market_id,
        agent_id=seller,
        order_id=sell_ids.next_root(),
        side=-1,
        quantity=20,
        tick=2,
    )
    audit.register_submission(order=next_sell)
    queue.schedule_command(command)
    queue.schedule_activity(next_sell)
    audit.tick = 2
    return (
        MarketBatch(
            market_id, 0, 2, mode, frozenset((buyer, seller)), tuple(queue.get_activities(2))
        ),
        book,
        audit,
    )


def test_separate_market_batches_are_portable_and_schedule_independent() -> None:
    jobs = [_job(market_id=7, mode="continuous"), _job(market_id=9, mode="discrete")]
    original_states = [pickle.dumps(job) for job in jobs]
    references = {}
    # Serial reference executed in the opposite order from the spawn jobs.
    for payload in reversed(original_states):
        batch, book, audit = pickle.loads(payload)
        references[batch.asset_id] = _run(batch=batch, book=book, audit=audit)[1]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
        futures = [
            workers.submit(_run, batch=batch, book=book, audit=audit) for batch, book, audit in jobs
        ]
        for (batch, _, _), future in zip(jobs, futures, strict=True):
            pid, outcome = future.result(timeout=30)
            assert pid != os.getpid()
            assert outcome == references[batch.asset_id]
            assert outcome["allocator"]["market_id"] == batch.asset_id
            assert outcome["audit"]["executions"]
            assert outcome["audit"]["command_results"]
    # No mutation of the coordinator's copies, no cross-market allocator use.
    assert [pickle.dumps(job) for job in jobs] == original_states


def test_book_audit_callbacks_have_no_instrument_owner() -> None:
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.child_ids = MarketChildIds(7)
    book = market._create_order_book()
    assert book.order_audit_callback.__self__ is market._audit
    assert book.execution_audit_callback.__self__ is market._audit
    assert book.child_ids is market.child_ids
    restored_book, restored_audit = pickle.loads(pickle.dumps((book, market._audit)))
    assert restored_book.order_audit_callback.__self__ is restored_audit
    assert restored_book.execution_audit_callback.__self__ is restored_audit


@pytest.mark.parametrize("wrong", ["asset_id", "tick", "queue_position"])
def test_invalid_batch_is_rejected_before_any_order_or_audit_change(wrong: str) -> None:
    batch, book, audit = _job(market_id=7, mode="continuous")
    if wrong == "asset_id":
        batch = replace(batch, asset_id=9)
    elif wrong == "tick":
        batch = replace(batch, tick=3)
    else:
        order = next(event for event in batch.events if isinstance(event, Order))
        order.seq_num = 99
    before = pickle.dumps((book, audit))
    with pytest.raises(ValueError):
        _run(batch=batch, book=book, audit=audit)
    assert pickle.dumps((book, audit)) == before


def test_worker_market_context_rejects_another_markets_book() -> None:
    batch, book, audit = _job(market_id=7, mode="continuous")
    with TickContext.worker_execution(day=0, tick=2, asset_id=9):
        with pytest.raises(RuntimeError, match="different executing market"):
            PythonMatchingBackend().match(
                batch=batch, book=book, audit=audit, timings=PhaseTimings()
            )


def test_result_clock_is_verified_before_instrument_publication() -> None:
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.matched_orders = []
    with pytest.raises(ValueError, match="another market or tick"):
        market.apply_matching_result(
            result=MatchResult(9, 0, 2, (), ()), current_time=2, timings=PhaseTimings()
        )
    assert market.matched_orders == []


def test_security_uses_the_backend_book_factory() -> None:
    class RecordingBackend(PythonMatchingBackend):
        def __init__(self) -> None:
            self.created: list[int] = []

        def create_book(
            self, *, asset_id: int, child_ids: MarketChildIds, audit: ExchangeAudit
        ) -> FourHeap:
            self.created.append(asset_id)
            return super().create_book(asset_id=asset_id, child_ids=child_ids, audit=audit)

    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.child_ids = MarketChildIds(7)
    backend = RecordingBackend()
    market._matching_backend = backend
    book = market._create_order_book()
    assert backend.created == [7]
    assert book.child_ids is market.child_ids
    assert book.execution_audit_callback.__self__ is market._audit
