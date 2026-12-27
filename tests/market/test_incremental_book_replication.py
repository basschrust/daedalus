"""Resting-order replication preserves both values and exact traversal order."""

from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from unittest.mock import Mock

import pytest

from marketsim.market.execution.book_updates import BookPhase, RestingBookDelta, RestingOrderChanges
from marketsim.market.execution.remote_book import RemoteBook
from marketsim.market.fourheap.fourheap import FourHeap
from marketsim.market.fourheap.order import Order
from marketsim.market.fourheap.order_queue import OrderQueue
from marketsim.market.market_data.resting_observations import RestingObservationIndex
from marketsim.market.price import Price
from marketsim.utils.tick_phases import TickContext


def order(*, identity: int, side: int = 1, quantity: int = 4) -> Order:
    return Order(
        order_id=identity,
        agent_id=0,
        asset_id=7,
        day=0,
        time=0,
        order_type=side,
        quantity=quantity,
        price=Price(90 if side == 1 else 110),
        valid_until=10,
        seq_num=identity + 1,
    )


def capture(*, book: FourHeap, tick: int, phase: BookPhase) -> RestingBookDelta:
    return RestingBookDelta(
        asset_id=7,
        day=0,
        tick=tick,
        phase=phase,
        changes=book.drain_resting_changes(),
        order_count=book.resting_order_count(),
        best_bid=book.get_best_bid(),
        best_ask=book.get_best_ask(),
    )


def replicate(*, replica: RemoteBook, delta: RestingBookDelta) -> None:
    # Use the actual multiprocessing serialization path.
    received = ForkingPickler.loads(ForkingPickler.dumps(delta))
    replica.validate(delta=received)
    replica.publish(delta=received, midprice=None)


def assert_equivalent(*, replica: RemoteBook, book: FourHeap) -> None:
    for side in (None, 1, -1):
        # Order.__eq__ only compares IDs. Compare every field, including lineage,
        # validity, quantity and seq_num, in exact original order.
        assert [vars(x) for x in replica.resting_orders(side=side)] == [
            vars(x) for x in book.resting_orders(side=side)
        ]
    assert replica.get_best_bid() == book.get_best_bid()
    assert replica.get_best_ask() == book.get_best_ask()
    for volume in (1, 4, 17, 20000):
        assert replica.get_bid_at_volume(volume) == book.get_bid_at_volume(volume)
        assert replica.get_ask_at_volume(volume) == book.get_ask_at_volume(volume)


def test_sparse_delta_preserves_deep_book_without_scanning_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = FourHeap(market_id=7)
    book.start_resting_replication()
    replica = RemoteBook(market_id=7, day=0)
    replicate(replica=replica, delta=capture(book=book, tick=0, phase="prepare"))
    for identity in range(1, 2001):
        book.insert(order(identity=identity, side=1 if identity % 2 else -1))
    first = capture(book=book, tick=0, phase="match")
    assert len(first.changes.upserts) == 2000
    replicate(replica=replica, delta=first)
    assert_equivalent(replica=replica, book=book)
    before = tuple(replica.resting_orders())
    full_payload_bytes = len(ForkingPickler.dumps(tuple(book.resting_orders())))

    # A full iteration is allowed for other economics (e.g. expiry), but not
    # to discover replication changes after a mutation.
    with monkeypatch.context() as local:

        def unexpected_scan(*, side: int | None = None) -> None:
            raise AssertionError("Replica transport scanned the live book")

        local.setattr(book, "resting_orders", unexpected_scan)
        unchanged = capture(book=book, tick=1, phase="prepare")
        assert unchanged.changes == RestingOrderChanges((), ())
        replicate(replica=replica, delta=unchanged)
        assert all(a is b for a, b in zip(before, replica.resting_orders(), strict=True))
        book.remove(41)
        # Quantity merge: identity and insertion position remain unchanged.
        book.buy_unmatched.add_order(order(identity=61, quantity=3))
        book.insert(order(identity=2001))
        # Not resting at any barrier: never transmit the transient order.
        book.insert(order(identity=2002, side=-1))
        book.remove(2002)
        delta = capture(book=book, tick=1, phase="match")
    assert delta.changes.removed_ids == (41,)
    assert [(o.order_id, o.quantity) for o in delta.changes.upserts] == [(61, 7), (2001, 4)]
    assert len(ForkingPickler.dumps(delta)) < full_payload_bytes // 100
    replicate(replica=replica, delta=delta)
    assert_equivalent(replica=replica, book=book)
    unchanged = capture(book=book, tick=2, phase="prepare")
    assert not unchanged.changes.upserts and not unchanged.changes.removed_ids
    replicate(replica=replica, delta=unchanged)


def test_order_queue_journal_handles_reinsert_merge_and_clear() -> None:
    queue = OrderQueue(is_max_heap=True)
    queue.add_order(order(identity=1))
    queue.add_order(order(identity=2))
    queue.start_resting_replication()
    first = queue.drain_resting_changes()
    assert [o.order_id for o in first.upserts] == [1, 2]
    first_order = queue.pop_best_order()
    assert first_order is not None and first_order.order_id == 1
    queue.add_order(first_order)
    queue.add_order(order(identity=1, quantity=3))
    second = queue.drain_resting_changes()
    assert second.removed_ids == (1,)
    assert [o.order_id for o in second.upserts] == [1]
    assert list(queue.order_dict) == [2, 1]
    assert first.upserts[0].quantity == 4  # not aliased to the later merge
    assert second.upserts[0].quantity == 7
    queue.add_order(order(identity=3))
    queue.clear()
    third = queue.drain_resting_changes()
    assert third.removed_ids == (2, 1)
    assert third.upserts == ()
    assert queue.drain_resting_changes() == RestingOrderChanges((), ())


def test_replica_rejects_bad_deltas_before_changing_state() -> None:
    book = FourHeap(market_id=7)
    book.start_resting_replication()
    replica = RemoteBook(market_id=7, day=0)
    first = capture(book=book, tick=0, phase="prepare")
    replicate(replica=replica, delta=first)
    book.insert(order(identity=1))
    book.insert(order(identity=2))
    match = capture(book=book, tick=0, phase="match")
    replicate(replica=replica, delta=match)
    before = tuple(replica.resting_orders())
    book.remove(1)
    update = capture(book=book, tick=1, phase="prepare")
    wrong_asset = order(identity=3)
    wrong_asset.asset_id = 8
    for invalid in (
        replace(update, asset_id=8),
        replace(update, day=1),
        replace(update, tick=0),
        replace(update, phase="match"),
        replace(update, order_count=100),
        replace(update, best_bid=float("-inf")),
        replace(update, changes=RestingOrderChanges((1, 1), ())),
        replace(update, changes=RestingOrderChanges((99,), ())),
        replace(update, changes=RestingOrderChanges((1,), (wrong_asset,))),
        replace(update, changes=RestingOrderChanges((1,), (order(identity=2, side=-1),))),
        replace(update, changes=RestingOrderChanges((1,), (order(identity=3), order(identity=3)))),
    ):
        with pytest.raises(ValueError):
            replica.validate(delta=invalid)
        assert all(a is b for a, b in zip(before, replica.resting_orders(), strict=True))
    replicate(replica=replica, delta=update)
    assert_equivalent(replica=replica, book=book)
    with pytest.raises(ValueError, match="clock"):
        replica.validate(delta=update)


def test_remote_observation_index_coalesces_match_and_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = FourHeap(market_id=7)
    book.start_resting_replication()
    replica = RemoteBook(market_id=7, day=0)
    replicate(replica=replica, delta=capture(book=book, tick=0, phase="prepare"))
    index = RestingObservationIndex(book=replica, day=0)
    with TickContext.worker_decision(day=0, tick=0, agent_id=0):
        assert index.for_owner(agent_id=0, tick=0) == ()
    for identity in range(1, 2001):
        book.insert(order(identity=identity))
    replicate(replica=replica, delta=capture(book=book, tick=0, phase="match"))
    replicate(replica=replica, delta=capture(book=book, tick=1, phase="prepare"))
    with TickContext.worker_decision(day=0, tick=1, agent_id=0):
        first = index.for_owner(agent_id=0, tick=1)
        assert len(first) == 2000

    # Changed quantity, removed order, and a transient order in the next
    # preparation. No book scan and no fresh DTOs for the other 1998 entries.
    book.buy_unmatched.add_order(order(identity=2, quantity=3))
    book.remove(3)
    book.insert(order(identity=2001))
    replicate(replica=replica, delta=capture(book=book, tick=1, phase="match"))
    book.remove(2001)
    replicate(replica=replica, delta=capture(book=book, tick=2, phase="prepare"))
    monkeypatch.setattr(
        replica, "resting_orders", Mock(side_effect=AssertionError("unexpected full book scan"))
    )
    with TickContext.worker_decision(day=0, tick=2, agent_id=0):
        second = index.for_owner(agent_id=0, tick=2)
        assert len(second) == 1999
        original = {obs.order_id: obs for obs in first}
        assert all(obs is original[obs.order_id] for obs in second if obs.order_id != 2)
        assert second[1].quantity == 7 and first[1].quantity == 4
        assert second[1] is not first[1]
        with pytest.raises(RuntimeError):
            index.for_owner(agent_id=1, tick=2)
    replicate(replica=replica, delta=capture(book=book, tick=2, phase="match"))
    replicate(replica=replica, delta=capture(book=book, tick=3, phase="prepare"))
    with TickContext.worker_decision(day=0, tick=3, agent_id=0):
        assert index.for_owner(agent_id=0, tick=3) is second
