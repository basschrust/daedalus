"""The queue seals a complete batch, canonicalizes then seed-shuffles it."""

from concurrent.futures import ThreadPoolExecutor
from pickle import dumps, loads
from types import SimpleNamespace

import pytest

from marketsim.market.fourheap.event_queue import EventQueue


def _events(tick: int, count: int = 36):
    return [
        SimpleNamespace(
            day=3,
            time=tick,
            agent_id=i // 3,
            asset_id=12,
            order_type=1 if i % 2 else -1,
            price=100 + i % 11,
            quantity=1 + i % 7,
            order_id=1000 + i + 100 * tick,
        )
        for i in range(count)
    ]


def test_canonical_sort_and_seeded_shuffle_ignore_message_arrival_order():
    orders = _events(5)
    a, b = EventQueue(117), EventQueue(117)
    for order in orders:
        a.schedule_activity(order)
    for order in reversed(orders):
        b.schedule_activity(order)
    first = [order.order_id for order in a.get_activities(5)]
    second = [order.order_id for order in b.get_activities(5)]
    assert first == second
    assert sorted(first) == sorted(order.order_id for order in orders)
    assert a.debug_snapshot()["shuffled_ids"] == tuple(first)
    assert a.debug_snapshot()["canonical_ids"] != tuple(first)
    assert all(o.seq_num is not None for o in orders)
    assert {o.seq_num for o in orders} == set(range(1, len(orders) + 1))


def test_tick_seed_does_not_depend_on_previous_tick_activity():
    a, b = EventQueue(12), EventQueue(12)
    for order in _events(1, 71):
        a.schedule_activity(order)
    for order in _events(2):
        a.schedule_activity(order)
    for order in reversed(_events(2)):
        b.schedule_activity(order)
    a.get_activities(1)
    result_a = [order.order_id for order in a.get_activities(2)]
    result_b = [order.order_id for order in b.get_activities(2)]
    assert result_a == result_b


def test_no_late_submissions_after_sealing_tick():
    queue = EventQueue(45)
    queue.schedule_activity(_events(4, 1)[0])
    queue.seal_tick(4)
    with pytest.raises(RuntimeError, match="sealed tick"):
        queue.schedule_activity(_events(4, 2)[1])
    assert len(queue.get_activities(4)) == 1
    queue.schedule_activity(_events(5, 1)[0])
    queue.get_activities(5)
    with pytest.raises(RuntimeError, match="sealed tick"):
        queue.schedule_activity(_events(5, 2)[1])


def test_batch_collection_can_be_concurrent_before_explicit_seal():
    queue = EventQueue(67)
    orders = _events(9, 300)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(queue.schedule_activity, reversed(orders)))
    queue.seal_tick(9)
    assert len(queue.get_activities(9)) == 300


def test_queue_checkpoint_restores_seed_and_pending_orders():
    queue = EventQueue(100)
    queue.rand.seed(12345678)  # Simulator.sod() convention
    for order in _events(7):
        queue.schedule_activity(order)
    restored = loads(dumps(queue))
    assert [o.order_id for o in queue.get_activities(7)] == [
        o.order_id for o in restored.get_activities(7)
    ]
    assert restored.debug_snapshot() == queue.debug_snapshot()
