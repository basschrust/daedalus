"""Counterfactual invariance of incoming order priorities."""

import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders


def _schedule(queue, order_ids, tick=3):
    for order_id in order_ids:
        queue.schedule_activity(SimpleNamespace(time=tick, order_id=order_id))


def _consume(queue, tick=3):
    orders = queue.get_activities(tick)
    assert [order.seq_num for order in orders] == list(range(1, len(orders) + 1))
    ids = [order.order_id for order in orders]
    assert queue.debug_snapshot()["shuffled_ids"] == tuple(ids)
    return ids


@pytest.mark.parametrize("seed", [0, 17, 12345, 2**127 + 19])
def test_adding_or_removing_orders_preserves_relative_order(seed):
    # Explicit, persistent IDs: 100 standard actors and one additional actor.
    original = [(agent_id << 40) + ordinal for agent_id in range(1, 101) for ordinal in range(3)]
    extra = [(101 << 40) + ordinal for ordinal in range(7)]
    removed = set(original[::5])
    baseline = EventQueue(rand_seed=seed)
    expanded = EventQueue(rand_seed=seed)
    reduced = EventQueue(rand_seed=seed)
    _schedule(baseline, original)
    _schedule(expanded, extra + list(reversed(original)))
    _schedule(reduced, [i for i in original if i not in removed])
    expected = _consume(baseline)
    actual = _consume(expanded)
    assert set(actual) == set(original + extra)
    assert [i for i in actual if i not in extra] == expected
    assert _consume(reduced) == [i for i in expected if i not in removed]


def test_priorities_do_not_depend_on_economic_order_fields():
    first = EventQueue(rand_seed=7)
    second = EventQueue(rand_seed=7)
    for i in range(40):
        first.schedule_activity(SimpleNamespace(time=3, order_id=i, price=i + 1, quantity=5))
        second.schedule_activity(SimpleNamespace(time=3, order_id=i, price=100 - i, quantity=10))
    assert _consume(first) == _consume(second)


def test_priority_collision_is_resolved_by_order_id(monkeypatch):
    monkeypatch.setattr(EventQueue, "_order_priority", staticmethod(lambda seed, order_id: 0))
    first = EventQueue(rand_seed=7)
    second = EventQueue(rand_seed=7)
    _schedule(first, [9, 2, 5])
    _schedule(second, [8, 5, 2, 9])
    assert _consume(first) == [2, 5, 9]
    assert _consume(second) == [2, 5, 8, 9]


def test_priorities_are_isolated_from_earlier_batches_and_rng_draws():
    first = EventQueue(rand_seed=19)
    second = EventQueue(rand_seed=19)
    _schedule(first, range(100), tick=1)
    _consume(first, tick=1)
    for _ in range(50):
        first.rand.random()
    _schedule(first, range(100, 140))
    _schedule(second, range(100, 140))
    assert _consume(first) == _consume(second)


def test_seed_and_tick_change_order_priorities():
    queues = [EventQueue(rand_seed=seed) for seed in (17, 18, 17)]
    for queue, tick in zip(queues, (3, 3, 4), strict=True):
        _schedule(queue, range(40), tick=tick)
    a, b, c = [_consume(q, t) for q, t in zip(queues, (3, 3, 4), strict=True)]
    assert a != b
    assert a != c


def test_priority_order_is_preserved_through_queue_pickle():
    queue = EventQueue(rand_seed=21)
    _schedule(queue, range(20), tick=1)
    _consume(queue, tick=1)
    _schedule(queue, range(20, 60))
    restored = pickle.loads(pickle.dumps(queue))
    assert _consume(queue) == _consume(restored)
    assert queue.debug_snapshot() == restored.debug_snapshot()
    with pytest.raises(RuntimeError, match="sealed tick"):
        _schedule(restored, [100])


def test_empty_batch_remains_empty_and_sealed():
    queue = EventQueue(rand_seed=9)
    assert _consume(queue) == []
    with pytest.raises(RuntimeError, match="sealed tick"):
        _schedule(queue, [10])


def test_detached_batch_matches_stage4f8_golden_mixed_ordering() -> None:
    # Fixed receipt captured with the preceding implementation, not computed
    # by comparing two executions of the new ordering code.
    queue = EventQueue(rand_seed=8675309, asset_id=3)
    for identity in (51, 19, 3, 101, 44, 7, 92, 17):
        queue.schedule_activity(
            SimpleNamespace(
                time=5,
                order_id=identity,
                agent_id=identity,
                asset_id=3,
                price=100,
                quantity=2,
                order_type=1,
                day=2,
            )
        )
    for owner in (51, 3, 17):
        queue.schedule_command(
            CancelAllOrders(
                agent_id=owner,
                asset_id=3,
                day=2,
                time=5,
                request_id="withdraw-old",
                resting_before_tick=5,
            )
        )
    queue.schedule_activity(SimpleNamespace(time=6, order_id=200))
    arrivals = queue.drain_sealed(current_time=5)
    assert all(not hasattr(order, "seq_num") for order in arrivals.orders)
    assert queue.debug_snapshot() == {}
    with pytest.raises(RuntimeError, match="sealed tick"):
        queue.schedule_activity(SimpleNamespace(time=5, order_id=999))
    # Actual wire round trip: no local orders or mutable queue are transferred.
    events, receipt = EventQueue.order_sealed(arrivals=pickle.loads(pickle.dumps(arrivals)))
    receipt.validate_for(arrivals=arrivals)
    queue.record_ordering(receipt=receipt)
    assert queue.debug_snapshot() == {
        "tick": 5,
        "seed": 245296348760379505497397188415123055690,
        "canonical_ids": (3, 7, 17, 19, 44, 51, 92, 101),
        "shuffled_ids": (3, 51, 101, 92, 17, 7, 19, 44),
        "shuffled_events": (
            ("Order", 3),
            ("Order", 51),
            ("Order", 101),
            ("CancelAllOrders", (17, "withdraw-old")),
            ("CancelAllOrders", (51, "withdraw-old")),
            ("CancelAllOrders", (3, "withdraw-old")),
            ("Order", 92),
            ("Order", 17),
            ("Order", 7),
            ("Order", 19),
            ("Order", 44),
        ),
    }
    assert [event.seq_num for event in events if hasattr(event, "seq_num")] == [
        1,
        2,
        3,
        7,
        8,
        9,
        10,
        11,
    ]
    assert all(not hasattr(order, "seq_num") for order in arrivals.orders)
    assert [order.order_id for order in queue.get_activities(6)] == [200]
    # Reject stale/cross-market/incomplete replies; a receipt cannot publish
    # a different market's ordering or silently omit one instruction.
    for bad in (
        replace(receipt, asset_id=4),
        replace(receipt, tick=6),
        replace(receipt, seed=0),
        replace(receipt, canonical_ids=receipt.canonical_ids[:-1]),
        replace(receipt, shuffled_ids=receipt.shuffled_ids[:-1]),
        replace(receipt, shuffled_events=receipt.shuffled_events[:-1]),
        replace(receipt, shuffled_events=None),
    ):
        with pytest.raises(ValueError, match="receipt"):
            bad.validate_for(arrivals=arrivals)
