"""Counterfactual invariance of incoming order priorities."""

import pickle
from types import SimpleNamespace

import pytest

from marketsim.market.fourheap.event_queue import EventQueue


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
