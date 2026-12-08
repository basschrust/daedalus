"""Regression: default event queues must inherit the configured global seed."""

import random
from types import SimpleNamespace

from marketsim.market.fourheap.event_queue import EventQueue


def _queue_orders(seed: int) -> tuple[list[int], list[int]]:
    random.seed(seed)
    results = []
    for _ in range(2):
        queue = EventQueue()
        for number in range(30):
            queue.schedule_activity(SimpleNamespace(time=1, number=number))
        results.append([order.number for order in queue.get_activities(1)])
    return results[0], results[1]


def test_fresh_runs_with_same_yaml_seed_have_same_event_order():
    assert _queue_orders(67) == _queue_orders(67)


def test_different_yaml_seeds_change_event_order():
    assert _queue_orders(67) != _queue_orders(68)


def test_distinct_queues_get_distinct_deterministic_streams():
    first, second = _queue_orders(67)
    assert first != second


def test_checkpoint_restores_default_queue_seed_sequence():
    random.seed(1907)
    first = EventQueue()
    saved_global_state = random.getstate()
    expected = [EventQueue().rand.random() for _ in range(3)]
    random.seed(999)
    random.setstate(saved_global_state)
    assert [EventQueue().rand.random() for _ in range(3)] == expected
    assert isinstance(first, EventQueue)


def test_explicit_queue_seed_remains_independent_of_global_state():
    random.seed(4)
    before = random.getstate()
    queue = EventQueue(rand_seed=123)
    assert random.getstate() == before
    assert queue.rand.random() == random.Random(123).random()
