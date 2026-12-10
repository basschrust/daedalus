"""Regression: event queues never depend on process-global random state."""

import random
from types import SimpleNamespace

from marketsim.market.fourheap.event_queue import EventQueue


def _queue_orders(seed: int) -> list[int]:
    queue = EventQueue(rand_seed=seed)
    for number in range(30):
        queue.schedule_activity(SimpleNamespace(time=1, number=number))
    return [order.number for order in queue.get_activities(1)]


def test_fresh_queues_with_same_seed_have_same_event_order():
    assert _queue_orders(67) == _queue_orders(67)


def test_different_seeds_change_event_order():
    assert _queue_orders(67) != _queue_orders(68)


def test_distinct_queues_get_distinct_deterministic_streams():
    assert _queue_orders(67) != _queue_orders(123)


def test_default_queue_does_not_consume_global_random_state():
    random.seed(1907)
    before = random.getstate()
    first = EventQueue()
    second = EventQueue()
    assert random.getstate() == before
    # Unseeded standalone queues have the same placeholder state until seeded.
    assert first.rand.getstate() == second.rand.getstate()


def test_default_queue_is_independent_of_global_state():
    random.seed(4)
    first = EventQueue().rand.getstate()
    random.seed(999)
    second = EventQueue().rand.getstate()
    assert first == second


def test_explicit_queue_seed_remains_independent_of_global_state():
    random.seed(4)
    before = random.getstate()
    queue = EventQueue(rand_seed=123)
    assert random.getstate() == before
    assert queue.rand.random() == random.Random(123).random()
