"""Deterministic EventQueue ordering regression tests."""

from marketsim.market.fourheap.constants import BUY
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price


def test_seeded_shuffle_is_independent_of_submission_append_order():
    # Simulate different interleavings of agents running concurrently:
    # the set of orders and the stream seed are unchanged.
    orders = [
        Order(
            price=Price(100 + index),
            order_type=BUY,
            quantity=5 + index,
            agent_id=index + 10,
            day=0,
            time=3,
            asset_id=7,
        )
        for index in range(12)
    ]
    first = EventQueue(rand_seed=12345)
    reversed_queue = EventQueue(rand_seed=12345)
    for order in orders:
        first.schedule_activity(order)
    for order in reversed(orders):
        reversed_queue.schedule_activity(order)

    expected = [order.order_id for order in first.get_activities(3)]
    result = [order.order_id for order in reversed_queue.get_activities(3)]

    assert expected == result
    assert sorted(result) == sorted(order.order_id for order in orders)


def test_same_seed_replay_is_stable_across_multiple_ticks():
    orders = [
        Order(
            price=Price("50"),
            order_type=BUY,
            quantity=1,
            agent_id=i,
            day=0,
            time=i % 2,
            asset_id=7,
        )
        for i in range(16)
    ]
    queues = [EventQueue(rand_seed=17), EventQueue(rand_seed=17)]
    for order in orders:
        queues[0].schedule_activity(order)
    for order in reversed(orders):
        queues[1].schedule_activity(order)

    for tick in (0, 1):
        a = [o.order_id for o in queues[0].get_activities(tick)]
        b = [o.order_id for o in queues[1].get_activities(tick)]
        assert a == b
