"""Partial-fill lineage is constant-time and child IDs are market-owned."""

from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, child_order_parts


def test_repeated_remainders_have_constant_time_root_lookup():
    ids = MarketChildIds(17)
    root = Order(
        price=Price(100),
        order_type=1,
        quantity=100,
        agent_id=11,
        day=0,
        time=5,
        asset_id=17,
    )
    root.seq_num = 7
    previous = root
    for depth in range(1, 15):
        next_order = previous.copy_and_decrease(1, child_ids=ids)
        assert next_order.parent_id == previous.order_id
        assert next_order.root_order_id == root.order_id
        assert next_order.seq_num == 7
        assert child_order_parts(next_order.order_id) == (17, depth - 1)
        assert previous.quantity == 1
        previous = next_order


def test_independent_markets_cannot_collide_even_with_same_root():
    a, b = MarketChildIds(17), MarketChildIds(18)
    assert a.next_child() != b.next_child()
