"""Integration: remainders created by the matching engine use the market owner."""

from marketsim.market.fourheap import FourHeap
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds, child_order_parts


def _order(side: int, qty: int, agent_id: int) -> Order:
    return Order(
        price=Price(100),
        order_type=side,
        quantity=qty,
        agent_id=agent_id,
        day=0,
        time=1,
        asset_id=7,
    )


def test_two_remainders_from_one_root_use_the_same_market_allocator():
    owner = MarketChildIds(7)
    book = FourHeap(market_id=7, child_ids=owner)
    root = _order(1, 10, 11)
    book.insert(root)
    book.insert(_order(-1, 4, 12))
    first = next(iter(book.buy_unmatched.order_dict.values()))
    assert first.parent_id == root.order_id
    assert first.root_order_id == root.order_id
    assert child_order_parts(first.order_id) == (7, 0)

    book.market_clear(current_time=1)
    book.insert(_order(-1, 3, 13))
    second = next(iter(book.buy_unmatched.order_dict.values()))
    assert second.parent_id == first.order_id
    assert second.root_order_id == root.order_id
    assert child_order_parts(second.order_id) == (7, 1)


def test_recreated_order_book_keeps_market_counter_state():
    owner = MarketChildIds(7)
    first_book = FourHeap(market_id=7, child_ids=owner)
    first_book.insert(_order(1, 10, 1))
    first_book.insert(_order(-1, 4, 2))
    new_book = FourHeap(market_id=7, child_ids=owner)
    new_book.insert(_order(1, 10, 3))
    new_book.insert(_order(-1, 3, 4))
    child = next(iter(new_book.buy_unmatched.order_dict.values()))
    assert child_order_parts(child.order_id) == (7, 1)
