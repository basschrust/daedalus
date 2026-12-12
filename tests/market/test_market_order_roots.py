"""Root order lineage stays stable across all internal remainder generations."""

from marketsim.market.fourheap import FourHeap
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price


def _order(side, quantity, agent):
    return Order(
        price=Price("100"),
        order_type=side,
        quantity=quantity,
        agent_id=agent,
        day=0,
        time=1,
        asset_id=7,
    )


def _market():
    market = object.__new__(Security)
    market.submitted_orders = []
    market._order_remainders = {}
    market._order_cancellations = {}
    market._order_audit_tick = 1
    market.matched_orders = []
    market.order_book = FourHeap(market_id=7)
    market.order_book.order_audit_callback = market._record_order_audit
    return market


def _submit(market, order):
    market.submitted_orders.append(market._order_record(order))
    market.order_book.insert(order)


def test_original_and_multiple_generations_have_one_root_id():
    market = _market()
    root = _order(BUY, 10, 11)
    _submit(market, root)
    for index, volume in enumerate((4, 3), start=1):
        sell = _order(SELL, volume, 11 + index)
        _submit(market, sell)
        market.matched_orders.extend(market.order_book.market_clear(current_time=index))

    records = {r["order_id"]: r for r in market._build_order_audit_rows()}
    descendants = [
        record
        for record in records.values()
        if record["order_id"] != root.order_id and record["agent_id"] == root.agent_id
    ]
    assert len(descendants) == 2
    assert records[root.order_id]["root_order_id"] == root.order_id
    assert all(r["root_order_id"] == root.order_id for r in descendants)
    first = next(r for r in descendants if r["parent_id"] == root.order_id)
    second = next(r for r in descendants if r["parent_id"] == first["order_id"])
    assert second["root_order_id"] == root.order_id
    assert records[root.order_id]["executed_quantity"] == 7
    assert records[root.order_id]["status"] == "PARTIALLY_EXECUTED"


def test_independent_original_orders_are_own_roots():
    market = _market()
    one = _order(BUY, 2, 11)
    two = _order(SELL, 3, 12)
    market.submitted_orders.extend([market._order_record(one), market._order_record(two)])
    rows = market._build_order_audit_rows()
    assert all(r["root_order_id"] == r["order_id"] for r in rows)
    assert all(r["parent_id"] is None for r in rows)


def test_unmatched_descendant_preserves_parent_and_root():
    market = _market()
    root = _order(BUY, 10, 11)
    _submit(market, root)
    sell = _order(SELL, 4, 12)
    _submit(market, sell)
    market.matched_orders.extend(market.order_book.market_clear(current_time=1))
    rows = market._build_order_audit_rows()
    child = next(r for r in rows if r["parent_id"] == root.order_id)
    assert child["root_order_id"] == root.order_id
    assert child["quantity"] == 6
    assert child["status"] == "UNMATCHED"
