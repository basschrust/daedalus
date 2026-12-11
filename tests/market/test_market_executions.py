"""Canonical one-row-per-match execution ledger tests."""

from __future__ import annotations

from marketsim.market.fourheap import FourHeap
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price


def _order(*, side: int, agent: int, quantity: int, price: str) -> Order:
    return Order(
        asset_id=7,
        agent_id=agent,
        order_type=side,
        quantity=quantity,
        price=Price(price),
        day=0,
        time=4,
    )


def _market() -> Security:
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market._order_audit_tick = 4
    market._executions = []
    market._exchange_event_seq = 0
    market._arrival_seq = 0
    market._execution_seq = 0
    market.order_book = FourHeap(market_id=7)
    market.order_book.execution_audit_callback = market._record_execution
    return market


def test_one_canonical_execution_for_two_legacy_legs():
    market = _market()
    buy = _order(side=BUY, agent=11, quantity=6, price="100")
    sell = _order(side=SELL, agent=12, quantity=6, price="100")

    market.order_book.insert(buy)
    market.order_book.current_arrival_seq = 1
    market.order_book.insert(sell)
    legs = market.order_book.market_clear(current_time=4)

    assert len(legs) == 2  # existing account-level ledger remains unchanged
    assert len(market._executions) == 1
    execution = market._executions[0]
    assert execution["execution_id"] == "7:0:1"
    assert (execution["day"], execution["time_tick"], execution["event_seq"]) == (0, 4, 1)
    assert execution["arrival_seq"] == 1
    assert execution["buy_order_id"] == buy.order_id
    assert execution["sell_order_id"] == sell.order_id
    assert execution["buy_agent_id"] == 11
    assert execution["sell_agent_id"] == 12
    assert execution["aggressor_order_id"] == sell.order_id
    assert execution["passive_order_id"] == buy.order_id
    assert execution["quantity"] == 6
    assert float(execution["price"]) == 100
    assert execution["trading_phase"] == "continuous"


def test_one_arrival_can_generate_multiple_price_distinct_executions():
    market = _market()
    high = _order(side=BUY, agent=11, quantity=3, price="103")
    low = _order(side=BUY, agent=12, quantity=2, price="101")
    sell = _order(side=SELL, agent=13, quantity=5, price="100")

    market.order_book.insert(high)
    market.order_book.insert(low)
    market.order_book.current_arrival_seq = 7
    market.order_book.insert(sell)
    legs = market.order_book.market_clear(current_time=4)

    assert len(legs) == 4
    assert len(market._executions) == 2
    assert [float(row["price"]) for row in market._executions] == [103, 101]
    assert [row["quantity"] for row in market._executions] == [3, 2]
    assert [row["event_seq"] for row in market._executions] == [1, 2]
    assert [row["arrival_seq"] for row in market._executions] == [7, 7]
    assert {row["execution_id"] for row in market._executions} == {"7:0:1", "7:0:2"}
    assert sum(row["quantity"] for row in market._executions) == 5


def test_buy_arrival_is_recorded_as_aggressor():
    market = _market()
    sell = _order(side=SELL, agent=12, quantity=3, price="99")
    buy = _order(side=BUY, agent=11, quantity=3, price="100")

    market.order_book.insert(sell)
    market.order_book.current_arrival_seq = 2
    market.order_book.insert(buy)

    row = market._executions[0]
    assert row["aggressor_order_id"] == buy.order_id
    assert row["passive_order_id"] == sell.order_id
    assert row["buy_order_id"] == buy.order_id
    assert row["sell_order_id"] == sell.order_id
    assert row["buy_agent_id"] == 11
    assert row["sell_agent_id"] == 12


def test_no_execution_record_for_unmatched_order():
    market = _market()
    market.order_book.insert(_order(side=BUY, agent=11, quantity=5, price="100"))
    assert market._executions == []
