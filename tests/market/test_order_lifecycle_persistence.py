"""Persistence-only order lifecycle audit. Matching decisions must stay unchanged."""

from __future__ import annotations

from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.database.connectors.snowflake_storage import TABLES
from marketsim.market.fourheap import EventQueue, FourHeap
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.exchange_events import apply_command
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio


def _order(side: int, qty: int, *, valid_until: int | None = None) -> Order:
    return Order(
        price=Price("100"),
        order_type=side,
        quantity=qty,
        agent_id=11 if side == BUY else 12,
        day=0,
        time=1,
        asset_id=7,
        valid_until=valid_until,
    )


def _market() -> Security:
    market = object.__new__(Security)
    market.submitted_orders = []
    market._order_remainders = {}
    market._order_cancellations = {}
    market._order_audit_tick = 1
    market.matched_orders = []
    market.order_book = FourHeap(market_id=7)
    market.order_book.order_audit_callback = market._record_order_audit
    return market


def _submit(market: Security, order: Order) -> None:
    market.submitted_orders.append(market._order_record(order))
    market.order_book.insert(order)


def _rows(market: Security) -> dict[int, dict]:
    return {row["order_id"]: row for row in market._build_order_audit_rows()}


def test_unmatched_order_stays_unmatched_without_cancellation():
    market = _market()
    buy = _order(BUY, 10)
    _submit(market, buy)

    row = _rows(market)[buy.order_id]
    assert (row["status"], row["executed_quantity"]) == ("UNMATCHED", 0)
    assert row["cancel_reason"] is None
    assert row["cancel_time"] is None


def test_fully_executed_order_has_execution_volume():
    market = _market()
    buy = _order(BUY, 10)
    sell = _order(SELL, 10)
    _submit(market, buy)
    _submit(market, sell)
    market.matched_orders.extend(market.order_book.market_clear(current_time=1))

    rows = _rows(market)
    assert rows[buy.order_id]["status"] == "EXECUTED"
    assert rows[sell.order_id]["status"] == "EXECUTED"
    assert rows[buy.order_id]["executed_quantity"] == 10
    assert rows[sell.order_id]["executed_quantity"] == 10


def test_partial_fill_tracks_remainder_and_parent_id_without_changing_trades():
    market = _market()
    buy = _order(BUY, 10)
    sell = _order(SELL, 4)
    _submit(market, buy)
    _submit(market, sell)
    matched = market.order_book.market_clear(current_time=1)
    market.matched_orders.extend(matched)

    assert len(matched) == 2
    assert sum(o.volume for o in matched) == 8  # two counterparty legs
    rows = _rows(market)
    child = next(row for row in rows.values() if row["parent_id"] == buy.order_id)
    assert child["quantity"] == 6
    assert child["status"] == "UNMATCHED"
    assert rows[buy.order_id]["quantity"] == 10
    assert rows[buy.order_id]["executed_quantity"] == 4
    assert rows[buy.order_id]["status"] == "PARTIALLY_EXECUTED"

    # Withdraw the remaining child. Root status and cancellation data roll up.
    market.order_book.remove(child["order_id"], tick=5)
    rows = _rows(market)
    assert rows[buy.order_id]["status"] == "CANCELLED"
    assert rows[buy.order_id]["executed_quantity"] == 4
    assert rows[buy.order_id]["cancel_reason"] == "AGENT_WITHDRAWAL"
    assert rows[buy.order_id]["cancel_time"] == 5
    assert rows[child["order_id"]]["status"] == "CANCELLED"


def test_original_order_aggregates_multiple_descendant_fills():
    market = _market()
    buy = _order(BUY, 10)
    _submit(market, buy)
    for qty in (4, 6):
        sell = _order(SELL, qty)
        _submit(market, sell)
        market.matched_orders.extend(market.order_book.market_clear(current_time=qty))

    rows = _rows(market)
    assert rows[buy.order_id]["quantity"] == 10
    assert rows[buy.order_id]["executed_quantity"] == 10
    assert rows[buy.order_id]["status"] == "EXECUTED"
    assert any(r["parent_id"] == buy.order_id for r in rows.values())


def test_withdraw_all_records_agent_cancellation_at_simulator_tick():
    market = _market()
    buy = _order(BUY, 5)
    _submit(market, buy)
    market._order_audit_tick = 8

    market.order_book.withdraw_all(agent_id=buy.agent_id)

    row = _rows(market)[buy.order_id]
    assert row["status"] == "CANCELLED"
    assert row["cancel_reason"] == "AGENT_WITHDRAWAL"
    assert row["cancel_time"] == 8


def test_expiration_is_cancellation_with_actual_expiry_tick():
    market = _market()
    buy = _order(BUY, 10, valid_until=2)
    _submit(market, buy)
    market.order_book.cancel_outdated_orders(current_time=3)

    row = _rows(market)[buy.order_id]
    assert row["status"] == "CANCELLED"
    assert row["cancel_reason"] == "VALIDITY_EXPIRED"
    assert row["cancel_time"] == 3
    assert row["executed_quantity"] == 0


def test_pending_option_hedge_cancellation_cannot_erase_unarrived_order():
    market = _market()
    market.asset_id = 7
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    order = _order(BUY, 3)
    order.time = 5
    market.agents = {order.agent_id: object()}
    market.submitted_orders.append(market._order_record(order))
    market.event_queue = EventQueue(rand_seed=67)
    market.event_queue.schedule_activity(order)

    hedger = object.__new__(OptionMMZOHAgent)
    hedger.portfolio = Portfolio(agent_id=order.agent_id, instrument_classes={})
    hedger.agent_id = order.agent_id
    assert hedger._cancel_pending_hedges(market, current_time=2)
    assert market.event_queue.scheduled_activities[5] == [order]
    (command,) = market.event_queue.get_activities(2)
    result, replacement = apply_command(market, command, tick=2)
    assert replacement is None and result.status == "NO_OP"
    assert _rows(market)[order.order_id]["status"] == "UNMATCHED"
    assert _rows(market)[order.order_id]["cancel_time"] is None
    # The original reaches the venue later; only then can a new request cancel it.
    (arriving,) = market.event_queue.get_activities(5)
    market.order_book.insert(arriving)
    assert hedger._cancel_pending_hedges(market, current_time=6)
    assert market.order_book.buy_unmatched.contains(order.order_id)
    (command,) = market.event_queue.get_activities(6)
    result, _ = apply_command(market, command, tick=6)
    assert result.status == "APPLIED"
    row = _rows(market)[order.order_id]
    assert row["status"] == "CANCELLED"
    assert row["cancel_reason"] == "STRATEGY_REPLACED"
    assert row["cancel_time"] == 6


def test_snowflake_order_schema_contains_all_audit_fields():
    fields = TABLES["market_orders"]
    assert {
        "status",
        "cancel_reason",
        "cancel_time",
        "executed_quantity",
        "parent_id",
        "executed_price",
        "executed_mode",
        "matched_with",
    } <= fields.keys()
