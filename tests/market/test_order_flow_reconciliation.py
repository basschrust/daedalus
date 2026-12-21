"""Independent order-flow invariants: validate matches, roots and chronology."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from marketsim.market.order_flow_reconciliation import reconcile_order_flow


class _Market(SimpleNamespace):
    def _build_order_audit_rows(self):
        return self._order_audit_rows


def _order(order_id, side, agent_id, quantity, cp=None):
    return SimpleNamespace(
        order_id=order_id,
        order_type=side,
        agent_id=agent_id,
        quantity=quantity,
        matched_with=cp,
    )


def _leg(oid, side, agent, cp, qty, price, tick):
    return SimpleNamespace(
        order=_order(oid, side, agent, qty, cp),
        volume=qty,
        price=price,
        time=tick,
    )


def _row(oid, parent, root, side, qty, filled, price, agent):
    return {
        "order_id": oid,
        "parent_id": parent,
        "root_order_id": root,
        "order_type": side,
        "agent_id": agent,
        "quantity": qty,
        "executed_quantity": filled,
        "executed_price": price,
    }


def _market():
    weighted_price = (40 * 100 + 25 * 101) / 65
    rows = [
        _row(100, None, 100, 1, 100, 65, weighted_price, 10),
        _row(101, 100, 100, 1, 60, 25, 101, 10),
        _row(102, 101, 100, 1, 35, 0, None, 10),
        _row(200, None, 200, -1, 40, 40, 100, 20),
        _row(201, None, 201, -1, 25, 25, 101, 21),
    ]
    executions = [
        {
            "buy_order_id": 100,
            "sell_order_id": 200,
            "buy_agent_id": 10,
            "sell_agent_id": 20,
            "aggressor_side": "SELL",
            "quantity": 40,
            "price": 100,
            "time_tick": 2,
            "event_seq": 3,
            "arrival_seq": 2,
        },
        {
            "buy_order_id": 101,
            "sell_order_id": 201,
            "buy_agent_id": 10,
            "sell_agent_id": 21,
            "aggressor_side": "SELL",
            "quantity": 25,
            "price": 101,
            "time_tick": 4,
            "event_seq": 5,
            "arrival_seq": 4,
        },
    ]
    legs = [
        _leg(100, 1, 10, 200, 40, 100, 2),
        _leg(200, -1, 20, 100, 40, 100, 2),
        _leg(101, 1, 10, 201, 25, 101, 4),
        _leg(201, -1, 21, 101, 25, 101, 4),
    ]
    market = _Market(
        asset_id=7,
        submitted_orders=[rows[0], rows[3], rows[4]],
        _order_audit_rows=rows,
        _executions=executions,
        matched_orders=legs,
        _order_cancellations={102: ("AGENT_WITHDRAWAL", 5, 35)},
        order_book=SimpleNamespace(
            buy_unmatched=SimpleNamespace(order_dict={}),
            sell_unmatched=SimpleNamespace(order_dict={}),
        ),
        event_queue=SimpleNamespace(scheduled_activities={}),
        _order_arrivals=[(2, 1, 100), (2, 2, 200), (4, 4, 201)],
        _exchange_event_seq=5,
        traded_prices={2: {"volume": 40}, 4: {"volume": 25}},
    )
    market.order_book.resting_orders = lambda: (
        order
        for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched)
        for order in queue.order_dict.values()
    )
    return market


def _checks(market):
    return reconcile_order_flow(market, day=0)


def _passed(checks, table):
    return bool(checks[table]) and all(row["passed"] for row in checks[table])


def test_all_seven_pre_storage_invariants_pass():
    checks = _checks(_market())
    assert len(checks) == 8
    assert checks["eod_chk_ids"] == []  # Database IDs only exist after persistence.
    assert all(_passed(checks, table) for table in checks if table != "eod_chk_ids")
    assert len(checks["eod_chk_legs"]) == 1
    assert len(checks["eod_chk_qty"]) == 5
    assert len(checks["eod_chk_balance"]) == 3
    assert len(checks["eod_chk_vwap"]) == 5
    assert len(checks["eod_chk_ticks"]) == 2
    assert checks["eod_chk_vol"][0]["exec_vol"] == 65


@pytest.mark.parametrize(
    ("mutate", "table"),
    [
        (lambda m: m.matched_orders.pop(), "eod_chk_legs"),
        (lambda m: setattr(m.matched_orders[0], "volume", 41), "eod_chk_vol"),
        (lambda m: m._order_audit_rows[0].update(executed_quantity=101), "eod_chk_qty"),
        (
            lambda m: m._order_cancellations.update({102: ("AGENT_WITHDRAWAL", 5, 34)}),
            "eod_chk_balance",
        ),
        (lambda m: m._order_audit_rows[0].update(executed_price=103), "eod_chk_vwap"),
        (lambda m: m._executions[1].update(event_seq=3), "eod_chk_seq"),
        (lambda m: m.traded_prices[4].update(volume=24), "eod_chk_ticks"),
    ],
)
def test_corruption_has_structured_measurements(mutate, table):
    market = deepcopy(_market())
    mutate(market)
    checks = _checks(market)
    assert not _passed(checks, table)
    assert all("details" not in row for row in checks[table])


def test_missing_cancelled_share_appears_in_root_balance():
    market = _market()
    market._order_cancellations[102] = ("AGENT_WITHDRAWAL", 5, 34)
    checks = _checks(market)
    root = next(r for r in checks["eod_chk_balance"] if r["root_order_id"] == 100)
    assert root["difference"] == 1
    assert root["submitted_qty"] == 100
    assert root["executed_qty"] == 65
    assert root["cancelled_qty"] == 34
    assert not root["passed"]


def test_vwap_discrepancy_exposes_both_prices():
    market = _market()
    market._order_audit_rows[0]["executed_price"] = 103
    row = next(r for r in _checks(market)["eod_chk_vwap"] if r["order_id"] == 100)
    assert row["stored_vwap"] == 103
    assert row["calc_vwap"] == pytest.approx((40 * 100 + 25 * 101) / 65)
    assert row["price_diff"] > 2
    assert not row["passed"]


def test_active_remainder_counts_as_outstanding():
    market = _market()
    del market._order_cancellations[102]
    market.order_book.buy_unmatched.order_dict[102] = _order(102, 1, 10, 35)
    assert _passed(_checks(market), "eod_chk_balance")
    row = next(r for r in _checks(market)["eod_chk_balance"] if r["root_order_id"] == 100)
    assert row["outstanding_qty"] == 35


def test_no_orders_produces_daily_checks_without_fake_order_facts():
    market = _market()
    market._order_audit_rows = []
    market.submitted_orders = []
    market._executions = []
    market.matched_orders = []
    market._order_cancellations = {}
    market._order_arrivals = []
    market._exchange_event_seq = 0
    market.traded_prices = {0: {"volume": 0}}
    checks = _checks(market)
    assert checks["eod_chk_qty"] == []
    assert checks["eod_chk_balance"] == []
    assert checks["eod_chk_vwap"] == []
    assert _passed(checks, "eod_chk_seq")
    assert _passed(checks, "eod_chk_ticks")


def test_unknown_cancelled_order_is_visible_as_orphan_fact():
    market = _market()
    market._order_cancellations[999] = ("AGENT_WITHDRAWAL", 5, 2)
    balance = _checks(market)["eod_chk_balance"]
    orphan = next(row for row in balance if row["root_order_id"] == -1)
    assert not orphan["passed"]
    assert orphan["invalid_cancel_events"] == 1
    assert orphan["invalid_book_orders"] == 0


def test_duplicate_resting_order_is_counted_by_root():
    market = _market()
    market._order_cancellations.pop(102)
    order = _order(102, 1, 10, 35)
    market.order_book.buy_unmatched.order_dict[102] = order
    market.order_book.sell_unmatched.order_dict[102] = order
    fact = next(row for row in _checks(market)["eod_chk_balance"] if row["root_order_id"] == 100)
    assert fact["invalid_book_orders"] == 1
    assert not fact["passed"]


def test_reuse_prebuilt_order_snapshot(monkeypatch):
    market = _market()
    snapshot = market._build_order_audit_rows()

    def no_second_snapshot():
        raise AssertionError("order lineage snapshot was rebuilt")

    monkeypatch.setattr(market, "_build_order_audit_rows", no_second_snapshot)
    checks = reconcile_order_flow(market, day=0, order_rows=snapshot)
    assert checks["eod_chk_vol"][0]["passed"]
    assert all(row["passed"] for row in checks["eod_chk_balance"])
