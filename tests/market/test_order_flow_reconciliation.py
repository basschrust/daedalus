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
    return market


def _checks(market):
    return {row["check_name"]: row for row in reconcile_order_flow(market, day=0)}


def test_all_seven_pre_storage_invariants_pass():
    checks = _checks(_market())
    assert len(checks) == 7
    assert all(row["passed"] for row in checks.values()), checks


@pytest.mark.parametrize(
    ("mutate", "expected_failure"),
    [
        (lambda m: m.matched_orders.pop(), "execution_counterparties"),
        (lambda m: setattr(m.matched_orders[0], "volume", 41), "volume_conservation"),
        (lambda m: m._order_audit_rows[0].update(executed_quantity=101), "order_quantity_bounds"),
        (
            lambda m: m._order_cancellations.update({102: ("AGENT_WITHDRAWAL", 5, 34)}),
            "root_quantity_conservation",
        ),
        (lambda m: m._order_audit_rows[0].update(executed_price=103), "order_vwap"),
        (lambda m: m._executions[1].update(event_seq=3), "event_sequence"),
        (lambda m: m.traded_prices[4].update(volume=24), "market_volume"),
    ],
)
def test_corruption_is_detected(mutate, expected_failure):
    market = deepcopy(_market())
    mutate(market)
    checks = _checks(market)
    assert not checks[expected_failure]["passed"]
    assert checks[expected_failure]["details"]


def test_cancelled_remainder_and_original_fill_reconcile():
    checks = _checks(_market())
    assert checks["root_quantity_conservation"]["passed"]
    assert checks["order_vwap"]["passed"]


def test_active_remainder_counts_as_outstanding():
    market = _market()
    del market._order_cancellations[102]
    market.order_book.buy_unmatched.order_dict[102] = _order(102, 1, 10, 35)
    assert _checks(market)["root_quantity_conservation"]["passed"]
