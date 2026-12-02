"""Regressions for one-sided volume, derivative LOP and futures cash flows."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest

from marketsim.agent.agent import Agent
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.security import Security


class CashLedger:
    """Minimal position/cash ledger invoking the production Agent methods."""

    update_futures_position = Agent.update_futures_position
    settle_futures_mtm = Agent.settle_futures_mtm

    def __init__(self):
        self.futures_position = {7: 0}
        self.futures_value = {
            7: {
                "avg_initial_price": Decimal("0"),
                "settlement_price": Decimal("0"),
                "collateral": Decimal("0"),
                "unsettled_pnl": Decimal("0"),
            }
        }
        self.futures_value_history = {}
        self.current_time = 1
        self.cash_balance = Decimal("100000")
        self.markets = {}

    def credit_cash(self, *, currency, amount):
        assert currency == "PLN"
        self.cash_balance += Decimal(str(amount))

    def debit_cash(self, *, currency, amount):
        assert currency == "PLN"
        self.cash_balance -= Decimal(str(amount))


def future(*, price):
    return SimpleNamespace(
        asset_id=7,
        last_traded_price=Decimal(str(price)),
        multiplier=20,
        margin_rate=Decimal("0.10"),
        currency="PLN",
    )


def test_futures_partial_close_realizes_pnl_and_releases_collateral():
    account = CashLedger()
    contract = future(price=100)
    account.markets[7] = contract
    account.update_futures_position(quantity=10, contract=contract)
    assert account.cash_balance == Decimal("98000")

    contract.last_traded_price = Decimal("105")
    account.update_futures_position(quantity=-4, contract=contract)
    assert account.futures_position[7] == 6
    assert account.futures_value[7]["settlement_price"] == Decimal("100")
    assert account.cash_balance == Decimal("99140")

    contract.last_traded_price = Decimal("110")
    account.settle_futures_mtm()
    assert account.cash_balance == Decimal("100340")
    assert account.futures_value[7]["settlement_price"] == Decimal("110")


def test_futures_short_to_long_reversal_realizes_old_side():
    account = CashLedger()
    contract = future(price=100)
    account.markets[7] = contract
    account.update_futures_position(quantity=-3, contract=contract)
    contract.last_traded_price = Decimal("90")
    account.update_futures_position(quantity=5, contract=contract)
    assert account.futures_position[7] == 2
    assert account.futures_value[7]["settlement_price"] == Decimal("90")
    assert account.cash_balance == Decimal("100240")


def test_futures_full_close_releases_margin_and_keeps_realized_profit():
    account = CashLedger()
    contract = future(price=100)
    account.markets[7] = contract
    account.update_futures_position(quantity=5, contract=contract)
    contract.last_traded_price = Decimal("102")
    account.update_futures_position(quantity=-5, contract=contract)
    assert account.futures_position[7] == 0
    assert account.futures_value[7]["collateral"] == 0
    assert account.cash_balance == Decimal("100200")


def test_futures_candle_volume_recorded_once_for_two_counterparties():
    class Market:
        record_trade = Future.record_trade

        def __init__(self):
            self.logger = SimpleNamespace(info=lambda *a, **k: None)
            self.agents = {
                1: SimpleNamespace(record_futures_trade=lambda **k: None),
                2: SimpleNamespace(record_futures_trade=lambda **k: None),
            }
            self.volumes = []

        def record_volume_and_price(self, *, matched_order):
            self.volumes.append(matched_order.order.quantity)

    market = Market()
    for agent_id, side in ((1, 1), (2, -1)):
        market.record_trade(
            SimpleNamespace(
                price=Decimal("120"),
                order=SimpleNamespace(agent_id=agent_id, order_type=side, quantity=7),
            )
        )
    assert sum(market.volumes) == 7


def test_submitted_order_snapshot_survives_partial_fill_and_cancel():
    market = object.__new__(Security)
    market.submitted_orders = []
    scheduled = []
    market.event_queue = SimpleNamespace(schedule_activity=scheduled.append)
    market.agents = {11: SimpleNamespace(group="noise")}
    market.orders_by_agent_type = {
        "noise": {"count_buy": 0, "volume_buy": 0, "count_sell": 0, "volume_sell": 0}
    }
    order = SimpleNamespace(
        day=0,
        price=Decimal("100"),
        order_type=1,
        quantity=10,
        agent_id=11,
        time=2,
        order_id=71,
        asset_id=7,
        parent_id=None,
        valid_until=5,
    )
    Security.add_orders(market, [order])
    order.quantity = 4  # matching engine partially fills the mutable order
    scheduled.clear()  # it may later be cancelled or expire
    assert market.submitted_orders[0]["quantity"] == 10
    assert market.submitted_orders[0]["order_id"] == 71
    assert market.orders_by_agent_type["noise"]["volume_buy"] == 10


@pytest.mark.parametrize("kind", ["future", "option"])
def test_derivative_open_interest_counts_contracts_not_agent_count(kind):
    market = object.__new__(Security)
    market.asset_id = 7
    market.instrument_class = kind
    market.agents = {
        1: SimpleNamespace(position={7: 4}, futures_position={7: 4}),
        2: SimpleNamespace(position={7: 3}, futures_position={7: 3}),
        3: SimpleNamespace(position={7: -7}, futures_position={7: -7}),
    }
    row = Security.derivative_open_interest_row(market, day=2)
    assert row == {
        "day": 2,
        "asset_id": 7,
        "instrument_class": kind,
        "open_interest": 7,
        "long_contracts": 7,
        "short_contracts": 7,
    }


def test_unbalanced_open_interest_fails_loudly():
    market = object.__new__(Security)
    market.asset_id = 7
    market.instrument_class = "future"
    market.agents = {
        1: SimpleNamespace(futures_position={7: 2}),
        2: SimpleNamespace(futures_position={7: -1}),
    }
    with pytest.raises(ValueError, match="Unbalanced derivative positions"):
        Security.derivative_open_interest_row(market, day=1)


def test_new_market_initializes_submitted_orders_before_sod():
    """Option market makers can submit orders before the market's first SoD."""
    import ast
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[3] / "marketsim/market/instruments/security.py"
    ).read_text()
    tree = ast.parse(source)
    market = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Security"
    )
    constructor = next(
        node
        for node in market.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    daily = next(
        node for node in market.body if isinstance(node, ast.FunctionDef) and node.name == "sod"
    )

    def assignments(fn):
        return [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "submitted_orders" for t in node.targets
            )
        ]

    assert assignments(constructor), "submitted_orders must be available before first SoD"
    assert assignments(daily), "submitted_orders must reset at start of each trading day"
