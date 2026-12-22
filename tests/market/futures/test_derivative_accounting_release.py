"""Regressions for one-sided volume, derivative LOP and futures cash flows."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.market.instruments.future import Future
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import MarketClosingMetrics, RegisteredParticipant
from marketsim.portfolio.account import Portfolio, PortfolioMark
from marketsim.utils.session_phases import SessionController, SessionPhase


class CashLedger(Portfolio):
    """Use production accounting with detached inputs instead of unbound Agent methods."""

    def __init__(self):
        super().__init__(agent_id=1, instrument_classes={7: "future"})
        self.current_time = 1
        self.cash["PLN"] = Decimal("100000")
        self.markets = {}

    @property
    def cash_balance(self):
        return self.cash["PLN"]

    def update_futures_position(self, *, quantity, contract):
        self.apply_futures_fill(
            asset_id=contract.asset_id,
            quantity=quantity,
            execution_price=contract.last_traded_price,
            multiplier=Decimal(contract.multiplier),
            rate=contract.margin_rate,
            currency=contract.currency,
        )

    def settle_futures_mtm(self):
        super().settle_futures_mtm(
            marks={
                asset_id: PortfolioMark(
                    asset_id=asset_id,
                    instrument_class="future",
                    currency=contract.currency,
                    price=contract.last_traded_price,
                    multiplier=Decimal(contract.multiplier),
                )
                for asset_id, contract in self.markets.items()
            }
        )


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
        record_market_execution = Future.record_market_execution
        asset_id = 7

        def __init__(self):
            self.logger = SimpleNamespace(info=lambda *a, **k: None)
            self.volumes = []

        def record_volume_and_price(self, *, matched_order):
            self.volumes.append(matched_order.order.quantity)

    market = Market()
    for agent_id, side in ((1, 1), (2, -1)):
        market.record_market_execution(
            matched_order=SimpleNamespace(
                price=Decimal("120"),
                time=1,
                order=SimpleNamespace(agent_id=agent_id, order_type=side, quantity=7),
            )
        )
    assert sum(market.volumes) == 7


def test_submitted_order_snapshot_survives_partial_fill_and_cancel():
    market = object.__new__(Security)
    market.submitted_orders = []
    scheduled = []
    market.event_queue = SimpleNamespace(schedule_activity=scheduled.append)
    market.agents = {11: RegisteredParticipant(agent_id=11, group="noise")}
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
    participants = {
        1: SimpleNamespace(position={7: 4}, futures_position={7: 4}),
        2: SimpleNamespace(position={7: 3}, futures_position={7: 3}),
        3: SimpleNamespace(position={7: -7}, futures_position={7: -7}),
    }
    market.agents = {i: RegisteredParticipant(agent_id=i, group="test") for i in participants}
    market.current_day = 2
    market.publish_participant_metrics(
        metrics=MarketClosingMetrics.capture(
            asset_id=7, day=2, instrument_class=market.instrument_class, participants=participants
        )
    )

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
    participants = {
        1: SimpleNamespace(futures_position={7: 2}),
        2: SimpleNamespace(futures_position={7: -1}),
    }
    market.agents = {i: RegisteredParticipant(agent_id=i, group="test") for i in participants}
    market.current_day = 1
    market.publish_participant_metrics(
        metrics=MarketClosingMetrics.capture(
            asset_id=7, day=1, instrument_class=market.instrument_class, participants=participants
        )
    )

    with pytest.raises(ValueError, match="Unbalanced derivative positions"):
        Security.derivative_open_interest_row(market, day=1)


@pytest.mark.parametrize("managed", [False, True])
def test_new_market_initializes_submitted_orders_before_sod(tmp_path: Path, managed: bool) -> None:
    """The ledger exists before first SoD and is fresh for each session."""
    market = Security(name="TEST", repository=Mock(), output_dir=tmp_path)
    assert market.submitted_orders == []

    for day in range(2):
        previous_orders = market.submitted_orders
        previous_orders.append({"day": day, "order_id": 71})
        market.current_day = day
        market.eod_status = "closed"
        if managed:
            controller = SessionController(day=day, opening=True)
            for phase in SessionController.SOD:
                with controller.phase(phase):
                    if phase is SessionPhase.INSTRUMENT_INITIALIZATION:
                        market.initialize_session()
                    elif phase is SessionPhase.REFERENCE_DATA:
                        market.prepare_session_reference_data()
            assert controller.completed
        else:
            market.sod()

        assert market.eod_status == "open"
        assert market.submitted_orders == []
        assert market.submitted_orders is not previous_orders
        assert previous_orders == [{"day": day, "order_id": 71}]
