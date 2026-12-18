"""Account ownership and accounting without strategy or exchange objects."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.portfolio.account import Portfolio, PortfolioMark
from marketsim.portfolio.persistence import PortfolioPersistence
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import ExecutionLeg, SettlementBatch, SettlementTerms
from marketsim.utils.tick_phases import TickController, TickPhase


def make_portfolio(agent_id=1):
    return Portfolio(agent_id=agent_id, instrument_classes={1: "stock", 2: "option", 3: "future"})


def future_fill(account, quantity, price, tick=1):
    account.record_futures_fill(
        asset_id=3,
        tick=tick,
        quantity=quantity,
        execution_price=Decimal(price),
        multiplier=Decimal(20),
        rate=Decimal("0.10"),
        currency="PLN",
    )


def mark(asset_id, kind, price, currency="PLN", multiplier=1):
    return PortfolioMark(
        asset_id=asset_id,
        instrument_class=kind,
        price=Decimal(price),
        currency=currency,
        multiplier=Decimal(multiplier),
    )


def test_futures_lifecycle_without_agent_or_market():
    account = make_portfolio()
    account.credit_cash(amount=Decimal(100000))
    future_fill(account, 2, 100)
    future_fill(account, 2, 110)
    future_fill(account, -1, 120)
    assert account.futures_position[3] == 3
    assert account.cash["PLN"] == Decimal(99580)
    assert account.futures_value[3] == {
        "avg_initial_price": Decimal(105),
        "settlement_price": Decimal(105),
        "collateral": Decimal(720),
        "unsettled_pnl": Decimal(900),
    }
    marks = {3: mark(3, "future", 125, multiplier=20)}
    account.record_valuation(current_time=2, marks=marks, fx_rate_provider=FXRateProvider())
    assert account.portfolio_value == Decimal(101500)
    account.settle_futures_mtm(marks=marks)
    assert account.cash["PLN"] == Decimal(100780)
    assert account.futures_value[3]["unsettled_pnl"] == 0
    assert account.futures_value[3]["settlement_price"] == 125
    assert account.calculate_value(marks=marks, fx_rate_provider=FXRateProvider()) == 101500
    account.expire_future(asset_id=3, currency="PLN")
    assert account.futures_position[3] == 0
    assert 3 not in account.futures_value
    assert account.cash["PLN"] == 101500
    assert account.calculate_value(marks={}, fx_rate_provider=FXRateProvider()) == 101500


def test_multicurrency_cash_and_option_valuation():
    account = make_portfolio()
    account.credit_cash(amount=Decimal(1000), currency="EUR")
    account.credit_cash(amount=Decimal(1000), currency="PLN")
    account.record_cash_fill(
        asset_id=1,
        tick=1,
        quantity=2,
        price=Decimal(100),
        multiplier=Decimal(1),
        currency="EUR",
    )
    account.record_cash_fill(
        asset_id=2,
        tick=1,
        quantity=-3,
        price=Decimal(10),
        multiplier=Decimal(20),
        currency="PLN",
    )
    assert account.cash["EUR"] == 800
    assert account.cash["PLN"] == 1600
    marks = {1: mark(1, "stock", 110, "EUR"), 2: mark(2, "option", 12, multiplier=20)}
    fx = FXRateProvider({(0, "EUR", "PLN"): "4.25"})
    assert account.calculate_value(marks=marks, fx_rate_provider=fx) == Decimal("5215.00")


def test_engine_settles_only_portfolio_objects():
    buyer, seller = make_portfolio(1), make_portfolio(2)
    terms = SettlementTerms(
        asset_id=1,
        instrument_class="stock",
        currency="PLN",
        multiplier=Decimal(1),
        margin_rate=Decimal(0),
    )
    legs = tuple(
        ExecutionLeg(
            day=0,
            tick=0,
            asset_id=1,
            agent_id=agent_id,
            order_id=agent_id,
            counterparty_order_id=3 - agent_id,
            side=side,
            quantity=4,
            price=Decimal(12),
        )
        for agent_id, side in ((1, 1), (2, -1))
    )
    batch = SettlementBatch(day=0, tick=0, terms=terms, legs=legs)
    SettlementEngine(day=0, tick=0).settle_batch(batch=batch, portfolios={1: buyer, 2: seller})
    assert buyer.position[1] == 4
    assert seller.position[1] == -4
    assert buyer.cash["PLN"] == -48
    assert seller.cash["PLN"] == 48


def test_agent_facade_has_one_authoritative_state(monkeypatch):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    actor = PassiveAgent(
        markets=[SimpleNamespace(asset_id=1, instrument_class="stock")],
        repository=Mock(),
        configuration={},
        group="test",
    )
    assert actor.position is actor.portfolio.position
    assert actor.cash is actor.portfolio.cash
    actor.cash = {"PLN": Decimal(100)}
    actor.portfolio.credit_cash(amount=Decimal(25))
    assert actor.cash["PLN"] == 125
    actor.update_position(quantity=2, cash=Decimal(-20), asset_id=1)
    assert actor.portfolio.position[1] == 2
    assert actor.portfolio.cash["PLN"] == 105
    for name in ("cash", "position", "futures_position", "futures_value", "portfolio_value"):
        assert name not in vars(actor)


def test_history_snapshots_and_serialization():
    account = make_portfolio()
    account.credit_cash(amount=Decimal(1000))
    account.record_cash_fill(
        asset_id=1,
        tick=1,
        quantity=2,
        price=Decimal(100),
        multiplier=Decimal(1),
        currency="PLN",
    )
    account.record_valuation(
        current_time=1,
        marks={1: mark(1, "stock", 110)},
        fx_rate_provider=FXRateProvider(),
    )
    restored = cloudpickle.loads(cloudpickle.dumps(account))
    restored.credit_cash(amount=Decimal(10))
    restored.update_position(quantity=-1, cash=Decimal(110), asset_id=1)
    assert restored.position_history[1][1] == 2
    assert restored.cash_history[1]["PLN"] == 800
    assert restored.portfolio_value_history[1] == 1020
    assert account.position[1] == 2
    assert account.cash["PLN"] == 800
    restored.current_day += 1
    restored.initialize_session(instrument_classes={1: "stock", 2: "option", 3: "future"})
    assert restored.current_day == 1
    assert restored.position[1] == 1
    assert restored.cash["PLN"] == 920
    assert not restored.portfolio_value_history


def test_persistence_reads_account_without_agent():
    account = make_portfolio()
    account.credit_cash(amount=Decimal(1000))
    account.record_cash_fill(
        asset_id=1,
        tick=0,
        quantity=2,
        price=Decimal(100),
        multiplier=Decimal(1),
        currency="PLN",
    )
    account.record_valuation(
        current_time=0,
        marks={1: mark(1, "stock", 110)},
        fx_rate_provider=FXRateProvider(),
    )
    repository = Mock()
    PortfolioPersistence.persist(portfolio=account, repository=repository, logger=Mock(), day=0)
    equity = repository.save_eod_portfolio_value.call_args.kwargs["eod_portfolio_value_df"]
    assert equity.iloc[0].portfolio_value == Decimal(1020)
    positions = repository.save_eod_position.call_args.kwargs["eod_position_df"]
    assert positions.loc[positions.asset_id == 1, "position"].iloc[0] == 2
    cash = repository.save_eod_cash.call_args.kwargs["eod_cash_df"]
    assert cash.loc[cash.currency == "PLN", "cash"].iloc[0] == Decimal(800)


def test_cannot_mutate_finances_in_decision_phase():
    account = make_portfolio()
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        pass
    with controller.phase(TickPhase.DECISION):
        with pytest.raises(RuntimeError):
            account.credit_cash(amount=Decimal(10))
    assert account.cash["PLN"] == 0
