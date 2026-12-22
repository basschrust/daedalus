"""Financial settlement consumes immutable executions, not live exchange state."""

import pickle
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.market.fourheap.order import Order
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import ExecutionLeg, SettlementBatch, SettlementTerms
from marketsim.simulator.simulator import Simulator
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickController, TickPhase
from tests.market_test_session import MarketTestSession


@pytest.fixture
def accounts(monkeypatch):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    market = SimpleNamespace(asset_id=7, instrument_class="future")
    agents = [
        PassiveAgent(markets=[market], repository=Mock(), configuration={}, group="test")
        for _ in range(2)
    ]
    for agent in agents:
        agent.cash = {"PLN": Decimal(100000), "EUR": Decimal(100000)}
        # The managed fill must not consult market marks or instrument objects.
        agent.markets = {}
    return agents


def terms(kind="future", currency="PLN", multiplier=20):
    return SettlementTerms(
        asset_id=7,
        instrument_class=kind,
        currency=currency,
        multiplier=Decimal(multiplier),
        margin_rate=Decimal("0.10"),
    )


def pair(buyer, seller, *, quantity, price, sequence=0):
    return tuple(
        ExecutionLeg(
            day=0,
            tick=1,
            asset_id=7,
            agent_id=agent.agent_id,
            order_id=2 * sequence + offset,
            counterparty_order_id=2 * sequence + 1 - offset,
            side=side,
            quantity=quantity,
            price=Decimal(price),
        )
        for offset, (agent, side) in enumerate(((buyer, 1), (seller, -1)))
    )


def batch(contract, legs):
    return SettlementBatch(day=0, tick=1, terms=contract, legs=legs)


def test_futures_each_fill_uses_its_own_price(accounts):
    buyer, seller = accounts
    legs = pair(buyer, seller, quantity=2, price=100)
    legs += pair(buyer, seller, quantity=2, price=110, sequence=1)
    legs += pair(seller, buyer, quantity=1, price=120, sequence=2)
    instructions = batch(terms(), legs)
    engine = SettlementEngine(day=0, tick=1)
    engine.settle_batch(batch=instructions, portfolios={a.agent_id: a.portfolio for a in accounts})
    assert buyer.futures_position[7] == 3
    assert seller.futures_position[7] == -3
    assert buyer.futures_value[7] == {
        "avg_initial_price": Decimal(105),
        "settlement_price": Decimal(105),
        "collateral": Decimal(720),
        "unsettled_pnl": Decimal(900),
    }
    assert seller.futures_value[7]["unsettled_pnl"] == -900
    assert buyer.cash["PLN"] == 100000 + 300 - 720
    assert seller.cash["PLN"] == 100000 - 300 - 720
    assert buyer.trade_history[1][7] == {"trades": 3, "volume": 5}
    with pytest.raises(RuntimeError, match="repeat"):
        engine.settle_batch(
            batch=instructions, portfolios={a.agent_id: a.portfolio for a in accounts}
        )


@pytest.mark.parametrize(("kind", "multiplier"), [("stock", 1), ("etf", 1), ("option", 100)])
def test_cash_instrument_multiplier_and_currency(accounts, kind, multiplier):
    buyer, seller = accounts
    instructions = batch(terms(kind, "EUR", multiplier), pair(buyer, seller, quantity=3, price=12))
    SettlementEngine(day=0, tick=1).settle_batch(
        batch=instructions, portfolios={a.agent_id: a.portfolio for a in accounts}
    )
    assert buyer.position[7] == 3
    assert seller.position[7] == -3
    assert buyer.cash["EUR"] == 100000 - 36 * multiplier
    assert seller.cash["EUR"] == 100000 + 36 * multiplier
    assert all(agent.cash["PLN"] == 100000 for agent in accounts)


def test_detached_batch_pickle_and_validation(accounts):
    buyer, seller = accounts
    legs = pair(buyer, seller, quantity=3, price=12)
    instructions = batch(terms(), legs)
    assert pickle.loads(pickle.dumps(instructions)) == instructions
    with pytest.raises(FrozenInstanceError):
        instructions.legs[0].price = Decimal(99)
    with pytest.raises(ValueError, match="Unbalanced"):
        batch(terms(), legs[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        batch(terms(), legs + legs)
    with pytest.raises(ValueError, match="Unbalanced"):
        batch(terms(), (legs[0], replace(legs[1], quantity=2)))
    with pytest.raises(ValueError, match="another market or tick"):
        batch(terms(), (replace(legs[0], day=1), legs[1]))
    with pytest.raises(ValueError, match="Unknown settlement participant"):
        SettlementEngine(day=0, tick=1).settle_batch(
            batch=instructions, portfolios={buyer.agent_id: buyer.portfolio}
        )
    assert buyer.futures_position[7] == 0
    assert buyer.cash["PLN"] == 100000


def test_self_trade_retains_both_legs(accounts):
    agent = accounts[0]
    instructions = batch(terms("stock", multiplier=1), pair(agent, agent, quantity=4, price=100))
    SettlementEngine(day=0, tick=1).settle_batch(
        batch=instructions, portfolios={agent.agent_id: agent.portfolio}
    )
    assert agent.position[7] == 0
    assert agent.cash["PLN"] == 100000
    assert agent.trade_history[1][7] == {"trades": 2, "volume": 8}


def test_execution_and_settlement_are_distinct_phases():
    controller = TickController(day=0, tick=1)
    for phase in (TickPhase.PREPARATION, TickPhase.DECISION, TickPhase.SEAL):
        with controller.phase(phase):
            pass
    for asset_id in (7, 8):
        with controller.phase(TickPhase.EXECUTION, asset_id=asset_id):
            pass
    with controller.phase(TickPhase.PUBLICATION):
        pass
    with pytest.raises(RuntimeError, match="completed market execution order"):
        with controller.phase(TickPhase.SETTLEMENT, asset_id=8):
            pass
    with controller.phase(TickPhase.SETTLEMENT, asset_id=7):
        pass
    with pytest.raises(RuntimeError, match="Invalid tick transition"):
        with controller.phase(TickPhase.EXECUTION, asset_id=9):
            pass
    with pytest.raises(RuntimeError, match="all market batches"):
        with controller.phase(TickPhase.VALUATION):
            pass
    with controller.phase(TickPhase.SETTLEMENT, asset_id=8):
        pass
    with controller.phase(TickPhase.VALUATION):
        pass


def test_real_simulator_does_not_mutate_portfolios_during_execution(monkeypatch, tmp_path):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", lambda **kw: Mock()
    )
    markets = [
        Security(
            name=f"Stock {i}",
            market_type="continuous",
            reference_price=Price(100),
            repository=Mock(),
            output_dir=tmp_path,
        )
        for i in range(2)
    ]
    actors = [
        PassiveAgent(
            markets=markets,
            repository=Mock(),
            configuration={},
            group="test",
            fx_rate_provider=FXRateProvider(),
            sim_time=2,
        )
        for _ in range(2)
    ]
    for actor in actors:
        actor.cash = {"PLN": Decimal(100000)}
    for market in markets:
        MarketTestSession.register(market=market, agents=actors)
        market.sod()
        for actor, side in zip(actors, (1, -1)):
            market.add_orders(
                [
                    Order(
                        order_id=actor.next_order_id(),
                        agent_id=actor.agent_id,
                        asset_id=market.asset_id,
                        day=0,
                        time=0,
                        order_type=side,
                        quantity=3,
                        price=Price(100),
                    )
                ]
            )
    sim = object.__new__(Simulator)
    sim.day = sim.current_time = 0
    sim.sim_time = 2
    sim.lob_plot_interval = 100
    sim.logger = Mock()
    sim.output_dir = tmp_path
    sim.risk_greeks = {}
    sim.market_knowledge_by_asset = {}
    sim._phase_timings = PhaseTimings(enabled=True)
    sim.markets = {m.asset_id: m for m in markets}
    sim.agents = {a.agent_id: a for a in actors}
    step = markets[1].step
    seen = []

    def later_market(current_time, *, timings=None):
        assert len(markets[0]._executions) == 1
        assert all(not any(actor.position.values()) for actor in actors)
        assert all(actor.cash["PLN"] == 100000 for actor in actors)
        return step(current_time, timings=timings)

    markets[1].step = later_market
    original_apply = Portfolio.apply_execution

    def observe_settlement(self, *, execution, terms):
        assert TickContext.current().phase == TickPhase.SETTLEMENT
        assert all(len(market._executions) == 1 for market in markets)
        seen.append(execution.asset_id)
        return original_apply(self, execution=execution, terms=terms)

    monkeypatch.setattr(Portfolio, "apply_execution", observe_settlement)
    sim.step()
    assert seen == [m.asset_id for m in markets for _ in range(2)]
    assert all(actors[0].position[m.asset_id] == 3 for m in markets)
    assert all(actors[1].position[m.asset_id] == -3 for m in markets)
    assert actors[0].cash["PLN"] == 99400
    assert actors[1].cash["PLN"] == 100600
    assert all(actor.portfolio_value == 100000 for actor in actors)
    assert all(m.traded_prices[0]["volume"] == 3 for m in markets)


def test_execution_leg_does_not_retain_mutable_order(accounts):
    order = SimpleNamespace(
        asset_id=7,
        agent_id=accounts[0].agent_id,
        order_id=11,
        matched_with=12,
        order_type=1,
        quantity=5,
    )
    fill = SimpleNamespace(day=0, time=1, price=Price(123), order=order)
    leg = ExecutionLeg.from_match(matched_order=fill)
    order.quantity = 1
    order.matched_with = 99
    fill.price = Price(200)
    assert (leg.quantity, leg.counterparty_order_id, leg.price) == (5, 12, Decimal(123))
    assert type(leg.price) is Decimal
