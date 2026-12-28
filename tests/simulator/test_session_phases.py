"""Session barriers and financial-state lifecycle, without a database server."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.market import FXRateProvider, Price
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.index import Index
from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from marketsim.risk.daily_calibration import DailyCalibratedSimulator
from marketsim.simulator.simulator import Simulator
from marketsim.utils.session_phases import (
    SessionContext,
    SessionController,
    SessionMarketOrder,
    SessionPhase,
)
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.market_test_session import MarketTestSession


def test_controller_requires_order_and_releases_context():
    controller = SessionController(day=2, opening=True)
    with pytest.raises(RuntimeError, match="Invalid session transition"):
        with controller.phase(SessionPhase.REFERENCE_DATA):
            pass
    for phase in SessionController.SOD:
        with controller.phase(phase):
            assert SessionContext.current() == SessionContext(2, phase)
            with pytest.raises(RuntimeError, match="requires"):
                SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT)
    assert controller.completed
    assert SessionContext.current() is None


def test_failed_phase_cannot_be_reentered():
    controller = SessionController(day=0, opening=False)
    with pytest.raises(ValueError, match="failure"):
        with controller.phase(SessionPhase.MARKET_CLOSE):
            raise ValueError("failure")
    assert not controller.completed
    assert SessionContext.current() is None
    with pytest.raises(RuntimeError):
        with controller.phase(SessionPhase.MARKET_CLOSE):
            pass


def test_session_cannot_run_inside_tick():
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        with pytest.raises(RuntimeError, match="trading tick"):
            SessionContext.require(SessionPhase.MARKET_CLOSE)


def test_dependencies_order_and_validate():
    stock = SimpleNamespace(asset_id=1, instrument_class="stock")
    index = SimpleNamespace(asset_id=2, instrument_class="index", components={1: {}})
    future = SimpleNamespace(asset_id=3, instrument_class="future", underlying=index)
    assert SessionMarketOrder.ordered({3: future, 2: index, 1: stock}) == (1, 2, 3)
    with pytest.raises(ValueError, match="Missing underlying"):
        SessionMarketOrder.ordered({3: future, 2: index})
    index.components = {3: {}}
    with pytest.raises(ValueError, match="Cyclic instrument dependency"):
        SessionMarketOrder.ordered({3: future, 2: index, 1: stock})


def test_full_daily_lifecycle_settles_expiry_and_margin_before_valuation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", Mock(return_value=Mock())
    )
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", Mock(return_value=Mock()))
    monkeypatch.setattr("marketsim.database.risk.performance_store.record_performance", Mock())
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    repo = Mock()
    stock = Security(
        repository=repo, name="stock", instrument_class="stock", reference_price=Price(100)
    )
    index = Index(
        repository=repo,
        name="index",
        components={stock.asset_id: {"security": stock, "weight": 1}},
    )
    option = Option(
        repository=repo,
        underlying=index,
        derivatives_config={
            "strike": 90,
            "expiration": 0,
            "option_side": "CALL",
            "volatility_source": "fixed",
            "multiplier": 10,
        },
    )
    future = Future(repository=repo, underlying=index, expiration=1, multiplier=20, margin_rate=0.1)
    expiring = Future(
        repository=repo, underlying=index, expiration=0, multiplier=20, margin_rate=0.1
    )
    markets = {market.asset_id: market for market in (option, expiring, future, index, stock)}
    agents = [
        PassiveAgent(
            markets=[stock, option, future, expiring],
            repository=repo,
            group="passive",
            configuration={},
            fx_rate_provider=FXRateProvider(),
        )
        for _ in range(2)
    ]
    for market in (stock, option, future, expiring):
        MarketTestSession.register(market=market, agents=agents)
    sim = object.__new__(Simulator)
    sim.seed = 67
    sim.day = 0
    sim.sim_time = 1
    sim.current_time = 0
    sim.markets = markets
    sim.agents = {agent.agent_id: agent for agent in agents}
    sim.logger = Mock()
    sim.output_dir = tmp_path
    sim.market_knowledge_by_asset = {}
    sim.risk_greeks = {}
    sim._session_state = "not_started"
    with pytest.raises(RuntimeError, match="ready session"):
        sim.step()
    sim.sod(day=0)
    with pytest.raises(RuntimeError, match="all trading ticks"):
        sim.eod(day=0)
    old_queue = stock.event_queue
    # Closing marks are different from opening marks; deliberately reverse the
    # instrument insertion order so option expiry depends on the price barrier.
    stock.last_traded_price = Price(110)
    stock.traded_prices[0]["close"] = Price(110)
    for agent, sign in zip(agents, (1, -1), strict=True):
        agent.cash = {"PLN": Price(10000)}
        agent.position[option.asset_id] = 2 * sign
        for contract in (future, expiring):
            agent.futures_position[contract.asset_id] = sign
            agent.futures_value[contract.asset_id] = {
                "avg_initial_price": Price(100),
                "settlement_price": Price(100),
                "collateral": Price(200),
                "unsettled_pnl": Price(0),
            }
    future.last_traded_price = Price(105)
    expiring.last_traded_price = Price(103)
    for agent in agents:
        agent.record_valuation(current_time=0)
    sim.current_time = 1

    def risk(*, day):
        assert SessionContext.current() == SessionContext(day, SessionPhase.RISK_CALCULATION)
        assert all(agent.eod_status == "closed" for agent in agents)
        assert repo.save_eod_portfolio_value.call_count == 2

    sim.calculate_eod_risk = Mock(side_effect=risk)
    sim.eod(day=0)
    assert index.last_traded_price == Price(110)
    assert option.status == expiring.status == "expired"
    for agent, sign in zip(agents, (1, -1), strict=True):
        assert agent.position[option.asset_id] == 0
        assert agent.futures_position[expiring.asset_id] == 0
        assert agent.cash["PLN"] == Decimal(10200 + sign * (400 + 60 + 100))
        assert agent.portfolio_value == agent.cash["PLN"] + Decimal(200)
        assert agent.futures_value[future.asset_id]["settlement_price"] == Price(105)
        assert agent.futures_value[future.asset_id]["unsettled_pnl"] == 0
    assert sim._session_state == "closed"
    sim.eod(day=0)
    sim.calculate_eod_risk.assert_called_once_with(day=0)
    with pytest.raises(RuntimeError, match="ready session"):
        sim.step()
    sim.sod(day=1)
    assert sim._session_state == "ready"
    assert stock.event_queue is not old_queue
    assert option.eod_status == expiring.eod_status == "closed"
    assert all(agent.current_day == 1 for agent in agents)


def test_calibrated_risk_hook_is_part_of_session_barrier(tmp_path, monkeypatch):
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    sim = object.__new__(DailyCalibratedSimulator)
    sim.day = 0
    sim.current_time = sim.sim_time = 1
    sim._session_state = "ready"
    sim.markets = {}
    sim.agents = {}
    sim.market_knowledge_by_asset = {}
    sim.logger = Mock()
    sim.repository = Mock()
    sim.output_dir = tmp_path
    sim.risk_greeks = {"enabled": True}
    sim.risk_var = {"enabled": True}
    sim.fundamental_return_regime = None
    events = []

    def observe(label):
        assert SessionContext.current() == SessionContext(0, SessionPhase.RISK_CALCULATION)
        events.append(label)
        return "calibration"

    monkeypatch.setattr(
        "marketsim.simulator.simulator.write_eod_greeks", lambda *a: observe("greeks")
    )
    monkeypatch.setattr("marketsim.risk.daily_calibration.write_eod_var", lambda *a: observe("var"))
    sim.daily_risk_calibration = SimpleNamespace(append_eod=lambda *a: observe("calibration"))
    sim.eod(day=0)
    assert events == ["greeks", "calibration", "var"]
    assert sim.current_risk_calibration_id == "calibration"
    assert sim._session_state == "closed"
    rows = {row["stage"] for row in sim._phase_timings.rows()}
    assert {"end_of_day.greeks", "end_of_day.risk_calibration", "end_of_day.var"} <= rows
