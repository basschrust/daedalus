"""EoD contract obligations use the same detached settlement boundary as fills."""

import pickle
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.market import FXRateProvider, Price
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.index import Index
from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from marketsim.portfolio.account import Portfolio, PortfolioMark
from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import SettlementTerms
from marketsim.simulator.simulator import Simulator
from marketsim.utils.session_phases import SessionContext, SessionController, SessionPhase
from marketsim.utils.tick_phases import TickController, TickPhase
from tests.market_test_session import MarketTestSession


def account(identity: int) -> Portfolio:
    return Portfolio(agent_id=identity, instrument_classes={7: "option", 8: "future", 9: "future"})


def expiry(*, kind: str, ids: tuple[int, ...], premium: Decimal = Decimal(0)) -> ExpiryBatch:
    return ExpiryBatch(
        day=0,
        terms=SettlementTerms(
            asset_id=7 if kind == "option" else 8,
            instrument_class=kind,
            currency="PLN" if kind == "option" else "EUR",
            multiplier=Decimal(10 if kind == "option" else 20),
            margin_rate=Decimal(0 if kind == "option" else "0.10"),
        ),
        participant_ids=ids,
        premium=premium if kind == "option" else None,
        exercise_price=Decimal(110) if kind == "option" else None,
    )


def margin(*, identity: int, price: int = 105) -> VariationMarginBatch:
    return VariationMarginBatch(
        day=0,
        agent_id=identity,
        marks=(
            PortfolioMark(
                asset_id=9,
                instrument_class="future",
                currency="EUR",
                price=Decimal(price),
                multiplier=Decimal(20),
            ),
        ),
    )


@pytest.mark.parametrize("premium", [Decimal(0), Decimal("12.34")])
def test_option_expiry_pays_signed_payoff_without_trades(premium):
    portfolios = {i: account(i) for i in (1, 2, 3)}
    for i, position in ((1, 3), (2, -3), (3, 0)):
        portfolios[i].position[7] = position
        portfolios[i].cash = {"PLN": Decimal(1000)}
    batch = expiry(kind="option", ids=tuple(portfolios), premium=premium)
    restored = pickle.loads(pickle.dumps(batch))
    assert restored == batch
    with pytest.raises(FrozenInstanceError):
        batch.day = 1
    engine = SettlementEngine(day=0)
    engine.settle_batch(batch=restored, portfolios=portfolios)
    for i, position in ((1, 3), (2, -3), (3, 0)):
        assert portfolios[i].position[7] == 0
        assert portfolios[i].cash["PLN"] == 1000 + position * premium * 10
        assert portfolios[i].portfolio_value == position * premium * 10
        assert portfolios[i].trade_history == {}
    with pytest.raises(RuntimeError, match="repeat"):
        engine.settle_batch(batch=batch, portfolios=portfolios)


def test_expiry_and_variation_margin_use_same_engine_and_keep_order():
    portfolios = {i: account(i) for i in (1, 2, 3)}
    for i, sign in ((1, 1), (2, -1), (3, 0)):
        item = portfolios[i]
        item.cash = {"EUR": Decimal(1000)}
        item.futures_position[8] = sign
        item.futures_value[8].update(
            collateral=Decimal(200 if sign else 0), unsettled_pnl=Decimal(60 * sign)
        )
        item.futures_position[9] = sign
        item.futures_value[9].update(
            settlement_price=Decimal(100), collateral=Decimal(200 if sign else 0)
        )
    engine = SettlementEngine(day=0)
    engine.settle_batch(batch=expiry(kind="future", ids=(1, 2, 3)), portfolios=portfolios)
    for i, sign in ((1, 1), (2, -1), (3, 0)):
        item = portfolios[i]
        assert item.futures_position[8] == 0
        assert 8 not in item.futures_value
        assert item.cash["EUR"] == 1000 + (200 if sign else 0) + 60 * sign
        batch = margin(identity=i) if sign else VariationMarginBatch(day=0, agent_id=i, marks=())
        engine.settle_batch(batch=batch, portfolios=portfolios)
        assert item.cash["EUR"] == 1000 + (200 if sign else 0) + 160 * sign
        if sign:
            assert item.futures_value[9]["settlement_price"] == 105
            assert item.futures_value[9]["unsettled_pnl"] == 0
        assert not item.trade_history
        with pytest.raises(RuntimeError, match="repeat"):
            engine.settle_batch(batch=batch, portfolios=portfolios)
    with pytest.raises(RuntimeError, match="before variation margin"):
        engine.settle_batch(batch=expiry(kind="option", ids=(1, 2, 3)), portfolios=portfolios)


def test_daily_recipient_validation_precedes_mutation():
    portfolios = {1: account(1), 2: account(2)}
    portfolios[1].position[7] = 2
    portfolios[2].position.pop(7)
    batch = expiry(kind="option", ids=(1, 2), premium=Decimal(10))
    engine = SettlementEngine(day=0)
    with pytest.raises(ValueError, match="Missing option"):
        engine.settle_batch(batch=batch, portfolios=portfolios)
    assert portfolios[1].position[7] == 2
    assert portfolios[1].cash["PLN"] == 0
    portfolios[2].position[7] = -2
    portfolios[2].current_day = 1
    with pytest.raises(ValueError, match="another settlement day"):
        engine.settle_batch(batch=batch, portfolios=portfolios)
    assert portfolios[1].position[7] == 2
    with pytest.raises(ValueError, match="Unknown settlement participant"):
        engine.settle_batch(batch=batch, portfolios={1: portfolios[1]})
    with pytest.raises(ValueError, match="Duplicate expiry participant"):
        replace(batch, participant_ids=(1, 1))
    with pytest.raises(ValueError, match="nonnegative payoff"):
        replace(batch, premium=Decimal(-1))


def test_margin_requires_complete_finite_marks():
    item = account(1)
    item.futures_position[9] = 1
    engine = SettlementEngine(day=0)
    batch = margin(identity=1)
    with pytest.raises(ValueError, match="exactly the open"):
        engine.settle_batch(batch=replace(batch, marks=()), portfolios={1: item})
    with pytest.raises(ValueError, match="Duplicate variation"):
        replace(batch, marks=batch.marks * 2)
    with pytest.raises(ValueError, match="Invalid futures"):
        replace(batch, marks=(replace(batch.marks[0], price=Decimal("NaN")),))
    assert item.cash["EUR"] == 0


def test_daily_settlement_phase_and_clock_enforced():
    item = account(1)
    batch = expiry(kind="option", ids=(1,))
    with pytest.raises(ValueError, match="another day or tick"):
        SettlementEngine(day=0, tick=0).settle_batch(batch=batch, portfolios={1: item})
    with pytest.raises(ValueError, match="another day or tick"):
        SettlementEngine(day=1).settle_batch(batch=batch, portfolios={1: item})
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        with pytest.raises(RuntimeError, match="trading tick"):
            SettlementEngine(day=0).settle_batch(batch=batch, portfolios={1: item})
    session = SessionController(day=0, opening=False)
    with session.phase(SessionPhase.MARKET_CLOSE):
        with pytest.raises(RuntimeError, match="requires CONTRACT_SETTLEMENT"):
            SettlementEngine(day=0).settle_batch(batch=batch, portfolios={1: item})
    with session.phase(SessionPhase.PRICE_FINALIZATION):
        pass
    with session.phase(SessionPhase.CONTRACT_SETTLEMENT):
        SettlementEngine(day=0).settle_batch(batch=batch, portfolios={1: item})


def test_managed_expiry_and_later_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", Mock(return_value=Mock())
    )
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", Mock(return_value=Mock()))
    monkeypatch.setattr("marketsim.database.risk.performance_store.record_performance", Mock())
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
    expired = Future(
        repository=repo, underlying=index, expiration=0, multiplier=20, margin_rate=0.1
    )
    survivor = Future(
        repository=repo, underlying=index, expiration=9, multiplier=20, margin_rate=0.1
    )
    markets = {m.asset_id: m for m in (option, expired, survivor, index, stock)}
    actors = [
        PassiveAgent(
            markets=[stock, option, expired, survivor],
            repository=repo,
            group="passive",
            configuration={},
            fx_rate_provider=FXRateProvider(),
        )
        for _ in range(2)
    ]
    for market in (stock, option, expired, survivor):
        MarketTestSession.register(market=market, agents=actors)
    sim = object.__new__(Simulator)
    sim.seed = 67
    sim.day = sim.current_time = 0
    sim.sim_time = 1
    sim.markets = markets
    sim.agents = {actor.agent_id: actor for actor in actors}
    sim.logger = Mock()
    sim.output_dir = tmp_path
    sim.market_knowledge_by_asset = {}
    sim.risk_greeks = {}
    sim._session_state = "not_started"
    seen = []
    original = SettlementEngine.settle_batch

    def observe(self, *, batch, portfolios):
        assert SessionContext.current().phase == SessionPhase.CONTRACT_SETTLEMENT
        assert all(type(item) is Portfolio for item in portfolios.values())
        seen.append((self, batch))
        return original(self, batch=batch, portfolios=portfolios)

    monkeypatch.setattr(SettlementEngine, "settle_batch", observe)
    for actor in actors:
        actor.settle = Mock(side_effect=AssertionError("Direct futures settlement"))
        actor.update_position = Mock(side_effect=AssertionError("Direct option settlement"))
        actor.settle_futures_mtm = Mock(side_effect=AssertionError("Direct variation margin"))
        actor.on_execution = Mock(side_effect=AssertionError("Expiry is not a trade"))
    option.exercise = expired.exercise = Mock(side_effect=AssertionError("Direct exercise"))
    for day in range(4):
        sim.sod(day=day)
        if day == 0:
            stock.last_traded_price = Price(110)
            stock.traded_prices[0]["close"] = Price(110)
            expired.last_traded_price = Price(103)
            survivor.last_traded_price = Price(105)
            for actor, sign in zip(actors, (1, -1), strict=True):
                actor.cash = {"PLN": Decimal(10000)}
                actor.position[option.asset_id] = 2 * sign
                for contract in (expired, survivor):
                    actor.futures_position[contract.asset_id] = sign
                    actor.futures_value[contract.asset_id].update(
                        avg_initial_price=Price(100),
                        settlement_price=Price(100),
                        collateral=Price(200),
                        unsettled_pnl=Price(0),
                    )
        for actor in actors:
            actor.record_valuation(current_time=0)
        sim.current_time = 1
        sim.eod(day=day)
        assert sim._session_state == "closed"
        assert option.status == expired.status == "expired"
        assert repo.save_option_expiration.call_count == 1
        assert all(
            actor.position[option.asset_id] == actor.futures_position[expired.asset_id] == 0
            for actor in actors
        )
        if day == 0:
            assert len({id(engine) for engine, _ in seen}) == 1
            assert [type(batch) for _, batch in seen] == [
                ExpiryBatch,
                ExpiryBatch,
                VariationMarginBatch,
                VariationMarginBatch,
            ]
            for actor, sign in zip(actors, (1, -1), strict=True):
                assert actor.cash["PLN"] == 10200 + sign * (400 + 60 + 100)
                assert expired.asset_id not in actor.markets
                assert expired.asset_id in actor.abandoned_markets
    assert len([b for _, b in seen if type(b) is ExpiryBatch]) == 2
    assert len([b for _, b in seen if type(b) is VariationMarginBatch]) == 8
    assert repo.save_option_expiration.call_count == 1


@pytest.mark.parametrize(
    ("side", "spot", "expected"),
    [("CALL", 110, 10), ("CALL", 90, 0), ("PUT", 90, 10), ("PUT", 110, 0)],
)
def test_standalone_option_exercise_retains_payoff_and_audit(
    tmp_path, monkeypatch, side, spot, expected
):
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", Mock(return_value=Mock())
    )
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", Mock(return_value=Mock()))
    repo = Mock()
    stock = Security(
        repository=repo,
        name="stock",
        instrument_class="stock",
        reference_price=Price(100),
        output_dir=tmp_path,
    )
    option = Option(
        repository=repo,
        underlying=stock,
        derivatives_config={
            "strike": 100,
            "expiration": 1,
            "option_side": side,
            "volatility_source": "fixed",
            "multiplier": 10,
        },
        output_dir=tmp_path,
    )
    holder = PassiveAgent(
        markets=[option],
        repository=repo,
        configuration={},
        group="passive",
        output_dir=tmp_path,
    )
    MarketTestSession.register(market=option, agents=[holder])
    holder.position[option.asset_id] = 2
    assert option.prepare_expiry() is None
    assert holder.position[option.asset_id] == 2
    assert repo.save_option_expiration.call_count == 0
    option.current_day = holder.current_day = 1
    stock.last_traded_price = Price(spot)
    batch = option.prepare_expiry()
    assert batch is not None
    assert batch.premium == expected
    assert holder.position[option.asset_id] == 2
    assert option.status == "active"
    # The captured payoff and exercise mark are not recalculated at application.
    stock.last_traded_price = Price(200)
    SettlementEngine(day=1).settle_batch(
        batch=batch, portfolios={holder.agent_id: holder.portfolio}
    )
    option.complete_expiry(batch=batch)
    assert holder.position[option.asset_id] == 0
    assert holder.cash["PLN"] == 20 * expected
    assert option.status == "expired"
    audit = repo.save_option_expiration.call_args.kwargs["option_expiration_df"]
    assert audit.iloc[0]["exercise_price"] == spot
    assert audit.iloc[0]["premium"] == expected
    assert option.prepare_expiry() is None
    assert repo.save_option_expiration.call_count == 1
