"""The real simulator invokes reconciliation without changing economic outcomes."""

from dataclasses import FrozenInstanceError
from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.market.fourheap.order import Order
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.instruments.future import Future
from marketsim.market.instruments.index import Index
from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import (
    InstrumentLifecycleView,
    RegisteredParticipant,
)
from marketsim.market.price import Price
from marketsim.portfolio.fingerprint import PortfolioFingerprint
from marketsim.settlement.reconciliation import AccountingReports
from marketsim.simulator.simulator import Simulator
from marketsim.utils.id_generator import IdGenerator, use_id_generator
from tests.settlement.test_accounting_reconciliation import EodStore


def run_simulation(
    *, tmp_path, monkeypatch, enabled: bool, derivatives: bool = False, isolated: bool = False
):
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true" if enabled else "false")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", lambda **kw: Mock()
    )
    monkeypatch.setattr("marketsim.database.risk.performance_store.record_performance", Mock())
    # EodStore uses SQLite to test portfolio readback, not the production
    # DuckDB/Snowflake pricing-volatility reporting backend. Patch the writer
    # where Option uses it; keep the actual opening-mark calculation intact.
    volatility_writer = Mock()
    monkeypatch.setattr(
        "marketsim.market.instruments.option.record_option_pricing_volatility",
        volatility_writer,
    )
    store = EodStore()
    repository = store.repository
    ids = IdGenerator()
    with use_id_generator(ids):
        market = Security(
            name="STOCK",
            market_type="continuous",
            reference_price=Price(100),
            repository=repository,
            output_dir=tmp_path,
        )
        tradable = [market]
        all_markets = [market]
        if derivatives:
            index = Index(
                repository=repository,
                name="INDEX",
                components={market.asset_id: {"security": market, "weight": 1}},
                output_dir=tmp_path,
            )
            option = Option(
                repository=repository,
                underlying=index,
                name="CALL",
                derivatives_config={
                    "strike": 90,
                    "expiration": 0,
                    "option_side": "CALL",
                    "volatility_source": "fixed",
                    "multiplier": 10,
                },
                output_dir=tmp_path,
            )
            future = Future(
                repository=repository,
                underlying=index,
                name="FUTURE",
                expiration=5,
                multiplier=20,
                margin_rate=0.1,
                output_dir=tmp_path,
            )
            expiring = Future(
                repository=repository,
                underlying=index,
                name="EXPIRING",
                expiration=0,
                multiplier=20,
                margin_rate=0.1,
                output_dir=tmp_path,
            )
            tradable.extend((option, future, expiring))
            all_markets.extend((index, option, future, expiring))
        agents = [
            PassiveAgent(
                markets=tradable,
                repository=repository,
                configuration={},
                group="test",
                fx_rate_provider=FXRateProvider(),
                sim_time=2,
                output_dir=tmp_path,
            )
            for _ in range(2)
        ]
    for agent in agents:
        agent.credit_cash(amount=Decimal(100000))
    for venue in tradable:
        if isolated:
            for agent in agents:
                venue.register_participant(agent_id=agent.agent_id, group=agent.group)
        else:
            venue.add_agents(agents)
    sim = object.__new__(Simulator)
    sim.id_generator = ids
    sim.day = sim.current_time = 0
    sim.seed = 67
    sim.sim_time = 2
    sim.lob_plot_interval = 100
    sim.logger = Mock()
    sim.output_dir = tmp_path
    sim.repository = repository
    sim.risk_greeks = {}
    sim.market_knowledge_by_asset = {}
    sim.markets = {venue.asset_id: venue for venue in all_markets}
    sim.agents = {agent.agent_id: agent for agent in agents}
    sim._session_state = "not_started"
    if isolated:
        sim._lifecycle_views = InstrumentLifecycleView.capture(markets=sim.markets)
        for agent in agents:
            agent.bind_market_lifecycle(views=sim._lifecycle_views)
        for venue in tradable:
            assert all(
                isinstance(member, RegisteredParticipant) for member in venue.agents.values()
            )
        for agent in agents:
            for view in agent.markets.values():
                assert isinstance(view, InstrumentLifecycleView)
                assert not hasattr(view, "order_book")
                assert not hasattr(view, "agents")
                assert not hasattr(view, "repository")
                with pytest.raises(FrozenInstanceError):
                    view.last_traded_price = Decimal(1)
    outcomes = []
    for day in range(2):
        sim.sod(day=day)
        buyer, seller = agents
        # First tick establishes resting bids at distinct prices. The next
        # tick's large sell order splits into two different matched prices.
        active = [venue for venue in tradable if venue.status == "active"]
        for venue in active:
            for quantity, price in ((2, 100), (3, 99)):
                venue.add_orders(
                    [
                        Order(
                            order_id=buyer.next_order_id(),
                            agent_id=buyer.agent_id,
                            asset_id=venue.asset_id,
                            day=day,
                            time=0,
                            order_type=1,
                            quantity=quantity,
                            price=Price(price),
                        )
                    ]
                )
        sim.step()
        for venue in active:
            venue.add_orders(
                [
                    Order(
                        order_id=seller.next_order_id(),
                        agent_id=seller.agent_id,
                        asset_id=venue.asset_id,
                        day=day,
                        time=1,
                        order_type=-1,
                        quantity=4,
                        price=Price(98),
                    )
                ]
            )
        sim.step()
        for venue in active:
            assert len(venue._executions) == 2
            assert sum(row["quantity"] for row in venue._executions) == 4
        sim.eod(day=day)
        if isolated:
            for agent in agents:
                assert all(
                    isinstance(view, InstrumentLifecycleView)
                    for view in (*agent.markets.values(), *agent.abandoned_markets.values())
                )
                if derivatives:
                    assert agent.abandoned_markets[expiring.asset_id].status == "expired"
        assert sim._session_state == "closed"
        outcomes.append(
            (
                {venue.asset_id: list(venue._executions) for venue in active},
                {venue.asset_id: dict(venue._submitted_order_records) for venue in active},
                PortfolioFingerprint.capture(
                    portfolios={identity: a.portfolio for identity, a in sim.agents.items()}
                ),
                tuple(a.order_ids.snapshot() for a in agents),
            )
        )
    reports = getattr(sim, "_accounting_reports", {})
    assert getattr(sim, "_accounting_audit", None) is None
    if enabled:
        assert set(reports) == {0, 1}
        assert reports[0].closing.state_sha256 == reports[1].opening_sha256
        assert all(report.ticks == 2 for report in reports.values())
        if derivatives:
            assert reports[0].executions == 8 and reports[1].executions == 4
            assert reports[0].expiry_batches == 2 and reports[1].expiry_batches == 0
            assert all(agent.position[option.asset_id] == 0 for agent in agents)
            assert all(agent.futures_position[expiring.asset_id] == 0 for agent in agents)
        else:
            assert all(report.executions == 2 for report in reports.values())
        assert (tmp_path / AccountingReports.FILENAME).exists()
        stages = {row["stage"] for row in sim._phase_timings.rows()}
        assert "accounting.execution_replay" in stages
        assert "accounting.eod_reconciliation" in stages
    else:
        assert not reports
        assert not (tmp_path / AccountingReports.FILENAME).exists()
    if derivatives:
        volatility_writer.assert_called_once()
        recorded = volatility_writer.call_args.kwargs
        assert recorded["day"] == 0
        assert recorded["asset_id"] == option.asset_id
        assert recorded["source"] == recorded["status"] == "fixed"
        assert recorded["annual_sigma"] == option.volatility
    else:
        volatility_writer.assert_not_called()
    store.connection.close()
    return outcomes, reports


def test_audit_does_not_change_real_matching_and_accounting(tmp_path, monkeypatch):
    disabled, _ = run_simulation(tmp_path=tmp_path / "off", monkeypatch=monkeypatch, enabled=False)
    enabled, reports = run_simulation(
        tmp_path=tmp_path / "on", monkeypatch=monkeypatch, enabled=True
    )
    repeated, repeated_reports = run_simulation(
        tmp_path=tmp_path / "repeat", monkeypatch=monkeypatch, enabled=True
    )
    assert disabled == enabled == repeated
    assert reports == repeated_reports


def test_audit_with_real_derivative_expiry_and_next_session(tmp_path, monkeypatch):
    disabled, _ = run_simulation(
        tmp_path=tmp_path / "off",
        monkeypatch=monkeypatch,
        enabled=False,
        derivatives=True,
    )
    enabled, reports = run_simulation(
        tmp_path=tmp_path / "on",
        monkeypatch=monkeypatch,
        enabled=True,
        derivatives=True,
    )
    assert disabled == enabled
    assert reports[0].expiry_batches == 2


def test_isolated_market_and_agent_objects_preserve_accounting(tmp_path, monkeypatch):
    legacy, legacy_reports = run_simulation(
        tmp_path=tmp_path / "legacy",
        monkeypatch=monkeypatch,
        enabled=True,
        derivatives=True,
    )
    isolated, reports = run_simulation(
        tmp_path=tmp_path / "isolated",
        monkeypatch=monkeypatch,
        enabled=True,
        derivatives=True,
        isolated=True,
    )
    assert isolated == legacy
    assert reports == legacy_reports
