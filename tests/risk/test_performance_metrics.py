"""Pure statistics and backend-neutral EOD performance regression tests."""

from decimal import Decimal
from sqlite3 import connect
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from marketsim.database.risk.performance_store import PerformanceStore
from marketsim.risk.performance_metrics import summarise_returns


def test_sharpe_uses_daily_returns_and_zero_risk_free_hurdle():
    returns = np.tile([0.01, -0.003, 0.006, -0.002], 10)
    benchmark = np.tile([0.004, -0.002, 0.002, 0.001], 10)
    wealth = 1000 * np.cumprod(np.r_[1, 1 + returns])
    frame = pd.DataFrame(
        {
            "day": range(41),
            "equity": wealth,
            "apl_return": np.r_[np.nan, returns],
            "hpl_return": np.r_[np.nan, returns],
            "benchmark_return": np.r_[np.nan, benchmark],
        }
    )
    report = summarise_returns(agent_id=1, day=40, basis="APL", history=frame)
    assert report["observations"] == 40
    assert report["sharpe"] == pytest.approx(
        np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252)
    )
    active = returns - benchmark
    assert report["information_ratio"] == pytest.approx(
        np.mean(active) / np.std(active, ddof=1) * np.sqrt(252)
    )
    assert report["cumulative_return"] == pytest.approx(np.prod(1 + returns) - 1)
    assert report["max_drawdown"] is not None


def test_less_than_twenty_observations_is_not_a_published_sharpe():
    frame = pd.DataFrame(
        {
            "day": [0, 1, 2],
            "equity": [100, 105, 110],
            "apl_return": [None, 0.05, 0.047619],
            "hpl_return": [None, 0.04, 0.03],
            "benchmark_return": [None, 0.01, -0.01],
        }
    )
    result = summarise_returns(agent_id=1, day=2, basis="HPL", history=frame)
    assert result["status"] == "INSUFFICIENT_HISTORY"
    assert result["sharpe"] is None
    assert result["information_ratio"] is None
    assert result["observations"] == 2


def _database():
    conn = connect(":memory:")
    conn.executescript("""
        CREATE TABLE eod_agent_portfolio_value (day INTEGER, agent_id INTEGER, portfolio_value DOUBLE);
        CREATE TABLE eod_agent_positions (day INTEGER, agent_id INTEGER, asset_id INTEGER, position INTEGER);
        CREATE TABLE eod_agent_futures_position (day INTEGER, agent_id INTEGER, asset_id INTEGER, position INTEGER);
        CREATE TABLE eod_agent_cash (day INTEGER, agent_id INTEGER, cash DOUBLE, currency VARCHAR);
        CREATE TABLE eod_agent_futures_value (day INTEGER, agent_id INTEGER, asset_id INTEGER, collateral DOUBLE);
        CREATE TABLE eod_prices (day INTEGER, asset_id INTEGER, close DOUBLE);
        CREATE TABLE securities_indices (index_id INTEGER, name VARCHAR, short_name VARCHAR);
        CREATE TABLE eod_index_values (day INTEGER, index_id INTEGER, close DOUBLE);
        INSERT INTO securities_indices VALUES (10,'WIG20','WIG20');
        INSERT INTO eod_index_values VALUES (0,10,2500),(1,10,2550);
        INSERT INTO eod_prices VALUES (0,1,100),(1,1,105),(0,2,3000),(1,2,3010);
        INSERT INTO eod_agent_positions VALUES (0,7,1,2);
        INSERT INTO eod_agent_futures_position VALUES (0,7,2,1);
        INSERT INTO eod_agent_cash VALUES (0,7,800,'PLN');
        INSERT INTO eod_agent_futures_value VALUES (0,7,2,200);
        INSERT INTO eod_agent_portfolio_value VALUES (0,7,1200),(1,7,1450);
    """)
    return conn


def _agent(conn, *, equity=1450):
    market = SimpleNamespace(asset_id=1, instrument_class="stock", currency="PLN")
    future = SimpleNamespace(asset_id=2, instrument_class="future", currency="PLN", multiplier=20)
    return SimpleNamespace(
        repository=SimpleNamespace(connection=conn),
        agent_id=7,
        base_currency="PLN",
        portfolio_value=Decimal(str(equity)),
        markets={1: market, 2: future},
        abandoned_markets={},
        logger=MagicMock(),
        fx_rate_provider=SimpleNamespace(convert=lambda amount, *, day, base, quote: amount),
    )


def test_eod_apl_hpl_wig20_and_futures_multiplier():
    conn = _database()
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    values = conn.execute(
        "SELECT apl, apl_return, hpl, hpl_return, benchmark_return, status "
        "FROM eod_agent_performance"
    ).fetchone()
    # APL = 1450-1200 = 250; HPL = 2*(105-100) + 1*20*(3010-3000) = 210.
    assert values[:5] == pytest.approx((250, 250 / 1200, 210, 210 / 1200, 0.02), rel=1e-8)
    assert values[5] == "OK"
    assert conn.execute("SELECT COUNT(*) FROM eod_agent_performance_metrics").fetchone()[0] == 2
    store.record(agent=agent, day=1)
    assert conn.execute("SELECT COUNT(*) FROM eod_agent_performance").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM eod_agent_performance_metrics").fetchone()[0] == 2
    conn.close()


def test_missing_mark_is_not_implicitly_zero_hpl():
    conn = _database()
    conn.execute("DELETE FROM eod_prices WHERE day=1 AND asset_id=2")
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    pnl, status = conn.execute("SELECT hpl,status FROM eod_agent_performance").fetchone()
    assert pnl is None
    assert status == "HPL_UNAVAILABLE"
    assert agent.logger.warning.called
    conn.close()


def test_zero_equity_prevents_invalid_return():
    conn = _database()
    conn.execute("UPDATE eod_agent_portfolio_value SET portfolio_value=0 WHERE day=0")
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    apl, ret, status = conn.execute(
        "SELECT apl,apl_return,status FROM eod_agent_performance"
    ).fetchone()
    assert apl == 1450
    assert ret is None
    assert status == "NONPOSITIVE_EQUITY"
    conn.close()


def test_readable_csv_and_wig20_chart(tmp_path, monkeypatch):
    from marketsim.plot import performance_report

    daily = pd.DataFrame(
        [
            dict(
                day=day,
                agent_id=7,
                equity=1000 * (1.01**day),
                previous_equity=None if day == 0 else 1000 * 1.01 ** (day - 1),
                apl=None if day == 0 else 1000 * 0.01 * 1.01 ** (day - 1),
                apl_return=None if day == 0 else 0.01,
                hpl=None if day == 0 else 10,
                hpl_return=None if day == 0 else 0.01,
                benchmark_id=10,
                benchmark_close=2500 * 1.005**day,
                benchmark_return=None if day == 0 else 0.005,
                status="OK",
            )
            for day in range(25)
        ]
    )
    base = summarise_returns(agent_id=7, day=24, basis="APL", history=daily)
    hypothetical = summarise_returns(agent_id=7, day=24, basis="HPL", history=daily)
    agents = pd.DataFrame([{"agent_id": 7, "group_name": "noise", "name": "A"}])
    monkeypatch.setattr(
        performance_report,
        "load_performance_data",
        lambda **_: (daily, pd.DataFrame([base, hypothetical]), agents),
    )
    charts = performance_report.write_performance_report(
        db_path=tmp_path / "unused.duckdb", output_dir=tmp_path
    )
    assert [file.name for file in charts] == ["performance_vs_wig20.png"]
    for filename in ("performance_daily.csv", "performance_agents.csv", "performance_groups.csv"):
        assert (tmp_path / filename).is_file()
    assert set(pd.read_csv(tmp_path / "performance_agents.csv").pnl_basis) == {"APL", "HPL"}


def test_first_eod_has_no_manufactured_return():
    conn = _database()
    conn.execute("DELETE FROM eod_agent_portfolio_value WHERE day=0")
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=0)
    values = conn.execute(
        "SELECT apl_return,hpl_return,benchmark_return,status FROM eod_agent_performance"
    ).fetchone()
    assert values == (None, None, None, "FIRST_EOD")
    conn.close()


def test_short_future_has_negative_hypothetical_pnl():
    conn = _database()
    conn.execute("UPDATE eod_agent_futures_position SET position=-2 WHERE agent_id=7")
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    hpl = conn.execute("SELECT hpl FROM eod_agent_performance").fetchone()[0]
    assert hpl == pytest.approx(2 * 5 - 2 * 20 * 10)
    conn.close()


def test_option_multiplies_price_movement_and_fx_revaluation():
    conn = _database()
    conn.execute("INSERT INTO eod_prices VALUES (0,3,10),(1,3,12)")
    conn.execute("INSERT INTO eod_agent_positions VALUES (0,7,3,2)")
    option = SimpleNamespace(asset_id=3, instrument_class="option", currency="EUR", multiplier=10)
    agent = _agent(conn)
    agent.markets[3] = option
    agent.fx_rate_provider.convert = lambda amount, *, day, base, quote: (
        amount * (Decimal("4.1") if day == 1 else Decimal("4.0")) if base == "EUR" else amount
    )
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    # Existing PLN stock/future: +210; frozen EUR option: 2*10*(12*4.1-10*4)=184.
    hpl = conn.execute("SELECT hpl FROM eod_agent_performance").fetchone()[0]
    assert hpl == pytest.approx(394)
    conn.close()


def test_missing_benchmark_does_not_invent_relative_performance():
    conn = _database()
    conn.execute("DELETE FROM eod_index_values")
    agent = _agent(conn)
    store = PerformanceStore(agent.repository)
    store.record(agent=agent, day=1)
    state, benchmark = conn.execute(
        "SELECT status, benchmark_return FROM eod_agent_performance"
    ).fetchone()
    assert state == "BENCHMARK_UNAVAILABLE"
    assert benchmark is None
    result = store.history(agent_id=7)
    assert result.iloc[0].apl_return == pytest.approx(250 / 1200)
    conn.close()
