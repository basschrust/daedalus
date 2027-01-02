"""Finalization is a read-only, deterministic projection of the completed run."""

from __future__ import annotations

import hashlib
import pickle
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from marketsim.database.agent_execution_activity import load_agent_daily_trade_value
from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.database.report_data import ReportData
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.instruments.option import Option
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut
from marketsim.market.valuation_libs.historical_volatility import annualized_historical_volatility
from marketsim.plot import option_history
from marketsim.plot.agent_portfolio_report import plot_agent_history_multicurrency
from marketsim.plot.daedalus_plot_extensions import plot_combined_candles
from marketsim.plot.execution_volumes import plot_execution_volumes_by_asset
from marketsim.plot.report_session import ReportSession
from marketsim.plot.report_tasks import MarketReport, SessionCandleReport
from marketsim.utils.phase_timings import PhaseTimings


class QueryCounter:
    def __init__(self, connection) -> None:
        self.connection = connection
        self.selects = 0

    def execute(self, query, parameters=None):
        assert query.strip().upper().startswith("SELECT")
        self.selects += 1
        return self.connection.execute(query, parameters)


def test_duckdb_batches_preserve_owner_data_and_share_closes(tmp_path, monkeypatch) -> None:
    repo = Repository(output_dir=tmp_path)
    connection = repo.connection
    try:
        connection.execute(
            "INSERT INTO eod_agent_positions VALUES (0, 3, 10, 4), (0, 7, 10, -5), (1, 3, 10, 2)"
        )
        connection.execute("INSERT INTO eod_agent_futures_position VALUES (1, 3, 11, -2)")
        connection.execute(
            "INSERT INTO eod_agent_cash VALUES (0, 3, 1000, 'PLN'), (0, 7, 10, 'USD')"
        )
        connection.execute("INSERT INTO eod_agent_portfolio_value VALUES (0, 3, 1100)")
        connection.execute(
            "INSERT INTO eod_prices VALUES (0, 10, 20, 21, 19, 20.25, 4, NULL), "
            "(1, 10, 21, 22, 20, 21.5, 5, NULL)"
        )
        connection.execute("INSERT INTO eod_index_values VALUES (0, 12, 100, 103, 99, 102)")
        connection.execute(
            """
            INSERT INTO market_trades
                (day, asset_id, agent_id, order_side, executed_price, executed_volume)
            VALUES (0, 10, 3, 1, 20.5, 2), (0, 10, 3, 1, 20.25, 4),
                   (0, 10, 7, -1, 20.5, 2), (0, 10, 3, -1, 20.5, 6),
                   (0, 10, 3, 0, 20.5, 6)
            """
        )
        ids = (3, 7, 99)
        expected = {
            (identity, name): getattr(repo, name)(agent_id=identity)
            for identity in ids
            for name in (
                "get_eod_positions",
                "get_eod_futures_positions",
                "get_eod_cash",
                "get_eod_portfolio_values",
            )
        }
        activity = {
            identity: load_agent_daily_trade_value(repository=repo, agent_id=identity)
            for identity in ids
        }
        prices = repo.get_eod_prices(asset_id=10)
        index = repo.get_eod_index_values(index_id=12)
        monkeypatch.setattr(ReportData, "BATCH_SIZE", 2)
        counter = QueryCounter(connection)
        repo.connection = counter
        data = ReportData(repository=repo, agent_ids=ids)
        for identity in ids:
            for name in (
                "get_eod_positions",
                "get_eod_futures_positions",
                "get_eod_cash",
                "get_eod_portfolio_values",
            ):
                pd.testing.assert_frame_equal(
                    getattr(data, name)(agent_id=identity), expected[identity, name]
                )
            pd.testing.assert_frame_equal(
                data.trade_activity(agent_id=identity), activity[identity]
            )
        assert counter.selects == 10  # Five SELECTs per batch, not per owner.
        for _ in range(5):
            pd.testing.assert_frame_equal(data.get_eod_prices(asset_id=10), prices)
            pd.testing.assert_frame_equal(data.get_eod_index_values(index_id=12), index)
            assert data.closing_marks(asset_id=10) == {0: 20.25, 1: 21.5}
        assert counter.selects == 12
        changed = data.get_eod_prices(asset_id=10)
        changed.loc[0, "close"] = -1
        pd.testing.assert_frame_equal(data.get_eod_prices(asset_id=10), prices)
        # A report data source cannot leak another participant's data.
        assert data.get_eod_positions(agent_id=99).empty
    finally:
        repo.connection = connection
        repo.close()


def test_option_history_reuses_exact_rolling_sigma_but_not_contract_price(tmp_path) -> None:
    dates = pd.bdate_range("2026-01-02", periods=30)
    # Include invalid input, fallback windows, and future data.
    history = pd.DataFrame(
        {"close": [100 + (i % 5) * 2 + i / 3 for i in range(len(dates))]}, index=dates
    )
    history.loc[dates[8], "close"] = float("nan")
    repo = Mock()
    repo.get_eod_prices.side_effect = lambda *, asset_id: pd.DataFrame(
        {"day": [0], "theoretical": [float(asset_id)]}
    )
    cutoff = dates[-2]
    base = dict(
        simulation_dates=[cutoff, dates[-1]],
        underlying=SimpleNamespace(historical_ohlcv=history),
        volatility_source="historical",
        volatility_lookback_sessions=5,
        volatility_min_returns=3,
        volatility_fallback=0.25,
        r=0.01,
        expiration=10,
        repository=repo,
    )
    timings = PhaseTimings(enabled=True)
    timings.begin_day(-1)
    with (
        ReportSession(repository=repo, agent_ids=(), timings=timings, workers=1),
        patch.object(
            option_history,
            "annualized_historical_volatility",
            wraps=annualized_historical_volatility,
        ) as estimator,
    ):
        for asset_id, side, strike in ((21, "CALL", 100), (22, "PUT", 110), (23, "CALL", 120)):
            option = SimpleNamespace(asset_id=asset_id, option_side=side, strike=strike, **base)
            expected = {}
            dates_before = history.index[history.index < cutoff]
            for i, dt in enumerate(dates_before):
                spot = history.at[dt, "close"]
                if pd.isna(spot):
                    continue
                sigma = annualized_historical_volatility(
                    closes=history.loc[:dt, "close"], lookback_sessions=5, min_returns=3
                )
                model = BSCall if side == "CALL" else BSPut
                expected[dt] = model(
                    S=float(spot),
                    K=float(strike),
                    r=0.01,
                    volatility=0.25 if sigma is None else sigma,
                    Time=(10 + len(dates_before) - i) / 248.0,
                    d=0.0,
                )["price"]
            expected[cutoff] = float(asset_id)
            pd.testing.assert_series_equal(
                Option.get_theoretical_history(option),
                pd.Series(expected, dtype=float, name="theoretical"),
                check_exact=True,
            )
        assert estimator.call_count == len(dates_before) - 1
        # A different estimation policy must not reuse the previous sigma path.
        changed = SimpleNamespace(
            asset_id=24,
            option_side="CALL",
            strike=100,
            **{**base, "volatility_lookback_sessions": 6},
        )
        Option.get_theoretical_history(changed)
        assert estimator.call_count == 2 * (len(dates_before) - 1)
    assert ReportSession.current(repository=repo) is None


def _pngs(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*.png")
    }


def test_serial_and_spawn_render_same_chart_bytes_and_no_db_access(tmp_path) -> None:
    repo = Mock()
    repo.get_eod_prices.side_effect = lambda *, asset_id: pd.DataFrame(
        {"day": [0, 1], "close": [10.0 + asset_id, 11.0 + asset_id]}
    )
    market_ids = range(1, 10)
    markets = {
        asset_id: SimpleNamespace(
            asset_id=asset_id,
            currency="USD" if asset_id == 1 else "PLN",
            instrument_class="future" if asset_id == 9 else "stock",
            multiplier=20 if asset_id == 9 else 1,
            repository=repo,
        )
        for asset_id in market_ids
    }
    labels = {asset_id: f"STK{asset_id}.WA" for asset_id in market_ids}
    positions = pd.DataFrame(
        [(day, asset_id, asset_id - day) for day in (0, 1) for asset_id in market_ids],
        columns=["time_step", "asset_id", "position"],
    )
    cash = pd.DataFrame({"time_step": [0, 1], "cash": [1000, 1001], "currency": ["PLN", "PLN"]})
    values = pd.DataFrame({"time_step": [0, 1], "portfolio_value": [1000, 1001]})
    activity = pd.DataFrame(
        [(0, 1, 1, 100.25), (1, 9, -1, 30.5)],
        columns=["day", "asset_id", "order_side", "native_turnover"],
    )
    fx = FXRateProvider({(0, "USD", "PLN"): Decimal("3.9")})
    history = pd.DataFrame(
        {
            "open": [10.0, 11.0],
            "high": [11.0, 12.0],
            "low": [9.0, 10.0],
            "close": [10.5, 11.5],
            "volume": [20, 30],
        },
        index=pd.to_datetime(["2026-01-05", "2026-01-06"]),
    )
    prices = pd.DataFrame(
        {
            "day": [0, 1],
            "open": [11.0, 12.0],
            "high": [12.0, 13.0],
            "low": [10.0, 11.0],
            "close": [11.5, 12.5],
            "volume": [30, 40],
            "theoretical": [12.0, 13.0],
        }
    )
    calendar = ["2026-01-07", "2026-01-08"]
    volumes = pd.DataFrame(
        [(1, "MM", 1, "waited", 7), (1, "MM", -1, "arrived", 3), (2, "MM", 1, "waited", 0)],
        columns=["asset_id", "agent_group", "order_side", "executed_mode", "volume"],
    )
    old = tmp_path / "legacy"
    old.mkdir()
    inputs = dict(
        position_history=positions,
        cash_history=cash,
        value_history=values,
        title="Agent summary",
        labels_map=labels,
        markets_map=markets,
        calendar_dates=calendar,
        trade_activity=activity,
        reporting_currency="PLN",
        fx_rate_provider=fx,
    )
    plot_agent_history_multicurrency(**inputs, output_file=old / "agent.png")
    plot_combined_candles(history, prices, calendar, old / "market.png", "Option history")
    SessionCandleReport(
        prices=prices.set_index("day"),
        output_file=str(old / "future.png"),
        title="Future",
        derivative=True,
    ).render()
    plot_execution_volumes_by_asset(volumes, output_dir=old, labels_map=labels)
    for count in (1, 2):
        dest = tmp_path / f"workers_{count}"
        dest.mkdir()
        timing = PhaseTimings(enabled=True)
        timing.begin_day(-1)
        repo.reset_mock()
        completed = []
        with ReportSession(repository=repo, agent_ids=(), timings=timing, workers=count) as report:
            report.summarize(
                show_summary=lambda: report.agent_report(
                    **inputs, output_file=str(dest / "agent.png")
                ),
                on_complete=lambda: completed.append("agent"),
            )
            report.summarize(
                show_summary=lambda: report.submit(
                    task=MarketReport(
                        history, prices, tuple(calendar), str(dest / "market.png"), "Option history"
                    ),
                    prefix="finalization.market_reports",
                ),
                on_complete=lambda: completed.append("market"),
            )
            report.submit(
                task=SessionCandleReport(
                    prices=prices.set_index("day"),
                    output_file=str(dest / "future.png"),
                    title="Future",
                    derivative=True,
                ),
                prefix="finalization.market_reports",
            )
            paths = plot_execution_volumes_by_asset(
                volumes, output_dir=dest, labels_map=labels, report_session=report
            )
            assert all(p.exists() for p in paths)
            assert set(completed) == {"agent", "market"}
            assert not report._pending
        assert report._pool is None and ReportSession.current(repository=repo) is None
        # Mock repository and live objects cannot be sent even when unpicklable.
        assert repo.get_eod_prices.call_count == len(market_ids)
        assert _pngs(dest) == _pngs(old)
        rows = {r["stage"]: r["calls"] for r in timing.rows()}
        assert rows["finalization.agent_reports.worker.render"] == 1
        assert rows["finalization.market_reports.worker.render"] == 2
        assert rows["finalization.plots.worker.render"] == 1
    assert pickle.loads(pickle.dumps(fx.snapshot())).get_rate(
        day=0, base="USD", quote="PLN"
    ) == Decimal("3.9")


def test_worker_failure_is_propagated_and_scope_cleared(tmp_path) -> None:
    repo = Mock()
    timings = PhaseTimings(enabled=True)
    timings.begin_day(-1)
    report = ReportSession(repository=repo, agent_ids=(), timings=timings, workers=2)
    with pytest.raises(KeyError), report:
        report.submit(
            task=SessionCandleReport(
                prices=pd.DataFrame({"wrong": [1]}),
                output_file=str(tmp_path / "bad.png"),
                title="Invalid",
            ),
            prefix="finalization.market_reports",
        )
        report.drain()
    assert not (tmp_path / "bad.png").exists()
    assert report._pool is None and not report._pending
    assert ReportSession.current(repository=repo) is None


@pytest.mark.parametrize("value", ["0", "-1", "x", "1.5"])
def test_report_worker_setting_rejects_invalid_values(monkeypatch, value) -> None:
    monkeypatch.setenv("DAEDALUS_REPORT_WORKERS", value)
    with pytest.raises(ValueError, match="DAEDALUS_REPORT_WORKERS"):
        ReportSession.configured_workers()


def test_auto_report_workers_are_bounded_and_ensemble_safe(monkeypatch) -> None:
    monkeypatch.setattr("marketsim.plot.report_session.os.cpu_count", lambda: 16)
    monkeypatch.setenv("DAEDALUS_REPORT_WORKERS", "auto")
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "auto")
    monkeypatch.setenv("DAEDALUS_MARKET_BACKEND", "auto")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "8")
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "6")
    monkeypatch.delenv("DAEDALUS_ENSEMBLE_WORKER", raising=False)
    assert ReportSession.configured_workers() == 4
    monkeypatch.setenv("DAEDALUS_ENSEMBLE_WORKER", "1")
    assert ReportSession.configured_workers() == 1
    monkeypatch.setenv("DAEDALUS_REPORT_WORKERS", "3")
    assert ReportSession.configured_workers() == 3
