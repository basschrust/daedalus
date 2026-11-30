"""Volatility snapshots and VaR/Greeks comparison are recorded without averaging."""

from datetime import date
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from marketsim.database.risk.volatility_reporting import (
    load_volatility_history,
    record_option_pricing_volatility,
)
from marketsim.plot.volatility_report import write_volatility_report


def _pricing(*, repository, day: int, asset_id: int, sigma: float, session: date) -> None:
    record_option_pricing_volatility(
        repository=repository,
        day=day,
        asset_id=asset_id,
        underlying_id=2,
        underlying_symbol="WIG20",
        as_of_date=session,
        source="historical",
        status="historical",
        lookback_sessions=60,
        min_returns=20,
        annualization_days=248,
        annual_sigma=sigma,
    )


def test_pricing_volatility_is_persisted_idempotently(tmp_path) -> None:
    path = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(path)) as db:
        repo = SimpleNamespace(connection=db)
        for asset in (10, 11):
            _pricing(repository=repo, day=0, asset_id=asset, sigma=0.16, session=date(2026, 11, 27))
        # Repeated start of day must not duplicate or silently alter the mark.
        _pricing(repository=repo, day=0, asset_id=10, sigma=0.16, session=date(2026, 11, 27))
        assert db.execute("SELECT COUNT(*) FROM eod_option_pricing_volatility").fetchone()[0] == 2
        with pytest.raises(ValueError, match="Conflicting pricing volatility"):
            _pricing(repository=repo, day=0, asset_id=10, sigma=0.22, session=date(2026, 11, 27))


def test_risk_report_shows_market_var_and_greek_volatilities(tmp_path) -> None:
    path = tmp_path / "daedalus.duckdb"
    repo = None
    with duckdb.connect(str(path)) as db:
        repo = SimpleNamespace(connection=db)
        for asset in (10, 11):
            _pricing(repository=repo, day=0, asset_id=asset, sigma=0.16, session=date(2026, 11, 27))
            _pricing(repository=repo, day=1, asset_id=asset, sigma=0.17, session=date(2026, 11, 30))
        db.execute(
            "CREATE TABLE risk_calibration_history (day INT, calibration_id VARCHAR, as_of_date DATE, first_session DATE, observations INT, lookback_sessions INT, source VARCHAR)"
        )
        db.execute(
            "CREATE TABLE risk_l2_instrument_statistics (calibration_id VARCHAR, symbol VARCHAR, mean_daily_return DOUBLE, daily_sigma DOUBLE)"
        )
        db.execute(
            "CREATE TABLE risk_greeks_volatilities (calibration_id VARCHAR, symbol VARCHAR, annual_sigma DOUBLE)"
        )
        db.execute(
            "INSERT INTO risk_calibration_history VALUES (0,'C0','2026-11-27','2026-01-01',249,250,'SIMULATED'), (1,'C1','2026-11-30','2026-01-01',249,250,'SIMULATED')"
        )
        db.execute(
            "INSERT INTO risk_l2_instrument_statistics VALUES ('C0','WIG20',0,0.010), ('C1','WIG20',0,0.012)"
        )
        db.execute(
            "INSERT INTO risk_greeks_volatilities VALUES ('C0','WIG20',0.15874507866),('C1','WIG20',0.19049409440)"
        )
    report = load_volatility_history(db_path=path)
    assert set(report.method) == {"BS option pricing", "VaR calibration", "EoD Greeks input"}
    assert len(report) == 8  # two option series * 2 days + VaR + Greeks
    pricing = report.loc[report.method == "BS option pricing"]
    assert set(pricing.annualization_days) == {248}
    assert set(pricing.lookback_sessions) == {60}
    risk = report.loc[report.method == "VaR calibration"]
    assert set(risk.annualization_days) == {252}
    assert risk.annual_sigma.iloc[0] == pytest.approx(0.01 * 252**0.5)
    image = write_volatility_report(db_path=path, output_dir=tmp_path / "risk_report")
    assert image is not None and image.is_file()
    assert image.with_suffix(".csv").is_file()


def test_missing_pricing_snapshots_in_old_run_are_allowed(tmp_path) -> None:
    path = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute(
            "CREATE TABLE risk_calibration_history (day INT, calibration_id VARCHAR, as_of_date DATE, first_session DATE, observations INT, lookback_sessions INT, source VARCHAR)"
        )
        db.execute(
            "CREATE TABLE risk_l2_instrument_statistics (calibration_id VARCHAR, symbol VARCHAR, mean_daily_return DOUBLE, daily_sigma DOUBLE)"
        )
        db.execute(
            "INSERT INTO risk_calibration_history VALUES (0,'C0','2026-11-27','2026-01-01',249,250,'SIMULATED')"
        )
        db.execute("INSERT INTO risk_l2_instrument_statistics VALUES ('C0','WIG20',0,0.010)")
    report = load_volatility_history(db_path=path)
    assert set(report.method) == {"VaR calibration"}
    assert write_volatility_report(db_path=path, output_dir=tmp_path / "risk_report")


def test_divergent_option_volatilities_are_not_averaged(tmp_path) -> None:
    path = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(path)) as db:
        repo = SimpleNamespace(connection=db)
        _pricing(repository=repo, day=0, asset_id=10, sigma=0.16, session=date(2026, 11, 27))
        _pricing(repository=repo, day=0, asset_id=11, sigma=0.24, session=date(2026, 11, 27))
    # Distinct option assumptions must have independent curves, not a 0.20 average.
    image = write_volatility_report(db_path=path, output_dir=tmp_path / "out")
    assert image is not None and image.is_file()
    data = pd.read_csv(tmp_path / "out" / "wig20_volatility_history.csv")
    assert set(data.annual_sigma) == {0.16, 0.24}
