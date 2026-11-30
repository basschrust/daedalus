"""Coverage diagnostics do not remove thinly traded derivative series."""

from datetime import date

import pandas as pd
import pytest

from marketsim.database.ikaros import ikaros_queries
from marketsim.scenarios import wig20_options

CUTOFF = date(2026, 11, 26)
DATES = [date(2026, 11, 27), date(2026, 11, 30)]


def _contracts():
    return pd.DataFrame(
        [
            dict(
                contract_id=1,
                symbol="CALL_LIQ",
                strike="4000",
                option_side="CALL",
                expiry_date=date(2027, 3, 1),
                multiplier=10,
            ),
            dict(
                contract_id=2,
                symbol="CALL_THIN",
                strike="4050",
                option_side="CALL",
                expiry_date=date(2027, 3, 1),
                multiplier=10,
            ),
            dict(
                contract_id=3,
                symbol="PUT_EMPTY",
                strike="3990",
                option_side="PUT",
                expiry_date=date(2027, 3, 1),
                multiplier=10,
            ),
            dict(
                contract_id=4,
                symbol="PUT_LIQ",
                strike="3990",
                option_side="PUT",
                expiry_date=date(2027, 3, 1),
                multiplier=10,
            ),
        ]
    )


def _futures():
    return pd.DataFrame(
        [
            dict(contract_id=90, symbol="FW20Z2620", expiry_date=date(2026, 12, 18)),
            dict(contract_id=91, symbol="FW20H2720", expiry_date=date(2027, 3, 18)),
        ]
    )


def _price_history(n):
    dates = pd.bdate_range(end="2026-11-26", periods=n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": [10] * n,
            "high": [12] * n,
            "low": [9] * n,
            "close": [11] * n,
            "volume": [4] * n,
        }
    )


class FakeConn:
    def cursor(self):
        return object()


def test_coverage_csv_contains_missing_and_selected_series(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_futures_contracts", lambda *_: _futures())
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_option_contracts", lambda *_: _contracts())

    def history(_conn, contract_id, _cutoff, _lookback):
        n = {1: 5, 2: 2, 3: 0, 4: 5, 90: 7, 91: 6}[contract_id]
        if not n:
            raise ValueError(f"No historical prices for futures contract {contract_id}")
        return _price_history(n)

    monkeypatch.setattr(wig20_options, "futures_history", history)
    with wig20_options.derivative_coverage_destination(
        tmp_path / "run_20261130" / "wig20_derivative_coverage.csv"
    ):
        options = wig20_options.select_options(FakeConn(), CUTOFF, DATES, 4000, count=2)
    assert {row["symbol"] for row in options} == {"CALL_LIQ", "PUT_LIQ"}
    csv = pd.read_csv(tmp_path / "run_20261130" / "wig20_derivative_coverage.csv")
    assert len(csv) == 6
    assert csv.set_index("symbol").loc["CALL_THIN", "status"] == "insufficient_history"
    assert csv.set_index("symbol").loc["PUT_EMPTY", "status"] == "missing_prices"
    assert csv.set_index("symbol").loc["PUT_LIQ", "selected"]
    stdout = capsys.readouterr().out
    assert "Skipping option" not in stdout
    assert "CALL" in stdout and "PUT" in stdout and "FUTURE" in stdout
    assert "Detailed coverage" in stdout


def test_no_options_still_emits_inventory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_wig20_futures_contracts",
        lambda *_: pd.DataFrame(columns=["contract_id"]),
    )
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_wig20_option_contracts",
        lambda *_: pd.DataFrame(columns=["contract_id"]),
    )
    with wig20_options.derivative_coverage_destination(
        tmp_path / "run_20261130" / "wig20_derivative_coverage.csv"
    ):
        with pytest.raises(ValueError, match="no WIG20 option contracts"):
            wig20_options.select_options(FakeConn(), CUTOFF, DATES, 4000, count=2)
    assert (tmp_path / "run_20261130" / "wig20_derivative_coverage.csv").is_file()
    assert "Detailed coverage" in capsys.readouterr().out


def test_zero_options_keeps_old_fast_path(monkeypatch):
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_wig20_option_contracts",
        lambda *_: pytest.fail("must not query options when disabled"),
    )
    assert wig20_options.select_options(object(), CUTOFF, DATES, 4000, count=0) == []


def test_no_generic_file_when_no_run_destination(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_futures_contracts", lambda *_: _futures())
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_option_contracts", lambda *_: _contracts())
    monkeypatch.setattr(
        wig20_options,
        "futures_history",
        lambda _conn, contract_id, _cutoff, _lookback: (
            _price_history(5) if contract_id != 3 else _price_history(2)
        ),
    )
    wig20_options.select_options(FakeConn(), CUTOFF, DATES, 4000, count=2)
    assert not list(tmp_path.rglob("wig20_derivative_coverage.csv"))
    assert "Detailed coverage:" not in capsys.readouterr().out


def test_scoped_report_destination_resets_between_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_futures_contracts", lambda *_: _futures())
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_option_contracts", lambda *_: _contracts())
    monkeypatch.setattr(wig20_options, "futures_history", lambda *_: _price_history(5))
    report1 = tmp_path / "run_one" / "wig20_derivative_coverage.csv"
    with wig20_options.derivative_coverage_destination(report1):
        wig20_options.select_options(FakeConn(), CUTOFF, DATES, 4000, count=2)
    assert report1.is_file()
    wig20_options.select_options(FakeConn(), CUTOFF, DATES, 4000, count=2)
    assert not (tmp_path / "wig20_derivative_coverage.csv").exists()
    assert not (tmp_path / "run_two").exists()
