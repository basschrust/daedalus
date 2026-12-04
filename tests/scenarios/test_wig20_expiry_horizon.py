"""Derivative expiries must not be truncated to the original simulation horizon."""

from datetime import date

import pandas as pd
import pytest
import yaml

from marketsim.market.historical_prices import load_simulation_dates
from marketsim.scenarios import wig20

HOLIDAYS = ["2026-12-24", "2026-12-25", "2026-12-31", "2027-01-01"]


def _calendar(days: int):
    return load_simulation_dates(
        {
            "start_date": "2026-12-21",
            "days": days,
            "non_trading_dates": HOLIDAYS,
        }
    )


@pytest.mark.parametrize(
    "expiry",
    [
        date(2026, 12, 21),
        date(2026, 12, 23),
        date(2026, 12, 28),
        date(2027, 1, 15),
        date(2027, 3, 19),
    ],
)
def test_expiration_independent_of_initial_horizon(expiry):
    first_five = wig20.futures_expiration_day(expiry, _calendar(5), non_trading_dates=HOLIDAYS)
    first_eighty = wig20.futures_expiration_day(expiry, _calendar(80), non_trading_dates=HOLIDAYS)
    assert first_five == first_eighty


def test_first_session_after_closed_holidays_and_weekend():
    # Dec 21, 22, 23, 28, 29 are first five simulated sessions.
    # The expiry on Dec 30 is day index 5; Jan 4 is day index 6.
    assert (
        wig20.futures_expiration_day(date(2026, 12, 30), _calendar(5), non_trading_dates=HOLIDAYS)
        == 5
    )
    assert (
        wig20.futures_expiration_day(date(2027, 1, 4), _calendar(5), non_trading_dates=HOLIDAYS)
        == 6
    )


def test_invalid_calendar_rejected():
    with pytest.raises(ValueError, match="simulation_dates required"):
        wig20.futures_expiration_day(date(2027, 3, 19), [])
    with pytest.raises(ValueError, match="strictly increasing"):
        wig20.futures_expiration_day(date(2027, 3, 19), [date(2026, 12, 22), date(2026, 12, 21)])


def test_future_market_stores_actual_expiry_beyond_horizon():
    members = pd.DataFrame({"symbol": ["ALE.WA"], "weight": [1.0]})
    history = {"ALE.WA": pd.DataFrame({"close": [100.0]})}
    contracts = pd.DataFrame(
        [{"symbol": "FW20H2720", "expiry_date": date(2027, 3, 19), "multiplier": 20}]
    )
    markets = wig20.build_markets(
        members,
        history,
        3000,
        contracts=contracts,
        simulation_dates=_calendar(5),
        non_trading_dates=HOLIDAYS,
    )
    assert markets["fw20h2720"]["expiration"] == wig20.futures_expiration_day(
        date(2027, 3, 19), _calendar(80), non_trading_dates=HOLIDAYS
    )
    assert markets["fw20h2720"]["expiration"] > 5


def test_preparer_writes_real_indices_for_futures_and_options(monkeypatch, tmp_path):
    """The actual YAML serialization path must use the same extrapolation."""
    cutoff = date(2026, 12, 18)
    symbols = [f"S{i}.WA" for i in range(20)]
    members = pd.DataFrame({"symbol": symbols, "weight": [0.05] * 20})
    dates = pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-18"])
    history_frame = pd.DataFrame(
        {
            "date": dates,
            "open": [100.0] * 3,
            "high": [100.0] * 3,
            "low": [100.0] * 3,
            "close": [100.0] * 3,
            "volume": [20] * 3,
        }
    )
    contract = pd.DataFrame(
        [
            {
                "symbol": "FW20H2720",
                "expiry_date": date(2027, 3, 19),
                "contract_id": 9,
                "multiplier": 20,
            }
        ]
    )
    option = {
        "symbol": "OW20H274000",
        "expiry_date": date(2027, 3, 19),
        "strike": 4000,
        "side": "CALL",
        "multiplier": 10,
        "history": history_frame,
    }
    monkeypatch.setattr(
        wig20,
        "resolve",
        lambda *a, **k: (cutoff, members, {symbol: history_frame for symbol in symbols}, 4000),
    )
    monkeypatch.setattr(wig20, "index_history", lambda *a, **k: history_frame.set_index("date"))
    monkeypatch.setattr(wig20, "futures_contracts", lambda *a, **k: contract)
    monkeypatch.setattr(wig20, "futures_history", lambda *a, **k: history_frame.copy())
    monkeypatch.setattr(wig20, "select_options", lambda *a, **k: [option])

    generated = {}
    for days in (5, 40):
        config = {
            "days": days,
            "lookback_sessions": 3,
            "futures_count": 1,
            "options_count": 1,
            "non_trading_dates": HOLIDAYS,
        }
        path, _, _ = wig20.prepare(None, config, tmp_path / str(days))
        generated[days] = yaml.safe_load(path.read_text(encoding="utf-8"))

    for market in ("fw20h2720", "ow20h274000"):

        def expiration(config):
            record = config["markets"][market]
            return (
                record["expiration"]
                if market.startswith("fw")
                else record["derivatives_config"]["expiration"]
            )

        assert expiration(generated[5]) == expiration(generated[40])
        assert expiration(generated[5]) > 5
