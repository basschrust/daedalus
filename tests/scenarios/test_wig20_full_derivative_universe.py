"""Full WIG20 contracts must not change when only the run horizon changes."""

from datetime import date

import pandas as pd

from marketsim.database.ikaros import ikaros_queries
from marketsim.scenarios import wig20, wig20_options

CUTOFF = date(2026, 11, 20)
SHORT = pd.bdate_range("2026-11-23", periods=5).date.tolist()
LONG = pd.bdate_range("2026-11-23", periods=35).date.tolist()


def _option_history():
    dates = pd.bdate_range(end="2026-11-20", periods=5)
    return pd.DataFrame(
        {
            "date": dates,
            "open": [14] * 5,
            "high": [16] * 5,
            "low": [13] * 5,
            "close": [15] * 5,
            "volume": [3] * 5,
        }
    )


def test_uncapped_options_identical_for_five_and_thirty_five_days(monkeypatch):
    contracts = pd.DataFrame(
        [
            dict(
                contract_id=1,
                symbol="CALL_NEAR",
                strike="4200",
                option_side="CALL",
                expiry_date=date(2026, 11, 25),
                multiplier=10,
            ),
            dict(
                contract_id=2,
                symbol="PUT_FAR",
                strike="4300",
                option_side="PUT",
                expiry_date=date(2027, 3, 19),
                multiplier=10,
            ),
            dict(
                contract_id=3,
                symbol="CALL_FAR",
                strike="4250",
                option_side="CALL",
                expiry_date=date(2027, 1, 15),
                multiplier=10,
            ),
        ]
    )
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_option_contracts", lambda *_: contracts)
    monkeypatch.setattr(wig20_options, "futures_history", lambda *_: _option_history())
    five = wig20_options.select_options(object(), CUTOFF, SHORT, 4225, count=None)
    thirty_five = wig20_options.select_options(object(), CUTOFF, LONG, 4225, count=None)
    assert len(five) == 3
    assert [option["symbol"] for option in five] == [option["symbol"] for option in thirty_five]
    assert set(option["symbol"] for option in five) == {"CALL_NEAR", "PUT_FAR", "CALL_FAR"}


def test_uncapped_futures_returns_all_registered_contracts(monkeypatch):
    contracts = pd.DataFrame(
        [
            {"contract_id": 1, "symbol": "FW20Z2620"},
            {"contract_id": 2, "symbol": "FW20H2720"},
            {"contract_id": 3, "symbol": "FW20M2720"},
            {"contract_id": 4, "symbol": "FW20U2720"},
        ]
    )
    monkeypatch.setattr(ikaros_queries, "fetch_wig20_futures_contracts", lambda *_: contracts)
    assert len(wig20.futures_contracts(object(), CUTOFF, count=None)) == 4
    assert len(wig20.futures_contracts(object(), CUTOFF, count=3)) == 3
