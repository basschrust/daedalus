"""Volatility introduction must preserve legacy Option pricing/plot fixtures."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut


def test_opening_mark_on_partially_initialized_option_does_not_require_policy():
    option = object.__new__(Option)
    option.status = "active"
    option.current_day = 3
    option.eod_status = "closed"
    option.last_traded_price = Price(30)
    option.logger = MagicMock()
    with (
        patch.object(Security, "sod", lambda instance: setattr(instance, "eod_status", "open")),
        patch.object(Option, "get_theoretical_price", return_value=Price(6.75)),
    ):
        option.sod()
    assert option.last_traded_price == Price(6.75)
    assert option.traded_prices[0]["open"] == Price(6.75)


@pytest.mark.parametrize("side,model", [("CALL", BSCall), ("PUT", BSPut)])
def test_legacy_theoretical_history_uses_explicit_volatility_without_new_fields(side, model):
    dates = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-24"])
    option = SimpleNamespace(
        simulation_dates=pd.to_datetime(["2026-11-25"]),
        underlying=SimpleNamespace(
            historical_ohlcv=pd.DataFrame({"date": dates, "close": [4000, 4100, 4050]})
        ),
        historical_ohlcv=None,
        option_side=side,
        strike=4100,
        r=0.01,
        volatility=0.20,
        expiration=25,
        asset_id=42,
        repository=SimpleNamespace(get_eod_prices=lambda **kwargs: pd.DataFrame()),
    )
    series = Option.get_theoretical_history(option)
    assert list(series.index) == list(dates)
    expected = model(
        S=4000.0,
        K=4100.0,
        r=0.01,
        volatility=0.20,
        Time=(25 + len(dates)) / 248,
        d=0.0,
    )["price"]
    assert series.iloc[0] == pytest.approx(float(expected))


def test_no_underlying_history_from_mock_does_not_compare_range_index_to_timestamp():
    option = object.__new__(Option)
    option.underlying = MagicMock()
    option.underlying.historical_ohlcv = MagicMock()
    option.volatility_source = "historical"
    option.volatility_fallback = 0.157
    option.volatility_lookback_sessions = 60
    option.volatility_min_returns = 20
    assert option._historical_volatility(
        as_of_day=0, simulation_dates=[pd.Timestamp("2026-01-05")]
    ) == pytest.approx(0.157)
