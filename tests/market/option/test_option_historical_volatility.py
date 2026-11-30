"""Option pricing uses trailing underlying sigma, not constant 15.7% by default."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from marketsim.market.instruments.option import Option
from marketsim.market.valuation_libs.historical_volatility import annualized_historical_volatility


def _closes(count: int = 80) -> pd.Series:
    # Deterministic nonzero volatility, avoiding live external data.
    dates = pd.bdate_range("2026-01-05", periods=count)
    changes = np.array([0.012 if i % 2 else -0.009 for i in range(count)])
    return pd.Series(100 * np.exp(np.cumsum(changes)), index=dates)


def _option(closes: pd.Series) -> Option:
    option = object.__new__(Option)
    option.underlying = SimpleNamespace(
        asset_id=5,
        instrument_class="index",
        historical_ohlcv=pd.DataFrame({"close": closes}),
    )
    option.volatility_source = "historical"
    option.volatility_fallback = 0.157
    option.volatility_lookback_sessions = 60
    option.volatility_min_returns = 20
    option.simulation_dates = list(pd.bdate_range(closes.index[-1] + pd.offsets.BDay(), periods=4))
    option.repository = Mock()
    option.repository.get_eod_index_values.return_value = pd.DataFrame()
    return option


def test_annualization_matches_sample_std_of_log_returns() -> None:
    closes = _closes()
    expected = float(np.diff(np.log(closes.to_numpy()[-61:])).std(ddof=1) * np.sqrt(248))
    assert annualized_historical_volatility(closes=closes) == pytest.approx(expected)


def test_option_uses_underlying_history_not_option_trade_history() -> None:
    option = _option(_closes())
    estimate = option._historical_volatility(as_of_day=0)
    assert estimate != pytest.approx(0.157)
    assert estimate == pytest.approx(annualized_historical_volatility(closes=_closes()))
    option.repository.get_eod_index_values.assert_not_called()


def test_only_completed_simulated_sessions_are_used() -> None:
    closes = _closes()
    option = _option(closes)
    previous = option._historical_volatility(as_of_day=0)
    option.repository.get_eod_index_values.return_value = pd.DataFrame(
        {"day": [0, 1, 2], "close": [float(closes.iloc[-1]) * 1.15, 2.0, 100000.0]}
    )
    recalibrated = option._historical_volatility(as_of_day=1)
    assert recalibrated != pytest.approx(previous)
    expected = annualized_historical_volatility(
        closes=pd.concat(
            [closes, pd.Series([float(closes.iloc[-1]) * 1.15], index=[option.simulation_dates[0]])]
        )
    )
    assert recalibrated == pytest.approx(expected)


def test_fallback_on_insufficient_or_flat_history() -> None:
    option = _option(_closes(12))
    assert option._historical_volatility(as_of_day=0) == 0.157
    option = _option(pd.Series([100.0] * 80, index=_closes().index))
    assert option._historical_volatility(as_of_day=0) == 0.157


def test_fixed_source_remains_explicitly_supported() -> None:
    option = _option(_closes())
    option.volatility_source = "fixed"
    option.volatility_fallback = 0.31
    assert option._historical_volatility(as_of_day=3) == 0.31
    option.repository.get_eod_index_values.assert_not_called()


def test_historical_sigma_has_no_lookahead() -> None:
    series = _closes(90)
    cut = series.index[70]
    first = annualized_historical_volatility(closes=series.loc[:cut])
    modified = series.copy()
    modified.iloc[71:] = modified.iloc[71:] * 10
    second = annualized_historical_volatility(closes=modified.loc[:cut])
    assert first == second
