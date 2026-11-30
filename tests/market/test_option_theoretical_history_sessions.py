"""Theoretical option values follow the index calendar, not sparse option trades."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from marketsim.market.instruments.option import Option
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut


@pytest.mark.parametrize("side,model", [("CALL", BSCall), ("PUT", BSPut)])
def test_theoretical_history_uses_all_underlying_sessions_without_option_trades(
    side, model
) -> None:
    dates = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"])
    underlying = pd.DataFrame(
        {"date": dates, "close": [4000, 4100, 4200, 4150, 4050]},
    )
    # One observed option session followed by four sessions with no option trades.
    sparse_options = pd.DataFrame({"date": dates[:1], "close": [15.0]})
    repo = Mock()
    repo.get_eod_prices.return_value = pd.DataFrame({"day": [0], "theoretical": [51.23]})
    option = SimpleNamespace(
        simulation_dates=pd.to_datetime(["2026-11-27", "2026-11-30"]),
        underlying=SimpleNamespace(historical_ohlcv=underlying),
        historical_ohlcv=sparse_options,
        option_side=side,
        strike=4100,
        r=0.01,
        volatility=0.20,
        expiration=25,
        asset_id=42,
        repository=repo,
    )
    result = Option.get_theoretical_history(option)
    assert result is not None
    assert list(result.index) == [*dates, pd.Timestamp("2026-11-27")]
    for i, dt in enumerate(dates):
        expected = float(
            model(
                S=float(underlying.loc[i, "close"]),
                K=4100.0,
                r=0.01,
                volatility=0.20,
                Time=(25 + len(dates) - i) / 248,
                d=0.0,
            )["price"]
        )
        assert result.loc[dt] == pytest.approx(expected)
    # The simulation's own recorded model mark is preserved, not re-estimated.
    assert result.loc[pd.Timestamp("2026-11-27")] == pytest.approx(51.23)
    repo.get_eod_prices.assert_called_once_with(asset_id=42)


def test_theoretical_history_exists_with_no_option_history_and_no_eod_trades() -> None:
    history = pd.DataFrame(
        {"close": [4000, 4010, 4020]},
        index=pd.to_datetime(["2026-11-23", "2026-11-24", "2026-11-26"]),
    )
    option = SimpleNamespace(
        simulation_dates=pd.to_datetime(["2026-11-27"]),
        underlying=SimpleNamespace(historical_ohlcv=history),
        historical_ohlcv=None,
        option_side="CALL",
        strike=4100,
        r=0.0,
        volatility=0.157,
        expiration=25,
        asset_id=17,
        repository=SimpleNamespace(get_eod_prices=lambda **kwargs: pd.DataFrame()),
    )
    result = Option.get_theoretical_history(option)
    assert result is not None
    assert result.index.equals(history.index)
    assert (result >= 0).all()


def test_theoretical_history_excludes_underlying_sessions_at_or_after_start() -> None:
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"]),
            "close": [4100, 9999, 9999],
        }
    )
    option = SimpleNamespace(
        simulation_dates=pd.to_datetime(["2026-11-27", "2026-11-30"]),
        underlying=SimpleNamespace(historical_ohlcv=history),
        historical_ohlcv=pd.DataFrame(),
        option_side="PUT",
        strike=4100,
        r=0.0,
        volatility=0.157,
        expiration=25,
        asset_id=18,
        repository=SimpleNamespace(get_eod_prices=lambda **kwargs: pd.DataFrame()),
    )
    result = Option.get_theoretical_history(option)
    assert result is not None
    assert list(result.index) == [pd.Timestamp("2026-11-26")]


def test_theoretical_history_rejects_duplicate_index_sessions() -> None:
    history = pd.DataFrame(
        {"date": pd.to_datetime(["2026-11-26", "2026-11-26"]), "close": [4100, 4200]}
    )
    option = SimpleNamespace(
        simulation_dates=pd.to_datetime(["2026-11-27"]),
        underlying=SimpleNamespace(historical_ohlcv=history),
        option_side="CALL",
        strike=4100,
        r=0.0,
        volatility=0.157,
        expiration=25,
        asset_id=18,
        repository=SimpleNamespace(get_eod_prices=lambda **kwargs: pd.DataFrame()),
    )
    with pytest.raises(ValueError, match="Duplicate underlying dates"):
        Option.get_theoretical_history(option)
