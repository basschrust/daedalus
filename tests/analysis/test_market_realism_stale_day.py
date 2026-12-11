"""Expired derivatives must not replay their last executions in realism reports."""

from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd

from marketsim.analysis.report import MarketRealismReport


def _candle(day: int, volume: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "day": day,
                "time_tick": 0,
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
                "volume": volume,
            }
        ]
    )


def test_expired_future_does_not_repeat_last_executions():
    market = SimpleNamespace(
        instrument_class="future",
        symbol="FW20Z2620",
        asset_id=7,
        traded_prices_df=_candle(0, 40),
    )
    simulator = SimpleNamespace(
        simulation_dates=[date(2026, 12, 8) + timedelta(days=i) for i in range(3)],
        markets={7: market},
    )
    report = MarketRealismReport()

    report.collect_day(simulator, 0)
    market.status = "expired"
    report.collect_day(simulator, 1)
    report.collect_day(simulator, 2)

    assert len(report.observations["FW20Z2620"]) == 1
    assert report.observations["FW20Z2620"][0]["volume"] == 40


def test_active_stock_collects_each_new_day():
    market = SimpleNamespace(
        instrument_class="stock",
        symbol="PKO.WA",
        asset_id=8,
        traded_prices_df=_candle(0, 30),
    )
    simulator = SimpleNamespace(
        simulation_dates=[date(2026, 12, 8), date(2026, 12, 9)],
        markets={8: market},
    )
    report = MarketRealismReport()

    report.collect_day(simulator, 0)
    market.traded_prices_df = _candle(1, 50)
    report.collect_day(simulator, 1)

    assert [row["volume"] for row in report.observations["PKO.WA"]] == [30, 50]
