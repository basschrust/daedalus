"""No chart should be produced for an asset with zero simulated executions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from marketsim.market.instruments.security import Security
from marketsim.plot.execution_volumes import plot_execution_volumes_by_asset


def test_zero_simulated_volume_skips_candle_generation(tmp_path, monkeypatch):
    import marketsim.market.instruments.security as security_module

    draw = Mock()
    monkeypatch.setattr(security_module, "plot_combined_candles", draw)
    asset = SimpleNamespace(
        name="UNTRADED_OPTION",
        last_traded_price=42,
        logger=Mock(),
        instrument_class="option",
        asset_id=15,
        repository=SimpleNamespace(
            get_eod_prices=lambda **_: pd.DataFrame(
                [{"day": 0, "open": 8, "high": 8, "low": 8, "close": 8, "volume": 0}]
            )
        ),
        output_dir=tmp_path,
    )
    Security.show_summary(asset)
    draw.assert_not_called()
    assert not list(tmp_path.rglob("*.png"))


def test_execution_plots_ignore_zero_volume_but_keep_traded_asset(tmp_path):
    rows = pd.DataFrame(
        [
            dict(asset_id=1, agent_group="MM", order_side=1, executed_mode="waited", volume=0),
            dict(asset_id=2, agent_group="MM", order_side=1, executed_mode="waited", volume=2),
        ]
    )
    paths = plot_execution_volumes_by_asset(
        rows,
        output_dir=tmp_path,
        include_asset_ids=[1, 2, 3],
    )
    assert len(paths) == 1
    assert "market_2_" in paths[0].name
