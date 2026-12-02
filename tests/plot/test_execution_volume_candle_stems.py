"""Execution-volume filenames share the canonical candlestick stem."""

from pathlib import Path

import pandas as pd
import pytest

from marketsim.plot.execution_volumes import plot_execution_volumes_by_asset


def test_option_execution_uses_provided_canonical_stem(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        [(42, "option_market_makers", 1, "waited", 2)],
        columns=["asset_id", "agent_group", "order_side", "executed_mode", "volume"],
    )
    stem = "0042_option_WIG20_CALL_4700_18D"
    paths = plot_execution_volumes_by_asset(
        rows,
        output_dir=tmp_path,
        labels_map={42: "WIG20 CALL 4700"},
        filename_stems={42: stem},
    )
    assert len(paths) == 1
    assert paths[0].name == f"{stem}_execution_volumes.png"
    assert paths[0].is_file()


def test_invalid_candle_stem_rejected(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        [(42, "noise_wide", -1, "arrived", 2)],
        columns=["asset_id", "agent_group", "order_side", "executed_mode", "volume"],
    )
    with pytest.raises(ValueError, match="Invalid candle plot stem"):
        plot_execution_volumes_by_asset(
            rows, output_dir=tmp_path, filename_stems={42: "../../escape"}
        )
