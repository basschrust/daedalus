from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from marketsim.plot.agent_portfolio_report import plot_agent_history_multicurrency


def _cash_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_step": [0, 1, 2, 0, 1, 2],
            "currency": ["PLN", "PLN", "PLN", "USD", "USD", "USD"],
            "cash": [1000, 950, 980, 0, 10, 10],
        }
    )


def _value_history() -> pd.DataFrame:
    return pd.DataFrame({"time_step": [0, 1, 2], "portfolio_value": [1000, 1015, 1025]})


def _market(price_history, multiplier=1.0):
    return SimpleNamespace(price_history=price_history, multiplier=multiplier)


def test_simple_agent_uses_single_plot(tmp_path: Path) -> None:
    position_history = pd.DataFrame(
        {
            "time_step": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "asset_id": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "position": [0, 2, 2, 0, 0, -1, 1, 1, 0],
        }
    )
    labels = {1: "PKN.WA", 2: "FW20Z2620", 3: "OW20X262000C"}
    markets = {
        1: _market({0: 10, 1: 11, 2: 12}),
        2: _market({0: 100, 1: 101, 2: 99}, multiplier=20),
        3: _market({0: 4, 1: 5, 2: 4.5}),
    }
    output = tmp_path / "agent_small.png"

    plot_agent_history_multicurrency(
        position_history=position_history,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Small agent",
        labels_map=labels,
        time_label="Simulation day",
        markets_map=markets,
        calendar_dates=["2026-01-30", "2026-02-02", "2026-02-03"],
    )

    assert output.exists()
    assert not (tmp_path / "agent_small_overview.png").exists()
    assert not (tmp_path / "agent_small_stocks.png").exists()
    assert not (tmp_path / "agent_small_futures.png").exists()
    assert not (tmp_path / "agent_small_options.png").exists()


def test_complex_agent_creates_explicit_overview_and_skips_empty_derivative_files(
    tmp_path: Path,
) -> None:
    rows: list[dict] = []
    labels: dict[int, str] = {}
    markets: dict[int, object] = {}

    for asset_id in range(1, 11):
        labels[asset_id] = f"STK{asset_id}.WA"
        markets[asset_id] = _market({0: asset_id * 10, 1: asset_id * 11, 2: asset_id * 9})
        for day in range(3):
            rows.append({"time_step": day, "asset_id": asset_id, "position": asset_id - 1 + day})

    output = tmp_path / "agent_big.png"
    plot_agent_history_multicurrency(
        position_history=pd.DataFrame(rows),
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Big agent",
        labels_map=labels,
        time_label="Simulation day",
        markets_map=markets,
        calendar_dates=["2026-01-30", "2026-02-02", "2026-02-03"],
    )

    assert not output.exists()
    assert (tmp_path / "agent_big_overview.png").exists()
    assert (tmp_path / "agent_big_stocks.png").exists()
    assert not (tmp_path / "agent_big_futures.png").exists()
    assert not (tmp_path / "agent_big_options.png").exists()


def test_complex_agent_creates_derivative_plots_only_when_positions_exist(tmp_path: Path) -> None:
    rows: list[dict] = []
    labels: dict[int, str] = {}
    markets: dict[int, object] = {}

    for asset_id in range(1, 9):
        labels[asset_id] = f"STK{asset_id}.WA"
        markets[asset_id] = _market({0: 20, 1: 21, 2: 19})
        for day in range(3):
            rows.append({"time_step": day, "asset_id": asset_id, "position": day + 1})

    labels[101] = "FW20Z2620"
    markets[101] = _market({0: 100, 1: 102, 2: 101}, multiplier=20)
    for day, position in enumerate([0, 1, 1]):
        rows.append({"time_step": day, "asset_id": 101, "position": position})

    labels[201] = "OW20X262000C"
    markets[201] = _market({0: 5, 1: 4.5, 2: 6})
    for day, position in enumerate([0, 1, 0]):
        rows.append({"time_step": day, "asset_id": 201, "position": position})

    output = tmp_path / "agent_full.png"
    plot_agent_history_multicurrency(
        position_history=pd.DataFrame(rows),
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Full agent",
        labels_map=labels,
        time_label="Simulation day",
        markets_map=markets,
        calendar_dates=["2026-01-30", "2026-02-02", "2026-02-03"],
    )

    assert (tmp_path / "agent_full_overview.png").exists()
    assert (tmp_path / "agent_full_stocks.png").exists()
    assert (tmp_path / "agent_full_futures.png").exists()
    assert (tmp_path / "agent_full_options.png").exists()
