from __future__ import annotations

from pathlib import Path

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
    return pd.DataFrame(
        {
            "time_step": [0, 1, 2],
            "portfolio_value": [1000, 1015, 1025],
        }
    )


def test_simple_agent_uses_single_plot(tmp_path: Path) -> None:
    position_history = pd.DataFrame(
        {
            "time_step": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "asset_id": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "position": [0, 2, 2, 0, 0, -1, 1, 1, 0],
        }
    )
    labels = {1: "PKN.WA", 2: "FW20Z2620", 3: "OW20X262000C"}
    output = tmp_path / "agent_small.png"

    plot_agent_history_multicurrency(
        position_history=position_history,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Small agent",
        labels_map=labels,
        time_label="Simulation day",
    )

    assert output.exists()
    assert not (tmp_path / "agent_small_stocks.png").exists()
    assert not (tmp_path / "agent_small_futures.png").exists()
    assert not (tmp_path / "agent_small_options.png").exists()


def test_complex_agent_creates_overview_and_grouped_plots(tmp_path: Path) -> None:
    rows: list[dict] = []
    labels: dict[int, str] = {}

    # 10 active stocks
    for asset_id in range(1, 11):
        labels[asset_id] = f"STK{asset_id}.WA"
        for day in range(3):
            rows.append({"time_step": day, "asset_id": asset_id, "position": asset_id - 1 + day})

    # 2 futures
    for asset_id, name in [(101, "FW20Z2620"), (102, "FW20H2720")]:
        labels[asset_id] = name
        for day, position in enumerate([0, 1, -1]):
            rows.append({"time_step": day, "asset_id": asset_id, "position": position})

    # 3 options
    for asset_id, name in [
        (201, "OW20X262000C"),
        (202, "OW20X262000P"),
        (203, "OW20X262200C"),
    ]:
        labels[asset_id] = name
        for day, position in enumerate([0, 1, 0]):
            rows.append({"time_step": day, "asset_id": asset_id, "position": position})

    output = tmp_path / "agent_big.png"
    plot_agent_history_multicurrency(
        position_history=pd.DataFrame(rows),
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Big agent",
        labels_map=labels,
        time_label="Simulation day",
    )

    assert output.exists()
    assert (tmp_path / "agent_big_stocks.png").exists()
    assert (tmp_path / "agent_big_futures.png").exists()
    assert (tmp_path / "agent_big_options.png").exists()


def test_inactive_assets_do_not_trigger_complex_layout(tmp_path: Path) -> None:
    position_history = pd.DataFrame(
        {
            "time_step": [0, 1, 2] * 10,
            "asset_id": [i for i in range(1, 11) for _ in range(3)],
            "position": [0] * 24 + [0, 1, 1, 0, 0, 0],
        }
    )
    labels = {i: f"STK{i}.WA" for i in range(1, 11)}
    output = tmp_path / "inactive.png"

    plot_agent_history_multicurrency(
        position_history=position_history,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Mostly inactive",
        labels_map=labels,
        time_label="Simulation day",
    )

    assert output.exists()
    assert not (tmp_path / "inactive_stocks.png").exists()
