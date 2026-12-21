from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from marketsim.plot.agent_portfolio_report import plot_agent_history_multicurrency
from marketsim.utils.phase_timings import PhaseTimings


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


def test_held_stock_mark_to_market_changes_with_daily_close() -> None:
    """The bug in Momentum_113: a constant holding must not draw a flat line."""
    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({1: [200, 200, 200, 200]}, index=[0, 1, 2, 3])
    prices = pd.DataFrame(
        {
            "day": [0, 1, 2, 3],
            "close": [100.0, 105.0, 97.0, 101.0],
        }
    )
    repository = SimpleNamespace(get_eod_prices=lambda *, asset_id: prices)
    market = SimpleNamespace(
        asset_id=1,
        instrument_class="stock",
        multiplier=1,
        repository=repository,
        last_traded_price=999999,  # Must NEVER be used for earlier dates.
        traded_prices={0: {"close": 999999}},
    )
    values, used = _value_matrix(frame, {1: market})
    assert used is True
    assert values[1].tolist() == [20000, 21000, 19400, 20200]


def test_option_notional_uses_contract_multiplier() -> None:
    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({9: [1, 1, -2]}, index=[0, 1, 2])
    prices = pd.DataFrame({"day": [0, 1, 2], "close": [10, 8, 11]})
    repository = SimpleNamespace(get_eod_prices=lambda *, asset_id: prices)
    market = SimpleNamespace(
        asset_id=9,
        instrument_class="option",
        multiplier=10,
        repository=repository,
    )
    values, _ = _value_matrix(frame, {9: market})
    assert values[9].tolist() == [100, 80, -220]


def test_missing_eod_close_fails_instead_of_using_end_price() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({1: [10, 10, 10]}, index=[0, 1, 2])
    prices = pd.DataFrame({"day": [0, 2], "close": [10, 12]})
    market = SimpleNamespace(
        asset_id=1,
        multiplier=1,
        repository=SimpleNamespace(get_eod_prices=lambda *, asset_id: prices),
        last_traded_price=12,
    )
    with pytest.raises(ValueError, match="simulation day 1"):
        _value_matrix(frame, {1: market})


def test_zero_position_does_not_require_daily_price() -> None:
    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({1: [0, 10, 0]}, index=[0, 1, 2])
    prices = pd.DataFrame({"day": [1], "close": [50]})
    market = SimpleNamespace(
        asset_id=1,
        multiplier=1,
        repository=SimpleNamespace(get_eod_prices=lambda *, asset_id: prices),
    )
    values, _ = _value_matrix(frame, {1: market})
    assert values[1].tolist() == [0, 500, 0]


def test_no_repository_or_daily_marks_never_uses_last_price() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({7: [0, 5, 5]}, index=[0, 1, 2])
    market = SimpleNamespace(asset_id=7, last_traded_price=140, multiplier=1)
    with pytest.raises(ValueError, match="missing simulated EOD closes"):
        _value_matrix(frame, {7: market})


def test_zero_option_premium_is_valid_and_not_missing() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({37: [2, 2, -1]}, index=[27, 28, 29])
    eod = pd.DataFrame({"day": [27, 28, 29], "close": [0.05, 0.0, 0.07]})
    market = SimpleNamespace(
        asset_id=37,
        short_name="OW20X",
        instrument_class="option",
        multiplier=10,
        repository=SimpleNamespace(get_eod_prices=lambda *, asset_id: eod),
    )
    values, used = _value_matrix(frame, {37: market})
    assert used is True
    assert values[37].tolist() == pytest.approx([1, 0, -0.7])


def test_report_mode_missing_price_creates_gap_and_warns() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({37: [2, 2, 2]}, index=[27, 28, 29])
    eod = pd.DataFrame({"day": [27, 29], "close": [12.0, 15.0]})
    market = SimpleNamespace(
        asset_id=37,
        short_name="STK.WA",
        instrument_class="stock",
        repository=SimpleNamespace(get_eod_prices=lambda *, asset_id: eod),
    )
    with pytest.warns(RuntimeWarning, match=r"Asset 37.*day\(s\) 28"):
        values, _ = _value_matrix(frame, {37: market}, missing_policy="gap")
    assert values[37].iloc[0] == 24
    assert pd.isna(values[37].iloc[1])
    assert values[37].iloc[2] == 30


def test_report_mode_zero_stock_close_is_not_treated_as_zero_valuation() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({37: [4, 4]}, index=[27, 28])
    eod = pd.DataFrame({"day": [27, 28], "close": [10.0, 0.0]})
    market = SimpleNamespace(
        asset_id=37,
        short_name="PZU.WA",
        instrument_class="stock",
        repository=SimpleNamespace(get_eod_prices=lambda *, asset_id: eod),
    )
    with pytest.warns(RuntimeWarning, match="Asset 37"):
        values, _ = _value_matrix(frame, {37: market}, missing_policy="gap")
    assert values[37].iloc[0] == 40
    assert pd.isna(values[37].iloc[1])


def test_report_mode_no_history_is_gap_not_final_price() -> None:
    import pytest

    from marketsim.plot.agent_portfolio_report import _value_matrix

    frame = pd.DataFrame({37: [1, 1, 0]}, index=[27, 28, 29])
    market = SimpleNamespace(asset_id=37, instrument_class="option", last_traded_price=999)
    with pytest.warns(RuntimeWarning, match="Asset 37"):
        values, used = _value_matrix(frame, {37: market}, missing_policy="gap")
    assert used is False
    assert pd.isna(values[37].iloc[0])
    assert pd.isna(values[37].iloc[1])
    assert values[37].iloc[2] == 0


def test_report_missing_one_price_does_not_abort_all_plots(tmp_path: Path) -> None:
    import pytest

    rows = []
    markets = {}
    labels = {}
    for asset_id in range(1, 9):
        rows.extend({"time_step": day, "asset_id": asset_id, "position": 10} for day in range(3))
        labels[asset_id] = f"S{asset_id}.WA"
        eod = (
            pd.DataFrame({"day": [0, 2], "close": [10.0, 12.0]})
            if asset_id == 7
            else pd.DataFrame({"day": [0, 1, 2], "close": [10.0, 11.0, 12.0]})
        )
        markets[asset_id] = SimpleNamespace(
            asset_id=asset_id,
            short_name=labels[asset_id],
            instrument_class="stock",
            repository=SimpleNamespace(get_eod_prices=lambda *, asset_id, data=eod: data),
        )
    with pytest.warns(RuntimeWarning, match="Asset 7"):
        plot_agent_history_multicurrency(
            position_history=pd.DataFrame(rows),
            cash_history=_cash_history(),
            value_history=_value_history(),
            output_file=tmp_path / "agent_1.png",
            labels_map=labels,
            markets_map=markets,
        )
    assert (tmp_path / "agent_1_stocks.png").is_file()
    assert (tmp_path / "agent_1_overview.png").is_file()


def test_small_option_market_maker_gets_overview_and_option_details(tmp_path: Path) -> None:
    rows = []
    for asset_id, quantities in ((201, [0, 3, 3]), (202, [0, -2, -2])):
        rows.extend(
            {"time_step": day, "asset_id": asset_id, "position": qty}
            for day, qty in enumerate(quantities)
        )
    markets = {
        201: SimpleNamespace(
            asset_id=201, instrument_class="option", multiplier=10, price_history={0: 4, 1: 5, 2: 6}
        ),
        202: SimpleNamespace(
            asset_id=202, instrument_class="option", multiplier=10, price_history={0: 3, 1: 4, 2: 5}
        ),
    }
    output = tmp_path / "mm_101.png"
    output.write_text("obsolete old single-file summary")
    plot_agent_history_multicurrency(
        position_history=pd.DataFrame(rows),
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Option maker",
        labels_map={201: "OW20X262000C", 202: "OW20X262000P"},
        markets_map=markets,
        calendar_dates=["2026-01-30", "2026-02-02", "2026-02-03"],
        agent_type="OptionMMZOHAgent",
    )
    assert (tmp_path / "mm_101_overview.png").exists()
    assert (tmp_path / "mm_101_options.png").exists()
    assert not output.exists()
    assert not (tmp_path / "mm_101_stocks.png").exists()
    assert not (tmp_path / "mm_101_futures.png").exists()


def test_option_maker_aggregation_preserves_net_gross_and_missing_marks() -> None:
    from marketsim.plot.agent_portfolio_report import _sum_complete

    frame = pd.DataFrame({201: [100.0, 120.0, float("nan")], 202: [-80.0, -60.0, -40.0]})
    net = _sum_complete(frame)
    gross = _sum_complete(frame.abs())
    assert list(net.iloc[:2]) == [20.0, 60.0]
    assert list(gross.iloc[:2]) == [180.0, 180.0]
    assert pd.isna(net.iloc[2])
    assert pd.isna(gross.iloc[2])


def test_option_maker_with_no_open_eod_options_skips_options_detail(tmp_path: Path) -> None:
    positions = pd.DataFrame(
        {"time_step": [0, 1, 2], "asset_id": [201, 201, 201], "position": [0, 0, 0]}
    )
    output = tmp_path / "flat_mm.png"
    plot_agent_history_multicurrency(
        position_history=positions,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        labels_map={201: "OW20X262000C"},
        agent_type="OptionMMZOHAgent",
    )
    assert (tmp_path / "flat_mm_overview.png").exists()
    assert not (tmp_path / "flat_mm_options.png").exists()


def test_non_maker_with_small_option_positions_keeps_single_file(tmp_path: Path) -> None:
    positions = pd.DataFrame(
        {"time_step": [0, 1, 2], "asset_id": [201, 201, 201], "position": [1, 2, 1]}
    )
    output = tmp_path / "noise.png"
    plot_agent_history_multicurrency(
        position_history=positions,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        labels_map={201: "OW20X262000C"},
        markets_map={201: _market({0: 1.0, 1: 1.1, 2: 1.2})},
        agent_type="NoiseAgent",
    )
    assert output.exists()
    assert not (tmp_path / "noise_overview.png").exists()
    assert not (tmp_path / "noise_options.png").exists()


def test_wig20_option_market_maker_detected_without_agent_changes(tmp_path: Path) -> None:
    positions = pd.DataFrame(
        {"time_step": [0, 1, 2], "asset_id": [201, 201, 201], "position": [0, -1, -2]}
    )
    output = tmp_path / "42_42_option_market_makers.png"
    plot_agent_history_multicurrency(
        position_history=positions,
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        title="Agent 42 42_option_market_makers summary",
        labels_map={201: "OW20X262000C"},
        markets_map={201: _market({0: 1.0, 1: 1.1, 2: 1.2})},
    )
    assert (tmp_path / "42_42_option_market_makers_overview.png").exists()
    assert (tmp_path / "42_42_option_market_makers_options.png").exists()
    assert not output.exists()


def test_option_maker_hedging_future_remains_in_separate_plot(tmp_path: Path) -> None:
    rows = [
        {"time_step": day, "asset_id": asset_id, "position": qty}
        for asset_id, quantities in ((201, [0, 2, 1]), (301, [0, -1, -1]))
        for day, qty in enumerate(quantities)
    ]
    output = tmp_path / "60_60_option_market_makers.png"
    plot_agent_history_multicurrency(
        position_history=pd.DataFrame(rows),
        cash_history=_cash_history(),
        value_history=_value_history(),
        output_file=output,
        markets_map={
            201: SimpleNamespace(
                asset_id=201,
                instrument_class="option",
                multiplier=10,
                price_history={0: 1, 1: 2, 2: 3},
            ),
            301: SimpleNamespace(
                asset_id=301,
                instrument_class="future",
                multiplier=20,
                price_history={0: 2000, 1: 2010, 2: 2020},
            ),
        },
        labels_map={201: "OW20X262000C", 301: "FW20Z2620"},
    )
    assert (tmp_path / "60_60_option_market_makers_overview.png").exists()
    assert (tmp_path / "60_60_option_market_makers_options.png").exists()
    assert (tmp_path / "60_60_option_market_makers_futures.png").exists()
    assert not (tmp_path / "60_60_option_market_makers_stocks.png").exists()


def test_profiled_report_collects_query_valuation_and_savefig(tmp_path: Path) -> None:
    profiler = PhaseTimings(enabled=True)
    profiler.begin_day(-1)
    repository = SimpleNamespace(
        get_eod_prices=lambda *, asset_id: pd.DataFrame(
            {"day": [0, 1, 2], "close": [10.0, 11.0, 12.0]}
        )
    )
    market = SimpleNamespace(asset_id=1, repository=repository)
    positions = pd.DataFrame({"time_step": [0, 1, 2], "asset_id": [1, 1, 1], "position": [1, 2, 3]})
    output = tmp_path / "profiled.png"
    with profiler.reporting("finalization.agent_reports"):
        with PhaseTimings.report_measure("plot"):
            plot_agent_history_multicurrency(
                position_history=positions,
                cash_history=_cash_history(),
                value_history=_value_history(),
                output_file=output,
                markets_map={1: market},
            )
    assert output.is_file()
    rows = {row["stage"]: row for row in profiler.rows()}
    prefix = "finalization.agent_reports.plot"
    assert rows[f"{prefix}.db_price_query"]["calls"] == 1
    assert rows[f"{prefix}.valuation"]["calls"] == 1
    assert rows[f"{prefix}.savefig"]["calls"] == 1
    assert rows[f"{prefix}.position_matrix"]["calls"] == 2
