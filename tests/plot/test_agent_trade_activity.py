"""Trade activity must be executed monetary turnover, never EOD inventory changes."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from marketsim.database.agent_execution_activity import load_agent_daily_trade_value
from marketsim.plot.agent_portfolio_report import _executed_turnover, _plot_overview


def _markets():
    return {
        1: SimpleNamespace(asset_id=1, instrument_class="stock", currency="PLN", multiplier=1),
        2: SimpleNamespace(asset_id=2, instrument_class="future", currency="PLN", multiplier=20),
        3: SimpleNamespace(asset_id=3, instrument_class="option", currency="PLN", multiplier=10),
    }


def test_turnover_uses_fills_and_derivative_multipliers():
    executions = pd.DataFrame(
        [
            (0, 1, 1, 500.0),
            (0, 1, -1, 500.0),
            (0, 2, 1, 2000.0),
            (0, 2, -1, 2000.0),
            (0, 3, 1, 7.5),
            (0, 3, -1, 3.0),
        ],
        columns=["day", "asset_id", "order_side", "native_turnover"],
    )
    values = _executed_turnover(
        trade_activity=executions,
        markets_map=_markets(),
        reporting_currency="PLN",
        fx_rate_provider=None,
    )

    def amount(kind, side):
        return values.loc[(values["class"] == kind) & (values["side"] == side), "turnover"].iloc[0]

    assert amount("stock", 1) == 500
    assert amount("stock", -1) == 500
    assert amount("future", 1) == 40000
    assert amount("future", -1) == 40000
    assert amount("option", 1) == 75
    assert amount("option", -1) == 30


def test_currency_conversion_at_execution_day():
    class FX:
        def get_rate(self, *, day, base, quote):
            assert (day, base, quote) == (3, "EUR", "PLN")
            return 4.25

    market = SimpleNamespace(asset_id=7, instrument_class="stock", currency="EUR")
    executions = pd.DataFrame(
        [(3, 7, 1, 100)], columns=["day", "asset_id", "order_side", "native_turnover"]
    )
    converted = _executed_turnover(
        trade_activity=executions,
        markets_map={7: market},
        reporting_currency="PLN",
        fx_rate_provider=FX(),
    )
    assert converted.iloc[0]["turnover"] == 425
    with pytest.raises(ValueError, match="No FX provider"):
        _executed_turnover(
            trade_activity=executions,
            markets_map={7: market},
            reporting_currency="PLN",
            fx_rate_provider=None,
        )


def test_overview_displays_round_trip_even_with_unchanged_eod_position(tmp_path: Path):
    # No EOD position: the existing implementation incorrectly plotted zero.
    positions = pd.DataFrame(
        [(0, 1, 0), (1, 1, 0), (0, 2, 0), (1, 2, 0)], columns=["time_step", "asset_id", "position"]
    )
    executions = pd.DataFrame(
        [
            (0, 1, 1, 1000),
            (0, 1, -1, 1000),
            (0, 2, 1, 2000),
            (0, 2, -1, 2000),
        ],
        columns=["day", "asset_id", "order_side", "native_turnover"],
    )
    values = pd.DataFrame([(0, 100000), (1, 100000)], columns=["time_step", "portfolio_value"])
    from matplotlib import pyplot as plt

    old_close = plt.close
    seen = []

    def capture_close(fig):
        seen.extend(fig.axes[2:5])
        old_close(fig)

    output = tmp_path / "overview.png"
    try:
        plt.close = capture_close
        _plot_overview(
            position_history=positions,
            cash_history=pd.DataFrame(columns=["time_step", "currency", "cash"]),
            value_history=values,
            output_path=output,
            title="Test",
            labels_map={1: "ALE.WA", 2: "FW20"},
            time_label="Simulation day",
            calendar_dates=None,
            trade_activity=executions,
            markets_map=_markets(),
        )
    finally:
        plt.close = old_close
    assert output.exists()
    assert len(seen) == 3
    assert seen[0].get_ylabel() == "Stocks (PLN)"
    assert seen[1].get_ylabel() == "Futures (PLN)"
    # Each category shows independent positive BUY and negative SELL bars.
    assert max(p.get_height() for p in seen[0].patches) == 1000
    assert min(p.get_height() for p in seen[0].patches) == -1000
    assert max(p.get_height() for p in seen[1].patches) == 40000
    assert min(p.get_height() for p in seen[1].patches) == -40000


def test_repository_query_aggregates_each_side_separately():
    duckdb = pytest.importorskip("duckdb")

    db = duckdb.connect(":memory:")
    try:
        db.execute("""
            CREATE TABLE market_trades (
                day INT, asset_id INT, agent_id INT, order_side INT,
                executed_volume INT, executed_price DOUBLE
            )
        """)
        db.executemany(
            "INSERT INTO market_trades VALUES (?,?,?,?,?,?)",
            [
                (0, 1, 11, 1, 4, 100),
                (0, 1, 11, 1, 6, 105),
                (0, 1, 11, -1, 10, 102),
                (0, 1, 22, -1, 10, 102),
            ],
        )
        repo = SimpleNamespace(connection=db)
        result = load_agent_daily_trade_value(repository=repo, agent_id=11)
        by_side = result.set_index("order_side")
        assert by_side.loc[1, "native_turnover"] == 1030
        assert by_side.loc[-1, "native_turnover"] == 1020
        assert len(result) == 2
    finally:
        db.close()
