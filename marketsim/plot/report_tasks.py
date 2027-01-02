"""Detached report jobs; workers receive only data and write disjoint plot files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from marketsim.market.fx_rate_provider import FXRateProvider
    from marketsim.utils.phase_timings import PhaseTimings


@dataclass(frozen=True, slots=True)
class ReportMarket:
    asset_id: int
    instrument_class: str
    currency: str
    multiplier: Decimal | float | int
    eod_price_history: dict[int, float]


@dataclass(frozen=True, slots=True)
class AgentReport:
    position_history: pd.DataFrame
    cash_history: pd.DataFrame
    value_history: pd.DataFrame
    output_file: str
    title: str
    labels_map: dict[int, str]
    markets_map: dict[int, ReportMarket]
    calendar_dates: list[str] | None
    trade_activity: pd.DataFrame
    reporting_currency: str
    fx_rate_provider: FXRateProvider | None
    decimal_context: Context

    def render(self) -> None:
        from marketsim.plot.agent_portfolio_report import plot_agent_history_multicurrency

        with localcontext(self.decimal_context):
            plot_agent_history_multicurrency(
                position_history=self.position_history,
                cash_history=self.cash_history,
                value_history=self.value_history,
                output_file=self.output_file,
                title=self.title,
                labels_map=self.labels_map,
                time_label="Simulation day",
                markets_map=self.markets_map,
                calendar_dates=self.calendar_dates,
                trade_activity=self.trade_activity,
                reporting_currency=self.reporting_currency,
                fx_rate_provider=self.fx_rate_provider,
            )


@dataclass(frozen=True, slots=True)
class MarketReport:
    historical: pd.DataFrame
    simulated: pd.DataFrame
    simulation_dates: tuple[date | str | pd.Timestamp, ...]
    output_file: str
    title: str
    theoretical: pd.Series | None = None

    def render(self) -> None:
        from marketsim.plot.daedalus_plot_extensions import plot_combined_candles

        plot_combined_candles(
            historical=self.historical,
            simulated=self.simulated,
            simulation_dates=self.simulation_dates,
            output_file=self.output_file,
            title=self.title,
            theoretical=self.theoretical,
        )


@dataclass(frozen=True, slots=True)
class SessionCandleReport:
    prices: pd.DataFrame
    output_file: str
    title: str
    derivative: bool = False

    def render(self) -> None:
        from marketsim.plot.candle import plot_candlestick, plot_candlestick_derivative

        plot = plot_candlestick_derivative if self.derivative else plot_candlestick
        plot(df=self.prices, output_file=self.output_file, title=self.title)


@dataclass(frozen=True, slots=True)
class ExecutionVolumeReport:
    volumes: pd.DataFrame
    output_dir: Path
    asset_id: int
    label: str
    filename_stem: str

    def render(self) -> None:
        from marketsim.plot.execution_volumes import plot_execution_volumes_by_asset

        plot_execution_volumes_by_asset(
            self.volumes,
            output_dir=self.output_dir,
            labels_map={self.asset_id: self.label},
            filename_stems={self.asset_id: self.filename_stem},
            include_asset_ids=[self.asset_id],
        )


ReportTask = AgentReport | MarketReport | SessionCandleReport | ExecutionVolumeReport


class ReportRenderer:
    """Spawn-safe worker entry points, independent of the simulator/repository."""

    @staticmethod
    def initialize() -> None:
        import os

        # Set native thread limits in the child before importing plotting
        # libraries. The coordinator environment is never changed.
        for variable in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[variable] = "1"
        os.environ["MPLBACKEND"] = "Agg"

        import matplotlib

        matplotlib.use("Agg")

    @staticmethod
    def render(*, task: ReportTask, prefix: str, profile: bool) -> PhaseTimings:
        from marketsim.utils.phase_timings import PhaseTimings

        timings = PhaseTimings(enabled=profile)
        timings.begin_day(-1)
        with timings.measure(f"{prefix}.render"), timings.reporting(prefix):
            task.render()
        return timings
