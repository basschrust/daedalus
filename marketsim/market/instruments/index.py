from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import pandas as pd

from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.plot.daedalus_plot_extensions import (
    plot_combined_candles,
)
from marketsim.plot.report_session import ReportSession
from marketsim.plot.report_tasks import MarketReport
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickPhase


class Index(Security):
    def __init__(
        self,
        *,
        repository,
        components: dict,
        name: str | None = None,
        short_name: str | None = None,
        output_dir: Path | str = "tmp",
        base_index_level=None,
        historical_ohlcv: pd.DataFrame | None = None,
        simulation_dates=None,
    ) -> None:
        self.instrument_class = "index"
        self.components = components

        self.base_index_level = (
            Decimal(str(base_index_level)) if base_index_level is not None else None
        )

        if self.base_index_level is not None:
            if not self.base_index_level.is_finite() or self.base_index_level <= 0:
                raise ValueError("Invalid base_index_level")

        self.value = self.calculate_value()

        super().__init__(
            name=name,
            reference_price=Price(self.value),
            instrument_class=self.instrument_class,
            repository=repository,
            short_name=short_name,
            output_dir=output_dir,
            historical_ohlcv=historical_ohlcv,
            simulation_dates=simulation_dates,
        )

        self.is_tradable = False

    def validate_components(self):
        for weight in self.components.values():
            if weight <= 0:
                self.logger(
                    f"Index components of {self.name} are broken - weights have to be positive, not: {weight}"
                )
                return False
        self.logger(f"Index components of {self.name} are properly configured")
        # it doesn't need to be 100% in total

    def calculate_value(self, *, prices: Mapping[int, Decimal] | None = None) -> Price:
        """Compute an index from already completed prices, without mutating it."""
        TickContext.require(TickPhase.PUBLICATION)
        if prices is None:
            # Construction, session reference/finalization and standalone callers.
            prices = {
                asset_id: Decimal(str(component["security"].last_traded_price))
                for asset_id, component in self.components.items()
            }
        if self.base_index_level is None:
            # Legacy indices: preserve existing behaviour.
            return Price(
                sum(
                    Decimal(str(c["weight"])) * prices[asset_id]
                    for asset_id, c in self.components.items()
                )
            )

        # Normalized indices, including WIG20.
        weight_sum = sum(Decimal(str(c["weight"])) for c in self.components.values())

        if weight_sum <= 0:
            raise ValueError("Index weights must be positive")

        weighted_return = Decimal("0")

        for asset_id, component in self.components.items():
            weight = Decimal(str(component["weight"]))
            base_price = Decimal(str(component["base_price"]))
            current_price = prices[asset_id]

            if weight <= 0 or base_price <= 0:
                raise ValueError("Invalid index weight or base price")

            weighted_return += weight * current_price / base_price

        return Price(self.base_index_level * weighted_return / weight_sum)

    def save(self):
        # save the index definition to DB
        self.index_id = self.asset_id  # it looks strange, but this is the first place this value is
        # available and needed
        self.repository.save_index(index=self)

        # components
        components_table = []

        weight_sum = sum(
            Decimal(str(component["weight"])) for component in self.components.values()
        )

        for asset_id, component in self.components.items():
            weight = Decimal(str(component["weight"]))

            if self.base_index_level is not None:
                base_price = Decimal(str(component["base_price"]))

                valuation_coefficient = self.base_index_level * weight / (base_price * weight_sum)
            else:
                # Preserve legacy index valuation
                valuation_coefficient = weight

            components_table.append(
                {
                    "index_id": self.index_id,
                    "asset_id": component["security"].asset_id,
                    "weight": float(weight),
                    "valuation_coefficient": float(valuation_coefficient),
                }
            )

        components_df = pd.DataFrame(components_table)
        self.repository.save_index_components(components_df=components_df)

    def _record_value(self, *, value: Price, tick: int) -> None:
        """One observation per tick; extrema are sampled, not imagined intratick paths."""
        TickContext.require(TickPhase.PUBLICATION, tick=tick)
        previous = self.last_traded_price
        self.value = self.last_traded_price = value
        self.traded_prices[tick] = {
            "open": previous,
            "high": max(previous, value),
            "low": min(previous, value),
            "close": value,
            "volume": 0,
        }

    def sod(self) -> None:
        super().sod()
        self.prepare_session_reference_data()

    def prepare_session_reference_data(self) -> None:
        super().prepare_session_reference_data()
        if self.status == "active" and self.eod_status == "open":
            value = self.calculate_value()
            self.value = self.last_traded_price = value
            self._record_value(value=value, tick=0)
            self._published_mark_clock = (self.current_day, -1)

    def publish_tick_mark(self, *, prices: Mapping[int, Decimal], tick: int) -> None:
        super().publish_tick_mark(prices=prices, tick=tick)
        self._record_value(value=self.calculate_value(prices=prices), tick=tick)
        self._published_mark_clock = (self.current_day, tick)

    def finalize_session_prices(self) -> None:
        super().finalize_session_prices()
        if self.eod_status == "closing":
            # A normal managed run already has the final published value.
            # Standalone lifecycle callers may have changed a component directly.
            if getattr(self, "_published_mark_clock", None) == (
                self.current_day,
                max(self.traded_prices),
            ):
                return
            value = self.calculate_value()
            if value != self.last_traded_price:
                tick = max(self.traded_prices)
                self._record_value(value=value, tick=tick)
                row = self.traded_prices[tick]
                for column in ("open", "high", "low", "close"):
                    self.traded_prices_df.loc[
                        self.traded_prices_df["time_tick"] == tick, column
                    ] = row[column]

    def persist_eod(self) -> None:
        if self.eod_status == "closed":
            return
        super().persist_eod()
        # Store precisely the same intraday index used by derivative models.
        # Do not recalculate it a second time from component OHLC in SQL.
        frame = self.traded_prices_df[["time_tick", "open", "high", "low", "close"]].copy()
        frame["day"] = self.current_day - 1
        frame["index_id"] = self.asset_id
        frame = frame.sort_values("time_tick")
        eod = pd.DataFrame(
            [
                {
                    "day": self.current_day - 1,
                    "index_id": self.asset_id,
                    "open": frame.iloc[0]["open"],
                    "high": frame["high"].max(),
                    "low": frame["low"].min(),
                    "close": frame.iloc[-1]["close"],
                }
            ]
        )
        self.repository.save_index_values(index_values_df=frame, eod_index_values_df=eod)

    def show_summary(self):
        self.logger.info(f"\n\nIndex {str(self)} summary:")

        # plot the security values history for all period - take data from DB:
        # TODO: for one day simulations plot the daily candlestick
        report = ReportSession.current(repository=self.repository)
        repository = report.data if report is not None else self.repository
        with PhaseTimings.report_measure("db.prices"):
            eod_prices_df = repository.get_eod_index_values(index_id=self.index_id)
        # The index is non-tradable; its EoD values have no trading volume.
        with PhaseTimings.report_measure("prepare.prices"):
            eod_prices_df = eod_prices_df.copy()
            eod_prices_df["volume"] = 0

            self.logger.info(f"EoD prices DF: {eod_prices_df}")
            eod_prices = eod_prices_df.set_index("day").to_dict(orient="index")
            self.logger.info(f"EOD prices: {eod_prices}")

        with PhaseTimings.report_measure("plot"):
            if self.historical_ohlcv is not None and self.simulation_dates is not None:
                history = self.historical_ohlcv

                if isinstance(history, tuple):
                    if len(history) == 1 and isinstance(history[0], pd.DataFrame):
                        history = history[0]
                    else:
                        raise TypeError(
                            f"Invalid historical_ohlcv for {self.name}: "
                            f"tuple of {[type(item).__name__ for item in history]}"
                        )

                if not isinstance(history, pd.DataFrame):
                    raise TypeError(
                        f"Expected DataFrame for {self.name}, got {type(history).__name__}"
                    )

                output_file = str(
                    Path(self.output_dir) / "candle_plots" / f"{self.candle_plot_stem()}.png"
                )
                if report is not None:
                    report.submit(
                        task=MarketReport(
                            historical=history,
                            simulated=eod_prices_df,
                            simulation_dates=tuple(self.simulation_dates),
                            output_file=output_file,
                            title=self.name,
                        ),
                        prefix="finalization.market_reports",
                    )
                else:
                    plot_combined_candles(
                        historical=history,
                        simulated=eod_prices_df,
                        simulation_dates=self.simulation_dates,
                        output_file=output_file,
                        title=self.name,
                    )
            else:
                self.plot_history(traded_prices=eod_prices)
