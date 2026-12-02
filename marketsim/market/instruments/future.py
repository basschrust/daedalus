from __future__ import annotations

from pathlib import Path

import pandas as pd
from typing_extensions import TYPE_CHECKING

from marketsim.market.instruments.index import Index
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.plot.candle import plot_candlestick_derivative

if TYPE_CHECKING:
    from database.connectors.duckdb_storage import Repository

    from marketsim.fourheap import MatchedOrder


class Future(Security):
    def __init__(
        self,
        *,
        underlying: Index,
        expiration: int,
        multiplier: float,
        margin_rate: float,
        repository: Repository,
        market_type: str = "continuous",
        name: str | None = None,
        short_name: str | None = None,
        output_dir: Path | str = "tmp",
        historical_ohlcv: pd.DataFrame | None = None,
        simulation_dates=None,
    ):
        self.instrument_class = "future"
        self.underlying = underlying
        self.expiration = expiration
        self.multiplier = multiplier
        self.margin_rate = margin_rate

        super().__init__(
            market_type=market_type,
            repository=repository,
            instrument_class="future",
            name=name,
            short_name=short_name,
            output_dir=output_dir,
            reference_price=underlying.last_traded_price,
            historical_ohlcv=historical_ohlcv,
            simulation_dates=simulation_dates,
        )

    def save(self):
        self.repository.save_future(self)

    def record_trade(self, matched_order: MatchedOrder) -> None:
        self.logger.info(f"Recording trade on futures {matched_order}")
        self.last_traded_price = matched_order.price
        # Matching emits a fill for each counterparty; volume is one-sided.
        if matched_order.order.order_type == 1:
            self.record_volume_and_price(matched_order=matched_order)

        agent_id = matched_order.order.agent_id
        self.agents[agent_id].record_futures_trade(
            matched_order=matched_order,
        )

    def fill_theoretical_value(self):
        for t in self.traded_prices:
            self.traded_prices[t]["theoretical"] = self.underlying.traded_prices[t]["close"]

    def plot_history(self, traded_prices: dict):
        traded_prices_float = {
            t: {v: float(price_item) for v, price_item in item.items()}
            for t, item in traded_prices.items()
        }
        df_candlestick = pd.DataFrame.from_dict(traded_prices_float, orient="index")
        df_candlestick.index.name = "time"
        self.logger.info(f"Future candlestick to plot: {df_candlestick.head()}")

        candlestick_filename = str(
            Path(self.output_dir) / "candle_plots" / f"candlestick_{self}.png"
        )
        plot_candlestick_derivative(
            df=df_candlestick, output_file=candlestick_filename, title=self.name
        )

    def sod(self):
        if self.status == "active":
            super().sod()

            if self.eod_status == "open":
                theoretical_price = self.underlying.last_traded_price
                # TODO: adjust for dividends and financing
                self.traded_prices = {
                    0: {
                        "open": Price(theoretical_price),
                        "low": Price(theoretical_price),
                        "high": Price(theoretical_price),
                        "close": Price(theoretical_price),
                        "theoretical": Price(theoretical_price),
                        "volume": 0,
                    }
                }

                self.logger.info(f"Futures SoD completed for day: {self.current_day}")

    def eod(self):
        if self.eod_status == "closed":
            return
        elif self.eod_status == "open":
            self.exercise()
            super().eod()

            self.fill_theoretical_value()
            self.traded_prices_df = (
                pd.DataFrame.from_dict(self.traded_prices, orient="index")
                .rename_axis("time_tick")
                .reset_index()[
                    ["time_tick", "open", "high", "low", "close", "volume", "theoretical"]
                ]
            )

            self.traded_prices_df["asset_id"] = self.asset_id
            self.traded_prices_df["day"] = self.current_day - 1

            self.logger.info(f"Traded_prices_df: {self.traded_prices_df.head()}")
            self.repository.save_traded_prices(self.traded_prices_df)

            # eod_prices
            eod_prices_df = pd.DataFrame(
                [
                    {
                        "open": self.traded_prices_df.loc[
                            self.traded_prices_df["time_tick"] == 0, "open"
                        ].iloc[0],
                        "high": self.traded_prices_df["high"].max(),
                        "low": self.traded_prices_df["low"].min(),
                        "close": self.traded_prices_df.loc[
                            self.traded_prices_df["time_tick"].idxmax(), "close"
                        ],
                        "volume": self.traded_prices_df["volume"].sum(),
                        "asset_id": self.asset_id,
                        "day": self.current_day - 1,
                        "theoretical": self.calculate_theoretical_value(),
                    }
                ]
            )

            self.repository.save_eod_prices(eod_prices_df=eod_prices_df)

            if self.status != "active":
                self.cleanup()

            self.logger.info(f"Future {self} EoD completed for day: {self.current_day - 1}")

    def exercise(self):
        self.logger.info(f"Checking Future Expiration: {self.name}")
        if self.expiration == self.current_day:
            self.logger.info("Final settlement day!")
            # TODO: calculate final settlement
            self.status = "expired"
            # for all agents that had open positions make final settlement, give them cash back :)
            for agent_id, agent in self.agents.items():
                agent.settle(self)
        else:
            return 0

    def get_theoretical_history(self) -> pd.Series:
        parts = []

        # Historical phase: official WIG20 index closes.
        historical = self.underlying.historical_ohlcv

        if historical is not None and not historical.empty:
            series = historical["close"].copy()
            series.index = pd.to_datetime(series.index).normalize()
            parts.append(series.astype(float))

        # Simulated phase: theoretical values already persisted for futures.
        if self.simulation_dates is not None:
            eod = self.repository.get_eod_prices(asset_id=self.asset_id)

            if not eod.empty:
                if "theoretical" not in eod.columns:
                    raise ValueError(f"Missing theoretical EoD prices for {self.name}")

                dates = pd.DatetimeIndex(pd.to_datetime(self.simulation_dates)).normalize()

                day_numbers = eod["day"].astype(int).to_numpy()

                if (day_numbers < 0).any() or (day_numbers >= len(dates)).any():
                    raise ValueError("Invalid futures EoD day numbers")

                series = pd.Series(
                    eod["theoretical"].astype(float).to_numpy(),
                    index=dates.take(day_numbers),
                    name="theoretical",
                )

                parts.append(series)

        if not parts:
            return pd.Series(dtype=float)

        return pd.concat(parts).sort_index()

    def calculate_theoretical_value(self) -> Price:
        """Simplified futures fair value, excluding carry and dividends."""
        if self.underlying.instrument_class == "index":
            return Price(self.underlying.calculate_value())

        return Price(self.underlying.last_traded_price)
