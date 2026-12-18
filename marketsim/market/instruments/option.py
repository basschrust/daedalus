from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
from typing_extensions import TYPE_CHECKING

from marketsim.database.risk.volatility_reporting import record_option_pricing_volatility
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut
from marketsim.market.valuation_libs.historical_volatility import annualized_historical_volatility
from marketsim.plot.candle import plot_candlestick_derivative

if TYPE_CHECKING:
    from marketsim.database.connectors.duckdb_storage import Repository
    from marketsim.market.fourheap import MatchedOrder


def parse_expiration(value: int | str) -> int:
    """Convert relative expiry to simulation trading days."""
    if isinstance(value, bool):
        raise ValueError("Invalid option expiration")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("Option expiration cannot be negative")
        return value
    if isinstance(value, str):
        value = value.strip().upper()
        if value.isdigit():
            return parse_expiration(int(value))
        match = re.fullmatch(r"(\d+)([DWMY])", value)
        if match:
            quantity = int(match.group(1))
            unit = match.group(2)
            days_per_unit = {
                "D": 1,
                "W": 5,
                "M": 21,
                "Y": 248,
            }
            return parse_expiration(quantity * days_per_unit[unit])
    raise ValueError(f"Unsupported option expiration: {value!r}")


class Option(Security):
    def __init__(
        self,
        *,
        derivatives_config: dict,
        underlying: Security,
        market_type: str = "continuous",
        repository: Repository,
        name: str | None = None,
        short_name: str | None = None,
        output_dir: Path | str = "tmp",
        historical_ohlcv: pd.DataFrame | None = None,
        simulation_dates=None,
    ) -> None:

        self.instrument_class = "option"
        self.underlying = underlying
        self.strike = Price(derivatives_config["strike"])
        self.multiplier = int(derivatives_config.get("multiplier", 1))
        if self.multiplier <= 0:
            raise ValueError("Option multiplier must be positive")
        self.expiration = parse_expiration(derivatives_config["expiration"])
        # so that we can give relative time or precise dates or just take it from option series
        # for now we set mostly as 248 (number of trading days per year)
        self.option_side = derivatives_config["option_side"]  # CALL/PUT
        self.option_type = derivatives_config.get("option_type", "European")
        self.r = 0  # the risk-free financing rate
        # Volatility is a market-data assumption, not a constant option attribute.
        # A future volatility-surface provider can replace this estimator.
        self.volatility_source = derivatives_config.get("volatility_source", "historical")
        if self.volatility_source not in {"historical", "fixed"}:
            raise ValueError(f"Unsupported option volatility_source: {self.volatility_source}")
        self.volatility_fallback = float(derivatives_config.get("volatility", 0.157))
        if not math.isfinite(self.volatility_fallback) or self.volatility_fallback <= 0:
            raise ValueError("Option fallback volatility must be positive and finite")
        self.volatility_lookback_sessions = int(
            derivatives_config.get("volatility_lookback_sessions", 60)
        )
        self.volatility_min_returns = int(derivatives_config.get("volatility_min_returns", 20))
        if not 2 <= self.volatility_min_returns <= self.volatility_lookback_sessions:
            raise ValueError("Invalid option historical volatility window/minimum")
        self.volatility = self._historical_volatility(
            as_of_day=0, simulation_dates=simulation_dates
        )
        if short_name is None:
            self.short_name = f"{self.option_side} {self.underlying.short_name} {self.strike}"
        else:
            self.short_name = f"{short_name} {self.strike}"

        theoretical_price = self.get_theoretical_price(as_of_day=0)
        super().__init__(
            name=name,
            market_type=market_type,
            reference_price=Price(theoretical_price),
            instrument_class=self.instrument_class,
            repository=repository,
            short_name=self.short_name,
            output_dir=output_dir,
            historical_ohlcv=historical_ohlcv,
            simulation_dates=simulation_dates,
        )

    def _underlying_historical_closes(self) -> pd.Series:
        """Historical closes from the underlying, never option trade history."""
        frame = getattr(self.underlying, "historical_ohlcv", None)
        if not isinstance(frame, pd.DataFrame) or frame.empty or "close" not in frame:
            return pd.Series(dtype=float)
        closes = frame["close"].copy()
        if "date" in frame.columns:
            closes.index = pd.to_datetime(frame["date"])
        else:
            closes.index = pd.to_datetime(closes.index)
        closes.index = pd.DatetimeIndex(closes.index).normalize()
        if closes.index.has_duplicates:
            raise ValueError("Duplicate underlying sessions for option volatility")
        return closes.sort_index()

    def _historical_volatility(self, *, as_of_day: int, simulation_dates=None) -> float:
        """Trailing realized sigma using only sessions strictly before simulation day."""
        # Legacy callers/tests may construct an Option without invoking __init__.
        # Such objects have only the original `volatility` field. Preserve it.
        source = getattr(self, "volatility_source", "fixed")
        fallback = getattr(self, "volatility_fallback", getattr(self, "volatility", 0.157))
        if source == "fixed":
            self.volatility_fallback_used = False
            return fallback
        closes = self._underlying_historical_closes()
        if closes.empty:
            self.volatility_fallback_used = True
            return fallback
        dates = (
            getattr(self, "simulation_dates", None)
            if simulation_dates is None
            else simulation_dates
        )
        if dates is not None and len(dates):
            start = pd.Timestamp(dates[0]).normalize()
            closes = closes.loc[closes.index < start]
        if as_of_day > 0:
            # Index EoD closes are stored separately from tradable securities.
            if getattr(self.underlying, "instrument_class", None) == "index":
                eod = self.repository.get_eod_index_values(index_id=self.underlying.asset_id)
            else:
                eod = self.repository.get_eod_prices(asset_id=self.underlying.asset_id)
            if (
                isinstance(eod, pd.DataFrame)
                and not eod.empty
                and {"day", "close"} <= set(eod.columns)
            ):
                values = eod.loc[pd.to_numeric(eod["day"], errors="coerce") < as_of_day]
                values = values.loc[pd.to_numeric(values["day"], errors="coerce") >= 0]
                if dates is not None and len(dates) and not values.empty:
                    day_numbers = values["day"].astype(int).to_numpy()
                    if (day_numbers >= len(dates)).any() or values["day"].duplicated().any():
                        raise ValueError("Invalid underlying EoD sessions for option volatility")
                    updated = pd.Series(
                        values["close"].to_numpy(),
                        index=pd.DatetimeIndex(pd.to_datetime(dates)).normalize().take(day_numbers),
                    )
                    closes = pd.concat([closes, updated]).sort_index()
        estimated = annualized_historical_volatility(
            closes=closes,
            lookback_sessions=getattr(self, "volatility_lookback_sessions", 60),
            min_returns=getattr(self, "volatility_min_returns", 20),
        )
        self.volatility_fallback_used = estimated is None
        return fallback if estimated is None else estimated

    def calculate_greeks(self):
        pass

    def get_theoretical_price(self, as_of_day: int | None = None) -> Price:
        # TODO: is current_time needed as parameter?
        # as_of_day - day for which the option is valuated, could be current, could be future
        # returns theoretical price of the option, using BS formula
        as_of_day = as_of_day if as_of_day is not None else self.current_day
        if self.option_side == "CALL":
            call_option = BSCall(
                S=self.underlying.last_traded_price,
                K=self.strike,
                r=self.r,
                volatility=self.volatility,
                Time=(self.expiration - as_of_day) / 248,
                d=0.0,
            )
            # TODO: this gives us the option price along with its Greeks :)
            return call_option["price"]
        elif self.option_side == "PUT":
            put_option = BSPut(
                S=self.underlying.last_traded_price,
                K=self.strike,
                r=self.r,
                volatility=self.volatility,
                Time=(self.expiration - as_of_day) / 248,
                d=0.0,
            )
            # TODO: this gives us the option price along with its Greeks :)
            return put_option["price"]
        else:
            ValueError(f"Unknown option side: {self.option_side}")

    def fill_theoretical_price(self):
        # as_of_day - value of the option is calculated for that day
        for t, price_row in self.traded_prices.items():
            if "theoretical" in price_row:
                pass
            else:
                if self.option_side == "CALL":
                    call_option = BSCall(  # S=price_row.get("close"),
                        S=self.underlying.traded_prices.get(t, {}).get("close"),
                        K=self.strike,
                        r=self.r,
                        volatility=self.volatility,
                        Time=(self.expiration - self.current_day - 1) / 248,
                        d=0.0,
                    )
                    price_row["theoretical"] = call_option.get("price", 100)
                elif self.option_side == "PUT":
                    put_option = BSPut(  # S=price_row.get("close"),
                        S=self.underlying.traded_prices.get(t, {}).get("close"),
                        K=self.strike,
                        r=self.r,
                        volatility=self.volatility,
                        Time=(self.expiration - self.current_day - 1) / 248,
                        d=0.0,
                    )
                    # TODO: check if this is called as of D (today) or as of D-1 (yesterday) during EoD
                    price_row["theoretical"] = put_option.get("price", 100)

    def get_theoretical_history(self) -> pd.Series | None:
        """Black-Scholes values on every available underlying-market session.

        Historical option trades are deliberately not consulted: an option can be
        untraded while its theoretical value is still defined by the underlying
        close, contract parameters, and remaining trading time. On simulation
        dates we retain the theoretical EoD values already recorded by the run.
        """
        if self.simulation_dates is None:
            return None

        simulation_dates = pd.DatetimeIndex(pd.to_datetime(self.simulation_dates)).normalize()
        if simulation_dates.empty:
            return None
        if simulation_dates.has_duplicates:
            raise ValueError("Duplicate simulation dates in option theoretical history")

        start_date = simulation_dates.min()
        historical_values: dict[pd.Timestamp, float] = {}
        underlying_history = getattr(self.underlying, "historical_ohlcv", None)

        if isinstance(underlying_history, pd.DataFrame) and not underlying_history.empty:
            underlying = underlying_history.copy()
            if "date" in underlying.columns:
                underlying = underlying.set_index("date")
            if "close" not in underlying.columns:
                raise ValueError("Underlying historical OHLCV missing close column")

            underlying.index = pd.DatetimeIndex(pd.to_datetime(underlying.index)).normalize()
            underlying = underlying.loc[underlying.index < start_date].sort_index()
            if underlying.index.has_duplicates:
                raise ValueError("Duplicate underlying dates in option theoretical history")

            # Time to expiry is measured in trading sessions, not option trades.
            # This also includes sessions when the option did not trade at all.
            dates = underlying.index
            model = (
                BSCall
                if self.option_side.upper() == "CALL"
                else BSPut
                if self.option_side.upper() == "PUT"
                else None
            )
            if model is None:
                raise ValueError(f"Unknown option side: {self.option_side}")

            for i, dt in enumerate(dates):
                spot = pd.to_numeric(underlying.at[dt, "close"], errors="coerce")
                if pd.isna(spot) or not 0 < float(spot) < float("inf"):
                    continue
                remaining = self.expiration + len(dates) - i
                # Minimal legacy option fixtures expose `volatility` alone.
                # They retain their explicit fixed sigma; initialized options
                # normally use rolling history with point-in-time calibration.
                source = getattr(self, "volatility_source", "fixed")
                fallback = getattr(self, "volatility_fallback", getattr(self, "volatility", 0.157))
                historical_sigma = None
                if source == "historical":
                    historical_sigma = annualized_historical_volatility(
                        closes=underlying.loc[underlying.index <= dt, "close"],
                        lookback_sessions=getattr(self, "volatility_lookback_sessions", 60),
                        min_returns=getattr(self, "volatility_min_returns", 20),
                    )
                theoretical = model(
                    S=float(spot),
                    K=float(self.strike),
                    r=self.r,
                    volatility=(
                        fallback
                        if source == "fixed" or historical_sigma is None
                        else historical_sigma
                    ),
                    Time=max(0, remaining) / 248.0,
                    d=0.0,
                )["price"]
                historical_values[dt] = float(theoretical)

        historical = pd.Series(historical_values, dtype=float, name="theoretical")

        # Preserve the simulation's actual recorded EoD model marks; this change
        # intentionally does not alter option valuation or market trading logic.
        eod = self.repository.get_eod_prices(asset_id=self.asset_id)
        simulated = pd.Series(dtype=float, name="theoretical")
        if eod is not None and not eod.empty and {"day", "theoretical"}.issubset(eod.columns):
            values = eod[["day", "theoretical"]].copy()
            values["theoretical"] = pd.to_numeric(values["theoretical"], errors="coerce")
            values = values.dropna(subset=["theoretical"])
            days = values["day"].astype(int).to_numpy()
            if ((days < 0) | (days >= len(simulation_dates))).any():
                raise ValueError("Option EOD day outside simulation calendar")
            simulated = pd.Series(
                values["theoretical"].to_numpy(dtype=float),
                index=simulation_dates.take(days),
                name="theoretical",
            )

        combined = pd.concat([historical, simulated]).sort_index()
        return combined if not combined.empty else None

    def roll_traded_prices(self, current_time: int) -> None:
        yesterday = self.traded_prices[current_time - 1]
        self.traded_prices[current_time] = {
            "open": yesterday["close"],
            "low": yesterday["close"],
            "high": yesterday["close"],
            "close": yesterday["close"],
            "volume": 0,
            "theoretical": yesterday["theoretical"],
        }
        # TODO we need the day number here, too to calculate it
        #  "theoretical": self.get_theoretical_price(), }

    def record_volume_and_price(self, matched_order: MatchedOrder) -> None:
        # overriden in derivatives to include theoretical
        current_time = matched_order.time
        price = matched_order.price
        volume = matched_order.order.quantity
        if current_time in self.traded_prices:
            # update data
            if price > self.traded_prices[current_time]["high"]:
                self.traded_prices[current_time]["high"] = price
            elif price < self.traded_prices[current_time]["low"]:
                self.traded_prices[current_time]["low"] = price
            old_volume = self.traded_prices[current_time]["volume"]
            self.traded_prices[current_time]["volume"] = volume + old_volume
            self.traded_prices[current_time]["close"] = price
            self.traded_prices[current_time]["theoretical"] = self.get_theoretical_price()
        else:
            # enter as first day in this time tick
            self.traded_prices[current_time] = {
                "open": price,
                "low": price,
                "high": price,
                "close": price,
                "volume": volume,
                "theoretical": self.get_theoretical_price(),
            }

    def plot_history(self, traded_prices: dict):
        # ensure that theoretical will be plotted, too:
        # self.fill_theoretical_price() # TODO: check if in historical analysis this takes proper Time

        traded_prices_float = {
            t: {v: float(price_item) for v, price_item in item.items()}
            for t, item in traded_prices.items()
        }
        df_candlestick = pd.DataFrame.from_dict(traded_prices_float, orient="index")
        df_candlestick.index.name = "time"
        self.logger.info(f"Option candlestick to plot: {df_candlestick.head()}")

        candlestick_filename = str(
            Path(self.output_dir) / "candle_plots" / f"candlestick_{self}.png"
        )
        plot_candlestick_derivative(
            df=df_candlestick, output_file=candlestick_filename, title=self.name
        )

    def sod(self) -> None:
        super().sod()
        self.prepare_session_reference_data()

    def prepare_session_reference_data(self) -> None:
        super().prepare_session_reference_data()
        if self.status == "active" and self.eod_status == "open":
            # The opening-mark path is also exercised by lightweight
            # Option fixtures that omit the optional volatility policy.
            if hasattr(self, "volatility_source"):
                self.volatility = self._historical_volatility(as_of_day=self.current_day)
                # Snapshot the model input used for this day's option opening
                # mark. All WIG20 strikes share an underlying, but recording
                # option IDs keeps configuration variants auditable.
                calendar = getattr(self, "simulation_dates", None)
                if self.current_day > 0 and calendar is not None:
                    as_of_date = pd.Timestamp(calendar[self.current_day - 1]).date()
                else:
                    history = self._underlying_historical_closes()
                    if calendar is not None and len(calendar):
                        cutoff = pd.Timestamp(calendar[0]).normalize()
                        history = history.loc[history.index < cutoff]
                    as_of_date = history.index[-1].date() if not history.empty else None
                source = self.volatility_source
                # Lightweight market fixtures may use a mock repository.
                # Production DuckDB/Snowflake repositories hold a real
                # connection in their instance state.
                if "connection" in vars(self.repository):
                    record_option_pricing_volatility(
                        repository=self.repository,
                        day=self.current_day,
                        asset_id=self.asset_id,
                        underlying_id=self.underlying.asset_id,
                        underlying_symbol=(
                            getattr(self.underlying, "symbol", None)
                            or getattr(self.underlying, "short_name", None)
                            or getattr(self.underlying, "name", "")
                        ),
                        as_of_date=as_of_date,
                        source=source,
                        status=(
                            "fixed"
                            if source == "fixed"
                            else "fallback"
                            if self.volatility_fallback_used
                            else "historical"
                        ),
                        lookback_sessions=self.volatility_lookback_sessions,
                        min_returns=self.volatility_min_returns,
                        annualization_days=248,
                        annual_sigma=self.volatility,
                    )
            theoretical_price = self.get_theoretical_price()
            # The opening candle already uses this theoretical mark. Keep
            # the market's reference/mark in sync so agents and portfolio
            # valuation do not revert to the pre-simulation cutoff price.
            # This is an indicative opening MARK, not a recorded execution.
            self.last_traded_price = Price(theoretical_price)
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

            self.logger.info(f"Option SoD completed for day: {self.current_day}")

    def settle_session_contract(self) -> None:
        super().settle_session_contract()
        if self.eod_status == "closing":
            self.exercise()

    def persist_eod(self) -> None:
        if self.eod_status == "closed":
            return
        if self.eod_status == "closing":
            super().persist_eod()

            self.fill_theoretical_price()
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
                        "theoretical": self.get_theoretical_price(as_of_day=self.current_day - 1),
                    }
                ]
            )

            self.repository.save_eod_prices(eod_prices_df=eod_prices_df)

            if self.status != "active":
                self.cleanup()

            self.logger.info(f"Option EoD completed for day: {self.current_day - 1}")
        else:
            raise RuntimeError(f"Cannot persist market in state {self.eod_status}")

    def exercise(self) -> Price:
        # exercise the option (first check if it's the expiry day)
        # return the premium
        premium = 0
        # check if this option should be exercised and if so, then
        # exercise the option - yet only European are served (as for American
        if self.option_type == "European":
            if self.expiration == self.current_day:
                self.logger.info(f"Day of European option expiry {self.name}")
                # ITM or OTM?
                premium = 0
                if self.option_side == "CALL":
                    if self.underlying.last_traded_price > self.strike:
                        premium = self.underlying.last_traded_price - self.strike
                    else:
                        premium = 0
                elif self.option_side == "PUT":
                    if self.underlying.last_traded_price < self.strike:
                        premium = self.strike - self.underlying.last_traded_price
                    else:
                        premium = 0
                premium = Price(premium)
                # for all holders transfer the cash and null out the positions
                for agent_id, agent in self.agents.items():
                    final_position = agent.position[self.asset_id]
                    if final_position != 0:
                        agent.update_position(
                            quantity=-final_position,
                            cash=premium * final_position * self.multiplier,
                            asset_id=self.asset_id,
                        )
                        agent.portfolio_value += premium * final_position * self.multiplier
                        # TODO: this should be done by an agent method, but yet record_valuation
                        # TODO: is working only for intraday trades

                option_expiration = {
                    "day": [self.current_day],
                    "asset_id": [self.asset_id],
                    "exercise_price": [self.underlying.last_traded_price],
                    "premium": [premium],
                }
                option_expiration_df = pd.DataFrame.from_dict(option_expiration, orient="columns")
                self.repository.save_option_expiration(option_expiration_df=option_expiration_df)
                # move the security to non-tradable as expired
                # TODO: self.status = ""
                self.logger.info(f"Setting option {self.asset_id} as expired.")
                self.status = "expired"
        else:
            raise NotImplementedError(f"{self.option_type} not implemented")

        return premium
