from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import pandas as pd
from typing_extensions import TYPE_CHECKING

from marketsim.market.instruments.index import Index
from marketsim.market.instruments.security import Security
from marketsim.market.price import Price
from marketsim.plot.candle import plot_candlestick_derivative
from marketsim.plot.report_session import ReportSession
from marketsim.plot.report_tasks import SessionCandleReport
from marketsim.settlement.daily import ExpiryBatch
from marketsim.settlement.execution import SettlementTerms
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.database.connectors.duckdb_storage import Repository
    from marketsim.market.fourheap import MatchedOrder


class Future(Security):
    # The rate is a first-stage, continuously compounded annual PLN funding
    # assumption. A dated rate curve from Ikaros can replace this attribute
    # when the underlying source and its as-of semantics are available.
    DEFAULT_FINANCING_RATE = 0.05
    TRADING_DAYS_PER_YEAR = 252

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
        self.financing_rate = self.DEFAULT_FINANCING_RATE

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

    def record_market_execution(self, matched_order: MatchedOrder) -> None:
        TickContext.require(TickPhase.PUBLICATION, asset_id=self.asset_id, tick=matched_order.time)
        self.last_traded_price = matched_order.price
        # Matching emits a fill for each counterparty; volume is one-sided.
        if matched_order.order.order_type == 1:
            self.record_volume_and_price(matched_order=matched_order)

    def publish_tick_mark(self, *, prices: Mapping[int, Decimal], tick: int) -> None:
        super().publish_tick_mark(prices=prices, tick=tick)
        self._store_theoretical_mark(
            value=self.calculate_theoretical_value(spot_override=prices[self.underlying.asset_id]),
            tick=tick,
        )

    def fill_theoretical_value(self, *, valuation_day: int | None = None) -> None:
        # Preserve the intraday mark of the underlying index when available.
        # Carry and forecast dividends are applied to each observed index mark.
        underlying_ticks = getattr(self.underlying, "traded_prices", None) or {}
        for t in self.traded_prices:
            if "theoretical" in self.traded_prices[t]:
                continue
            observed = underlying_ticks.get(t, {}).get("close")
            self.traded_prices[t]["theoretical"] = self.calculate_theoretical_value(
                spot_override=float(observed) if observed is not None else None,
                day_override=valuation_day,
            )

    def plot_history(self, traded_prices: dict) -> Path | None:
        traded_prices_float = {
            t: {v: float(price_item) for v, price_item in item.items()}
            for t, item in traded_prices.items()
        }
        df_candlestick = pd.DataFrame.from_dict(traded_prices_float, orient="index")
        df_candlestick.index.name = "time"
        self.logger.info(f"Future candlestick to plot: {df_candlestick.head()}")

        report = ReportSession.current(repository=getattr(self, "repository", None))
        if report is not None:
            output_file = Path(self.output_dir) / "candle_plots" / f"{self.candle_plot_stem()}.png"
            report.submit(
                task=SessionCandleReport(
                    prices=df_candlestick,
                    output_file=str(output_file),
                    title=self.name,
                    derivative=True,
                ),
                prefix="finalization.market_reports",
            )
            return output_file

        candlestick_filename = str(
            Path(self.output_dir) / "candle_plots" / f"candlestick_{self}.png"
        )
        plot_candlestick_derivative(
            df=df_candlestick, output_file=candlestick_filename, title=self.name
        )
        return None

    def sod(self) -> None:
        super().sod()
        self.prepare_session_reference_data()

    def prepare_session_reference_data(self) -> None:
        super().prepare_session_reference_data()
        if self.status == "active" and self.eod_status == "open":
            # Keep the actual last-traded/reference OHLC from Security.
            # A change in theoretical carry is not a market trade.
            self._store_theoretical_mark(value=self.calculate_theoretical_value(), tick=-1)

            self.logger.info(f"Futures SoD completed for day: {self.current_day}")

    def prepare_expiry(self) -> ExpiryBatch | None:
        super().prepare_expiry()
        if self.status == "active" and self.expiration == self.current_day:
            return ExpiryBatch(
                day=self.current_day,
                terms=SettlementTerms.from_market(market=self),
                participant_ids=tuple(self.agents),
            )
        return None

    def complete_expiry(self, *, batch: ExpiryBatch) -> None:
        super().complete_expiry(batch=batch)
        self.logger.info("Final settlement day!")
        self.status = "expired"

    def persist_eod(self) -> None:
        if self.eod_status == "closed":
            return
        if self.eod_status == "closing":
            super().persist_eod()

            # Base persistence advances current_day before this method returns.
            # Persist marks at the session just closed, not tomorrow's tenor.
            valuation_day = self.current_day - 1
            closing_mark = self._completed_theoretical_mark(day=valuation_day)
            if closing_mark is None:
                closing_mark = self.calculate_theoretical_value(day_override=valuation_day)
            self.fill_theoretical_value(valuation_day=valuation_day)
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
                        "theoretical": closing_mark,
                    }
                ]
            )

            self.repository.save_eod_prices(eod_prices_df=eod_prices_df)

            if self.status != "active":
                self.cleanup()

            self.logger.info(f"Future {self} EoD completed for day: {self.current_day - 1}")
        else:
            raise RuntimeError(f"Cannot persist market in state {self.eod_status}")

    def get_theoretical_history(self) -> pd.Series:
        parts = []
        historical = self.underlying.historical_ohlcv

        if historical is not None and not historical.empty:
            series = historical["close"].copy()
            series.index = pd.to_datetime(series.index).normalize()
            parts.append(series.astype(float))

        if self.simulation_dates is not None:
            report = ReportSession.current(repository=self.repository)
            repository = report.data if report is not None else self.repository
            eod = repository.get_eod_prices(asset_id=self.asset_id)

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

    def _expected_dividend_points(self, *, current_day: int, expiry: int, rate: float) -> float:
        """Present value of known *future* WIG20 ex-dividend point deductions.

        A component may optionally carry ``expected_dividends`` as an iterable
        of (simulation_ex_day, cash_dividend_per_share) pairs. The index's
        existing valuation coefficients convert a share's dividend into index
        points; dividends on/after expiry or already ex-dividend are excluded.
        No dividend forecast is fabricated when Ikaros has none.
        """
        index = self.underlying
        if getattr(index, "instrument_class", None) != "index":
            return 0.0
        components = getattr(index, "components", None)
        if not components:
            return 0.0
        total_weight = sum(float(item["weight"]) for item in components.values())
        if total_weight <= 0:
            raise ValueError("Invalid index component weights")
        pv = 0.0
        for component in components.values():
            events = component.get("expected_dividends", ())
            if not events:
                continue
            weight = float(component["weight"])
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid index component weight")
            if getattr(index, "base_index_level", None) is not None:
                base_price = float(component["base_price"])
                if not math.isfinite(base_price) or base_price <= 0:
                    raise ValueError("Invalid index component base price")
                coefficient = float(index.base_index_level) * weight / (base_price * total_weight)
            else:
                coefficient = weight
            for ex_day, cash_per_share in events:
                ex_day = int(ex_day)
                cash_per_share = float(cash_per_share)
                if not math.isfinite(cash_per_share) or cash_per_share < 0:
                    raise ValueError("Invalid expected dividend")
                if current_day <= ex_day < expiry:
                    pv += (
                        coefficient
                        * cash_per_share
                        * math.exp(-rate * (ex_day - current_day) / self.TRADING_DAYS_PER_YEAR)
                    )
        return pv

    def calculate_theoretical_value(
        self, *, spot_override: Decimal | float | None = None, day_override: int | None = None
    ) -> Price:
        """Continuous-carry fair value for a price-return index future.

        F = (S - PV(expected cash dividends in index points)) * exp(r*T).
        Futures expiry is measured in trading sessions (252/year). With no
        configured forecasts, the dividend adjustment is conservatively zero.
        """
        spot = float(self.underlying.last_traded_price if spot_override is None else spot_override)
        # Preserve simple isolated legacy callers that create an uninitialized
        # Future just to test its underlying price reference.
        if not hasattr(self, "expiration"):
            return Price(spot)
        current_day = int(getattr(self, "current_day", 0) if day_override is None else day_override)
        expiry = int(self.expiration)
        remaining = max(0, expiry - current_day)
        rate = float(getattr(self, "financing_rate", self.DEFAULT_FINANCING_RATE))
        if not math.isfinite(rate):
            raise ValueError("Financing rate must be finite")
        if not math.isfinite(spot) or spot <= 0:
            raise ValueError("Futures underlying valuation must be positive and finite")
        pv_dividends = self._expected_dividend_points(
            current_day=current_day, expiry=expiry, rate=rate
        )
        prepaid = spot - pv_dividends
        if prepaid <= 0:
            raise ValueError("Expected dividends exceed underlying index value")
        return Price(prepaid * math.exp(rate * remaining / self.TRADING_DAYS_PER_YEAR))
