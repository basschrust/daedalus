from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.mm_instrument_limits import InstrumentLimitMixin
from marketsim.agent.helpers.quote_ladder import quote_ladder_prices
from marketsim.market import FXRateProvider
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price

if TYPE_CHECKING:
    from database.connectors.duckdb_storage import Repository

    from marketsim.market.instruments.security import Security


class MMZOHAgent(InstrumentLimitMixin, Agent):
    ### Market Maker Zero Order Hold Agent -
    # A MM which just takes into account last traded price and sets new order ladder
    # symmetrically on both sides of this last traded price in each rebalance period
    ###
    def __init__(
        self,
        *,
        markets: list[Security],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "MMZOH",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
        sim_time: int = 40,
    ) -> None:
        default_configuration = {
            "xi": 0.1,
            "K": 3,
            "omega": 0.1,
            "rebalance_period": 7,
            "volume": 5,
            "q_max": 1000,
            "rebalance_by": "time",
            "rebalance_volume": 70,
            "amplitude_lookback_days": 20,
            "amplitude_spread_scale": 0.05,
            "amplitude_volume_scale": 10.0,
        }
        final_configuration = default_configuration | (
            configuration if configuration is not None else {}
        )
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=final_configuration,
            group=group,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )

        ## TODO: MM parameters - should be defined per market
        self.xi = Decimal(final_configuration["xi"])
        self.K = final_configuration["K"]
        self.omega = Decimal(final_configuration["omega"])
        self.rebalance_period = final_configuration["rebalance_period"]
        self.rebalance_by = final_configuration["rebalance_by"]
        self.rebalance_volume = final_configuration["rebalance_volume"]
        self.last_rebalance_time = 0
        self.cum_volume = 0

        self.volume_fraction = Decimal(str(final_configuration.get("volume_fraction", "0.10")))
        if not 0 < self.volume_fraction <= 1:
            raise ValueError("volume_fraction must be in (0, 1]")

        self.volume = final_configuration.get("volume", 5)
        if sim_time <= 0:
            raise ValueError("sim_time must be positive")
        self.volume_by_asset = {}

        for asset_id, market in self.markets.items():
            if not getattr(market, "is_tradable", True):
                continue
            history = getattr(market, "historical_ohlcv", None)
            if not isinstance(history, pd.DataFrame) or history.empty:
                self.volume_by_asset[asset_id] = (
                    1 if market.instrument_class == "future" else int(self.volume)
                )
                continue
            if "volume" not in history.columns:
                raise ValueError(
                    f"Invalid historical volume for {market.name}: missing volume column"
                )
            volumes = pd.to_numeric(history["volume"], errors="coerce")
            if (
                volumes.isna().any()
                or not (volumes >= 0).all()
                or not np.isfinite(volumes.to_numpy(dtype=float)).all()
            ):
                raise ValueError(f"Invalid historical volume for {market.name}")
            daily_volume = float(volumes.mean())
            if not math.isfinite(daily_volume):
                raise ValueError(f"Invalid historical volume for {market.name}")
            if daily_volume == 0:
                self.volume_by_asset[asset_id] = 0
                self.logger.warning(
                    f"MM volume calibration: {market.name} has zero "
                    "historical volume; no liquidity will be quoted"
                )
                continue
            rebalance_count = math.ceil(sim_time / self.rebalance_period)
            quantity = round(
                daily_volume * float(self.volume_fraction) / (rebalance_count * 2 * self.K)
            )
            self.volume_by_asset[asset_id] = max(1, quantity)
            self.logger.info(
                f"MM volume calibration: {market.name}, "
                f"average_daily_volume={daily_volume:.0f}, "
                f"fraction={self.volume_fraction}, "
                f"order_quantity={self.volume_by_asset[asset_id]}"
            )

        self.initialize_instrument_limits(self.markets, final_configuration)

    def get_id(self) -> int:
        return self.agent_id

    def is_market_maker(self) -> bool:
        return True

    def should_rebalance(self, current_time: int) -> bool:
        # TODO: add market dimension?
        if current_time == 0:
            return True
        if self.rebalance_by == "time":
            if current_time % self.rebalance_period == 0:
                return True
        elif self.rebalance_by == "volume":
            if current_time - self.last_rebalance_time >= self.rebalance_period:
                self.last_rebalance_time = current_time
                self.cum_volume = 0
                return True
            for asset_id, market in self.markets.items():
                self.cum_volume += market.traded_prices.get(current_time - 1, {}).get("volume", 0)
            if self.cum_volume >= self.rebalance_volume:
                self.last_rebalance_time = current_time
                self.cum_volume = 0
                return True
        return False

    def take_action(self, current_time: int):
        for asset_id, market in self.markets.items():
            if not getattr(market, "is_tradable", True):
                continue
            if self.volume_by_asset.get(asset_id, 0) <= 0:
                continue
            orders = []
            if self.should_rebalance(current_time):
                self.logger.info("Withdrawing previous orders ()")
                market.withdraw_all(agent_id=self.agent_id)

                best_ask = market.order_book.get_best_ask()
                best_bid = market.order_book.get_best_bid()
                self.logger.info(f"Best bid {best_bid}, best ask: {best_ask}")
                estimate = market.last_traded_price
                self.logger.info(f"Last traded price: {estimate}")
                HALF = Decimal("0.5")
                spread = self.omega
                desired_volume = self.volume_by_asset[asset_id]

                if market.instrument_class == "stock":
                    amplitude = self.get_recent_amplitude(market)
                    spread += Decimal(
                        str(
                            float(estimate)
                            * amplitude
                            * float(self.configuration["amplitude_spread_scale"])
                        )
                    )
                    volume_factor = 1.0 / (
                        1.0 + amplitude * float(self.configuration["amplitude_volume_scale"])
                    )
                    desired_volume = max(1, round(desired_volume * volume_factor))
                if market.instrument_class == "future":
                    underlying = market.underlying
                    if underlying.instrument_class == "index":
                        estimate = market.calculate_theoretical_value()
                    else:
                        estimate = Price(underlying.last_traded_price)
                    st = estimate + HALF * spread
                    bt = estimate - HALF * spread
                else:
                    estimate = market.last_traded_price
                    st = max(estimate + HALF * spread, best_bid)
                    bt = min(estimate - HALF * spread, best_ask)
                self.logger.info(f"Setting basic spread to: {bt}, {st}")

                levels = self.K
                if market.instrument_class == "future":
                    levels = self.effective_quote_levels(asset_id, self.K)
                buy_volume, sell_volume = self.limited_quote_sizes(asset_id, desired_volume, levels)
                self.logger.info(f"Effective levels={levels}; basic spread adjusted to: {bt}, {st}")

                # The reference tick schedule is effective-dated. Markets with
                # no assigned rule preserve the existing one-cent Price grid.
                schedule = None
                if getattr(market, "price_rule_set", None) is not None:
                    dates = getattr(market, "simulation_dates", None)
                    as_of = (
                        dates[self.current_day] if dates and self.current_day < len(dates) else None
                    )
                    schedule = market.load_price_rule_schedule(as_of=as_of)
                if buy_volume > 0:
                    for price_bid in quote_ladder_prices(
                        center=bt,
                        side=BUY,
                        levels=levels,
                        spacing=self.xi,
                        schedule=schedule,
                    ):
                        orders.append(
                            Order(
                                order_id=self.next_order_id(),
                                price=price_bid,
                                quantity=buy_volume,
                                agent_id=self.agent_id,
                                day=self.current_day,
                                time=current_time,
                                order_type=BUY,
                                asset_id=market.asset_id,
                            )
                        )
                if sell_volume > 0:
                    for price_ask in quote_ladder_prices(
                        center=st,
                        side=SELL,
                        levels=levels,
                        spacing=self.xi,
                        schedule=schedule,
                    ):
                        orders.append(
                            Order(
                                order_id=self.next_order_id(),
                                price=price_ask,
                                quantity=sell_volume,
                                agent_id=self.agent_id,
                                day=self.current_day,
                                time=current_time,
                                order_type=SELL,
                                asset_id=market.asset_id,
                            )
                        )

            market.add_orders(orders)

    def get_pos_value(self) -> float:
        return 0

    def __str__(self):
        return f"MM_ZOH{self.agent_id}"

    def get_recent_amplitude(self, market) -> float:
        """Median relative daily high-low range for recent sessions."""
        history = getattr(market, "historical_ohlcv", None)
        if not isinstance(history, pd.DataFrame) or history.empty:
            return 0.0
        required = {"high", "low", "close"}
        if not required.issubset(history.columns):
            return 0.0
        lookback = int(self.configuration["amplitude_lookback_days"])
        if lookback <= 0:
            raise ValueError("amplitude_lookback_days must be positive")
        recent = history.sort_index().tail(lookback)
        high = pd.to_numeric(recent["high"], errors="coerce")
        low = pd.to_numeric(recent["low"], errors="coerce")
        close = pd.to_numeric(recent["close"], errors="coerce")
        amplitude = ((high - low) / close.where(close > 0)).replace([np.inf, -np.inf], np.nan)
        amplitude = amplitude[(amplitude >= 0) & amplitude.notna()]
        return float(amplitude.median()) if not amplitude.empty else 0.0
