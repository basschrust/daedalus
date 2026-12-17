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
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data import MarketView, ParticipantView


class MMZOHAgent(InstrumentLimitMixin, Agent):
    ### Market Maker Zero Order Hold Agent -
    # A MM which just takes into account last traded price and sets new order ladder
    # symmetrically on both sides of this last traded price in each rebalance period
    ###
    requires_market_maker_inputs = True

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

    def should_rebalance(
        self, current_time: int, *, previous_tick_volume: int | None = None
    ) -> bool:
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
            if previous_tick_volume is None:
                if TickContext.current() is not None:
                    raise RuntimeError("Managed maker requires a completed-volume observation")
                previous_tick_volume = sum(
                    market.traded_prices.get(current_time - 1, {}).get("volume", 0)
                    for market in self.markets.values()
                )
            self.cum_volume += previous_tick_volume
            if self.cum_volume >= self.rebalance_volume:
                self.last_rebalance_time = current_time
                self.cum_volume = 0
                return True
        return False

    def _quote_ladder(
        self,
        *,
        asset_id: int,
        instrument_class: str,
        estimate: Decimal,
        best_bid: Decimal | float | None,
        best_ask: Decimal | float | None,
        amplitude: float,
        schedule: tuple[tuple[Decimal, Decimal | None, Decimal], ...] | None,
        position: int | None = None,
    ) -> list[tuple[int, Price, int]]:
        """Shared pricing and sizing policy; consumes values, never a market object."""
        self.logger.info(f"Best bid {best_bid}, best ask: {best_ask}")
        self.logger.info(f"Quote reference price: {estimate}")
        spread = self.omega
        desired_volume = self.volume_by_asset[asset_id]
        if instrument_class == "stock":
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

        half = Decimal("0.5")
        ask_center = estimate + half * spread
        bid_center = estimate - half * spread
        levels = self.K
        if instrument_class == "future":
            levels = self.effective_quote_levels(asset_id, self.K, position=position)
        else:
            if best_bid is not None:
                ask_center = max(ask_center, best_bid)
            if best_ask is not None:
                bid_center = min(bid_center, best_ask)
        buy_volume, sell_volume = self.limited_quote_sizes(
            asset_id, desired_volume, levels, position=position
        )
        self.logger.info(
            f"Effective levels={levels}; basic spread adjusted to: {bid_center}, {ask_center}"
        )

        quotes: list[tuple[int, Price, int]] = []
        for side, center, quantity in (
            (BUY, bid_center, buy_volume),
            (SELL, ask_center, sell_volume),
        ):
            if quantity <= 0:
                continue
            for price in quote_ladder_prices(
                center=center, side=side, levels=levels, spacing=self.xi, schedule=schedule
            ):
                quotes.append((side, price, int(quantity)))
        return quotes

    def decide_with_gateway(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Decide from detached observations and emit only exchange instructions."""
        inputs = participant_view.market_maker_inputs
        if inputs is None:
            raise RuntimeError("Missing market-maker decision inputs")
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            self.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("Market-maker decision belongs to another participant or tick")
        for parameters in inputs.assets:
            asset_id = parameters.asset_id
            if asset_id not in gateway.asset_ids:
                raise RuntimeError("Unauthorized market-maker input")
            market = market_views[asset_id]
            if (market.asset_id, market.day, market.tick) != (
                asset_id,
                gateway.day,
                gateway.tick,
            ) or not market.is_tradable:
                raise RuntimeError("Market-maker requires a current tradable MarketView")
            if self.volume_by_asset.get(asset_id, 0) <= 0:
                continue
            # Retain the original per-subscription invocation of the shared
            # volume-rebalance state machine. Do not silently recalibrate it.
            if not self.should_rebalance(
                gateway.tick, previous_tick_volume=inputs.previous_tick_volume
            ):
                continue
            position_view = participant_view.position_for(asset_id)
            if position_view is None:
                raise RuntimeError("Missing market-maker inventory observation")
            estimate = market.last_traded_price
            if market.instrument_class == "future":
                estimate = parameters.future_reference_price
                if estimate is None:
                    raise RuntimeError("Missing futures quote reference")
                position = position_view.futures_quantity
            else:
                position = position_view.quantity

            # Exactly the existing withdrawal scope: old resting quotes, not
            # same-tick replacement quotes. The venue still owns arrival order.
            gateway.cancel_all(
                asset_id=asset_id,
                request_id="withdraw-old-quotes",
                resting_before_tick=gateway.tick,
            )
            for side, price, quantity in self._quote_ladder(
                asset_id=asset_id,
                instrument_class=market.instrument_class,
                estimate=estimate,
                best_bid=market.best_bid,
                best_ask=market.best_ask,
                amplitude=parameters.amplitude,
                schedule=parameters.tick_schedule,
                position=position,
            ):
                gateway.submit_order(
                    asset_id=asset_id,
                    order_id=self.next_order_id(),
                    order_type=side,
                    price=price,
                    quantity=quantity,
                )

    def take_action(self, current_time: int) -> None:
        """Standalone compatibility adapter; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed MMZOHAgent decisions must use MarketGateway")
        for asset_id, market in self.markets.items():
            if not getattr(market, "is_tradable", True):
                continue
            if self.volume_by_asset.get(asset_id, 0) <= 0:
                continue
            orders = []
            if self.should_rebalance(current_time):
                market.withdraw_all(agent_id=self.agent_id)
                estimate = market.last_traded_price
                amplitude = 0.0
                if market.instrument_class == "stock":
                    amplitude = self.get_recent_amplitude(market)
                elif market.instrument_class == "future":
                    underlying = market.underlying
                    estimate = (
                        market.calculate_theoretical_value()
                        if underlying.instrument_class == "index"
                        else Price(underlying.last_traded_price)
                    )
                schedule = None
                if getattr(market, "price_rule_set", None) is not None:
                    dates = getattr(market, "simulation_dates", None)
                    as_of = (
                        dates[self.current_day] if dates and self.current_day < len(dates) else None
                    )
                    schedule = market.load_price_rule_schedule(as_of=as_of)
                for side, price, quantity in self._quote_ladder(
                    asset_id=asset_id,
                    instrument_class=market.instrument_class,
                    estimate=estimate,
                    best_bid=market.order_book.get_best_bid(),
                    best_ask=market.order_book.get_best_ask(),
                    amplitude=amplitude,
                    schedule=schedule,
                ):
                    orders.append(
                        Order(
                            order_id=self.next_order_id(),
                            price=price,
                            quantity=quantity,
                            agent_id=self.agent_id,
                            day=self.current_day,
                            time=current_time,
                            order_type=side,
                            asset_id=asset_id,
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
