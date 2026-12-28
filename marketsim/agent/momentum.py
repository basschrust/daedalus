from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target
import pandas as pd

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.rng import poisson, random_value
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.price import Price

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class MomentumAgent(Agent):
    ### Momentum Agent -
    # Momentum Agent trades using moving average to catch the market trend
    ###

    decision_workload_hint: int = 8

    decision_configuration_fields = Agent.decision_configuration_fields + (
        "period",
        "daily_lookback",
        "lam",
        "q_max",
        "threshold",
    )

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.MOMENTUM_HISTORY),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "MOMENTUM",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        default_configuration = {"period": 7, "lam": 0.5, "q_max": 100, "threshold": 0.01}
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

        self.period = final_configuration["period"]  # the period for trend analyzing
        self.lam = final_configuration["lam"]  # lambda, the activity parameter
        self.q_max = final_configuration["q_max"]  # maximum agent position on each side
        self.threshold = final_configuration[
            "threshold"
        ]  # threshold above which we consider the trend to exist
        self.daily_lookback = int(final_configuration.get("daily_lookback", 10))

        # Stable, small differences within the WIG20 momentum groups prevent
        # every member from reacting to precisely the same historical window.
        # Other MomentumAgent users retain their configured values unchanged.
        if group.lower().startswith("momentum_"):
            profiles = (
                (0.65, 1.10),
                (0.85, 0.95),
                (1.00, 1.00),
                (1.30, 1.10),
                (1.60, 0.90),
            )
            horizon_factor, threshold_factor = profiles[self.agent_id % len(profiles)]
            self.period = max(1, round(self.period * horizon_factor))
            self.daily_lookback = max(1, round(self.daily_lookback * horizon_factor))
            self.threshold *= threshold_factor

    def get_id(self) -> int:
        return self.agent_id

    def daily_close_pair(self, market, lookback: int = 10) -> tuple[float, float] | None:
        """Trusted history adapter; never called by the managed strategy."""
        historical = market.historical_ohlcv

        if historical is None or historical.empty:
            return None

        history = historical.copy()

        # Historical data should already end at the simulation cutoff.
        # Sort defensively to ensure correct return calculations.
        if "date" in history.columns:
            history = history.sort_values("date")
            if market.simulation_dates:
                first_sim_date = market.simulation_dates[0]
                history = history.loc[pd.to_datetime(history["date"]).dt.date < first_sim_date]
        else:
            history = history.sort_index()
            if market.simulation_dates and isinstance(history.index, pd.DatetimeIndex):
                history = history.loc[history.index.date < market.simulation_dates[0]]

        closes = history["close"].astype(float).tolist()
        closes.extend(market.completed_daily_closes)

        if len(closes) <= lookback:
            return None

        return float(closes[-1]), float(closes[-1 - lookback])

    def get_daily_momentum(self, market, lookback: int = 10) -> float:
        pair = self.daily_close_pair(market, lookback)
        return pair[0] / pair[1] - 1.0 if pair is not None else 0.0

    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            self.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("Momentum decision observations belong to another actor or tick")
        parameters = {p.asset_id: p for p in participant_view.momentum_parameters}
        # The publisher preserves the agent's subscription order, not the set
        # traversal order of gateway.asset_ids.
        views = {asset_id: market_views[asset_id] for asset_id in parameters}
        self._decide(
            current_time=gateway.tick,
            day=gateway.day,
            markets=views,
            positions={p.asset_id: p.quantity for p in participant_view.positions},
            parameters=parameters,
            gateway=gateway,
        )

    def _decide(
        self, *, current_time, day, markets, positions, parameters=None, gateway=None
    ) -> None:
        for asset_id, market in markets.items():
            if market.instrument_class == "index":
                # TODO: it just should check whether the instrument is tradable
                continue

            if random_value(self, purpose="activity", asset_id=asset_id) >= self.lam:
                continue

            current_price = float(market.last_traded_price)
            mode = self.configuration.get("momentum_mode", "intraday")

            if gateway is not None:
                observation = parameters[asset_id]
                if mode == "daily":
                    pair = observation.daily_closes
                    momentum = pair[0] / pair[1] - 1.0 if pair is not None else 0.0
                else:
                    previous_price = observation.previous_close
                    if previous_price is None or previous_price <= 0:
                        continue
                    momentum = current_price / previous_price - 1.0
            elif mode == "daily":
                momentum = self.get_daily_momentum(market, lookback=self.daily_lookback)
            else:
                if current_time < self.period:
                    continue

                previous = market.traded_prices.get(current_time - self.period)

                if previous is None:
                    continue

                previous_price = float(previous["close"])

                if previous_price <= 0:
                    continue

                momentum = current_price / previous_price - 1.0

            if momentum > self.threshold:
                side = BUY
            elif momentum < -self.threshold:
                side = SELL
            else:
                continue

            position = positions[asset_id]

            # Genuine maximum net position, allowing short positions.
            capacity = self.q_max - position if side == BUY else self.q_max + position

            if capacity <= 0:
                continue

            mean_volume = (
                parameters[asset_id].mean_order_quantity
                if gateway is not None
                else self.get_order_mean_volume(
                    asset_id, fallback=float(self.configuration.get("mean_volume", 300))
                )
            )
            if mean_volume is None:
                raise RuntimeError("Missing momentum order-size observation")

            quantity = min(
                max(
                    1, int(poisson(self, mean_volume, purpose="order_quantity", asset_id=asset_id))
                ),
                capacity,
            )

            if gateway is not None:
                opposing = market.best_ask if side == BUY else market.best_bid
            elif side == BUY:
                opposing = market.order_book.get_best_ask()
            else:
                opposing = market.order_book.get_best_bid()

            if opposing is None or not math.isfinite(float(opposing)):
                continue

            aggression = float(self.configuration.get("aggression", 0.003))

            if side == BUY:
                limit = float(opposing) + current_price * aggression
            else:
                limit = max(0.01, float(opposing) - current_price * aggression)

            if not math.isfinite(limit) or Price(limit) <= 0:
                self.logger.warning(
                    f"Momentum invalid price: "
                    f"asset={asset_id}, "
                    f"time={current_time}, "
                    f"side={side}, "
                    f"last={current_price}, "
                    f"opposing={opposing}, "
                    f"aggression={aggression}, "
                    f"limit={limit}"
                )
                continue

            if not math.isfinite(limit) or limit <= 0:
                continue

            order_price = Price(limit)

            # Validate after tick-size rounding.
            if order_price <= 0:
                continue

            if gateway is not None:
                gateway.cancel_all(
                    asset_id=asset_id,
                    request_id="withdraw-old-quotes",
                    resting_before_tick=current_time,
                )
                gateway.submit_order(
                    asset_id=asset_id,
                    order_id=self.next_order_id(),
                    price=order_price,
                    quantity=int(quantity),
                    order_type=side,
                    valid_until=current_time + 3,
                )
                continue

            market.withdraw_all(agent_id=self.agent_id)
            market.add_orders(
                [
                    Order(
                        order_id=self.next_order_id(),
                        price=order_price,
                        quantity=quantity,
                        agent_id=self.agent_id,
                        day=day,
                        time=current_time,
                        order_type=side,
                        asset_id=asset_id,
                        valid_until=current_time + 3,
                    )
                ]
            )

    def get_pos_value(self) -> float:
        # TODO: wtf is this function for?
        return 0

    def __str__(self):
        return f"Momentum_{self.agent_id}"
