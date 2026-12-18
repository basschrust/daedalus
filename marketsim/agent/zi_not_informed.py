from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.rng import choice, poisson, random_value
from marketsim.market import FXRateProvider, Price
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.messages import OrderInstruction
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.private_values.private_values import PrivateValues

if TYPE_CHECKING:
    from collections.abc import Mapping

    from database.connectors.duckdb_storage import Repository

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class ZIAgentNotInformed(Agent):
    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.SCENARIO_SIGNALS),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository: Repository,
        group: str = "ZINI",
        configuration: dict = None,
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        default_configuration = {
            "q_max": 1000,
            "shade": [0.1, 0.2],
            "pv_var": 0.1,
            "lam": 0.5,
            "eta": 1.0,
            "mean_volume": 5.0,
        }
        final_configuration = default_configuration | (
            configuration if configuration is not None else {}
        )
        super().__init__(
            markets=markets,
            repository=repository,
            group=group,
            configuration=final_configuration,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )
        # self.group = "ZINI"
        self.q_max = final_configuration.get("q_max")
        self.pv_var = final_configuration.get("pv_var")
        # print(f"q_max: {self.q_max}, pv_var: {self.pv_var}")
        self.pv = PrivateValues(self.q_max, float(self.pv_var))
        self.shade = final_configuration.get("shade")
        # print(f"shade: {self.shade}")
        self.eta = final_configuration.get("eta")
        self.lam = final_configuration.get("lam")  # activity parameter
        self.mean_volume = final_configuration["mean_volume"]

    def get_id(self) -> int:
        return self.agent_id

    def estimate_fundamental(self, current_time: int) -> Price:
        estimate = self.market.last_traded_price
        print(
            f"ZINI - It is time {current_time} with final I observed last traded price {estimate}, so my estimate is {estimate}"
        )
        return estimate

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
            raise RuntimeError("Decision observations belong to another actor or tick")
        inputs = {entry.asset_id: entry for entry in participant_view.strategy_inputs}
        views = {asset_id: market_views[asset_id] for asset_id in inputs}
        self._decide(
            current_time=gateway.tick,
            day=gateway.day,
            markets=views,
            positions={p.asset_id: p.quantity for p in participant_view.positions},
            inputs=inputs,
            gateway=gateway,
        )

    def _decide(self, *, current_time, day, markets, positions, inputs=None, gateway=None) -> None:
        order_class = Order if gateway is None else OrderInstruction
        for asset_id, market in markets.items():
            orders = []
            if random_value(self, purpose="activity", asset_id=asset_id) < self.lam:
                side = choice(self, [BUY, SELL], purpose="order_side", asset_id=asset_id)
                quantity = poisson(
                    self, lam=self.mean_volume, purpose="order_quantity", asset_id=asset_id
                )
                # quantity = 3 if side == BUY else 5 # just for tests - use prime numbers to check splittings properly

                # if estimate is None:
                #     estimate = Price(self.estimate_fundamental(current_time=current_time))
                # print(f"The estimate: {estimate}")
                # print(f"Private values: {self.pv.values}")
                estimate = market.last_traded_price
                spread = Decimal(self.shade[1] - self.shade[0])
                valuation_offset = Price(
                    spread * Decimal(random_value(self, purpose="price_offset", asset_id=asset_id))
                    + Decimal(self.shade[0])
                )

                # Cache private value lookup (avoid duplicate computation when eta != 1.0)
                pv_value = Price(self.pv.value_for_exchange(positions[asset_id], side))

                if side == BUY:
                    price = estimate + pv_value - valuation_offset
                    # AK: print(f"price: {price}, estimate: {estimate}, pv_value: {pv_value},  valuation_offset: {valuation_offset}")
                else:
                    price = estimate + pv_value + valuation_offset

                if self.eta != 1.0:
                    base_price = estimate + pv_value
                    best_price = (
                        market.order_book.get_best_ask()
                        if side == BUY
                        else market.order_book.get_best_bid()
                    )
                    # Snapshot book access uses +/-inf for an empty side.
                    # Do not subtract a float sentinel from a Decimal price.
                    if best_price is not None and math.isfinite(float(best_price)):
                        best_price = Price(best_price)
                        improvement = (
                            base_price - best_price if side == BUY else best_price - base_price
                        )
                        if improvement > Decimal(str(self.eta)) * valuation_offset:
                            price = best_price

                if gateway is not None and (quantity <= 0 or price <= 0 or Price(price) <= 0):
                    continue
                if price > 0:
                    order = order_class(
                        order_id=self.next_order_id(),
                        price=Price(price),
                        quantity=int(quantity),
                        agent_id=self.agent_id,
                        day=day,
                        time=current_time,
                        order_type=int(side),
                        asset_id=asset_id,
                    )
                    orders.append(order)
                else:
                    print(
                        f"Order not placed as calculated price was negative: {price}, q: {quantity}"
                    )

            if gateway is None:
                market.add_orders(orders)
            else:
                for order in orders:
                    gateway.submit(order)

    def __str__(self) -> str:
        return f"ZI_non_informed{self.agent_id}"
        # TODO: AK to info func: with PVs: {self.pv.values}'

    def get_pos_value(self) -> float:
        return self.pv.value_at_position(self.position)

    def reset(self) -> None:
        self.position = 0
        # self.cash = 0
        self.pv = PrivateValues(self.q_max, self.pv_var)
        self._order_counter = 0
