from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.rng import choice, poisson, random_value
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.gateway.messages import OrderInstruction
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
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView
    from marketsim.market.security import Security


class WashTradingAgent(Agent):
    decision_configuration_fields = Agent.decision_configuration_fields + (
        "lam",
        "manipulation_period_end",
        "manipulation_period_start",
        "manipulation_side",
        "manipulation_type",
        "mean_volume",
        "q_max",
        "spread",
    )
    decision_state_fields = Agent.decision_state_fields + ("price_to_reach", "quantity")

    requires_pool_positions = True

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.SCENARIO_SIGNALS),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "WashTraders",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ):
        default_configuration = {
            "q_max": 1000,
            "lam": 0.5,
            "pool_id": 0,
            "mean_volume": 5.0,
            "manipulation_period_start": 10,
            "manipulation_period_end": 30,
            "manipulation_type": "PUSH_DOWN",
            "manipulation_side": "BUY",
            "spread": Price(0.8),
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

        self.q_max = final_configuration["q_max"]
        self.lam = final_configuration[
            "lam"
        ]  # yet not used - probably used in the non-manipulation period
        self.pool_id = final_configuration["pool_id"]
        # self.manipulation_boundaries =
        # configuration["manipulation_boundaries # what if several such periods? maybe list of dicts?
        self.mean_volume = final_configuration["mean_volume"]
        self.manipulation_period_start = final_configuration["manipulation_period_start"]
        self.manipulation_period_end = final_configuration["manipulation_period_end"]
        self.manipulation_type = final_configuration["manipulation_type"]
        self.manipulation_side = final_configuration["manipulation_side"]
        self.spread = final_configuration["spread"]

        # specific for this (WashTrading) type:
        # TODO: set it for all markets
        self.price_to_reach = markets[0].last_traded_price
        self.quantity = 0

        # info about partner in crime:   - Wash Trading counterparty
        self.wt_counterparty = None
        self.wt_pool = None  # TODO: or better use the WashTradingPool object?

    def get_id(self) -> int:
        return self.agent_id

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
        # TODO: parameters per each market
        # period = self.manipulation_boundaries["manipulation_period"]
        length = (
            self.manipulation_period_end - self.manipulation_period_start
        )  # let' make it kiss (keep it silly simple)
        for asset_id, market in markets.items():
            orders = []
            # TODO: they should not manipulate in the same day times every day :)
            if self.manipulation_period_start <= current_time <= self.manipulation_period_end:
                # so act as designed

                # if q_max almost reached we could try to push more with spread?
                if self.lam > random_value(
                    self, purpose="manipulation_activity", asset_id=asset_id
                ):
                    # but then this method is easy to find out
                    # TODO: if the position is heavily unbalanced set more aggressive price, too
                    if current_time % 3 == 1:
                        # in odd time ticks calculate volume & price and make order of one side
                        if gateway is None:
                            market.withdraw_all(agent_id=self.agent_id)
                        else:
                            gateway.cancel_all(
                                asset_id=asset_id,
                                request_id="withdraw-old-quotes",
                                resting_before_tick=current_time,
                            )

                        if self.manipulation_type == "PULL_UP":
                            self.quantity = int(
                                (self.q_max - abs(positions[asset_id])) / (length * self.lam)
                            )
                            if gateway is not None and self.quantity <= 0:
                                continue
                            # TODO: check if this liquidity check gives the reached or exceeded volumes (what happens on boundaries)
                            self.price_to_reach = market.order_book.get_ask_at_volume(
                                self.quantity / 4
                            )  # + Price(0.01)

                            if not math.isfinite(self.price_to_reach):
                                self.price_to_reach = market.last_traded_price + Price(0.5)

                            if self.manipulation_side == "BUY":
                                if self.price_to_reach > 0 and self.quantity > 0:
                                    order = order_class(
                                        order_id=self.next_order_id(),
                                        price=self.price_to_reach,
                                        quantity=int(self.quantity),
                                        agent_id=self.agent_id,
                                        asset_id=asset_id,
                                        day=day,
                                        time=current_time,
                                        order_type=1 if self.manipulation_side == "BUY" else -1,
                                    )
                                    orders.append(order)
                                    if gateway is None:
                                        market.add_orders(orders)
                                    else:
                                        for instruction in orders:
                                            gateway.submit(instruction)
                                    return
                            else:
                                self.price_to_reach = max(
                                    self.price_to_reach - Price(0.01), Price(0.01)
                                )

                        elif self.manipulation_type == "PUSH_DOWN":
                            self.quantity = int(
                                (self.q_max - abs(positions[asset_id])) / (length * self.lam)
                            )
                            if gateway is not None and self.quantity <= 0:
                                continue
                            self.price_to_reach = market.order_book.get_bid_at_volume(
                                self.quantity / 4
                            )
                            # TODO: add also a memory what price we set in the previous step (and was the order executed?)
                            # TODO: and matched with the other side of the WT or just MM or Noise?
                            if math.isfinite(self.price_to_reach):
                                self.price_to_reach = self.price_to_reach  # - Price(0.01)
                            else:
                                self.price_to_reach = max(
                                    market.last_traded_price - Price(0.5), Price(0.01)
                                )

                            if self.manipulation_side == "BUY":
                                self.price_to_reach = self.price_to_reach + Price(0.01)
                            else:
                                if self.price_to_reach > 0 and self.quantity > 0:
                                    order = order_class(
                                        order_id=self.next_order_id(),
                                        price=self.price_to_reach,
                                        quantity=int(self.quantity),
                                        agent_id=self.agent_id,
                                        asset_id=asset_id,
                                        day=day,
                                        time=current_time,
                                        order_type=1 if self.manipulation_side == "BUY" else -1,
                                    )
                                    orders.append(order)
                                    if gateway is None:
                                        market.add_orders(orders)
                                    else:
                                        for instruction in orders:
                                            gateway.submit(instruction)
                                    return

                        else:
                            raise ValueError(f"Invalid manipulation type {self.manipulation_type}.")
                    elif current_time % 3 == 2:
                        # in even time ticks (2/3) place the other side order, use price and volume calculated in previous step
                        if self.manipulation_type == "PULL_UP":
                            if self.manipulation_side == "BUY":
                                self.quantity = 0
                            else:
                                if self.price_to_reach > 0 and self.quantity > 0:
                                    order = order_class(
                                        order_id=self.next_order_id(),
                                        price=self.price_to_reach,
                                        quantity=int(self.quantity),
                                        agent_id=self.agent_id,
                                        asset_id=asset_id,
                                        day=day,
                                        time=current_time,
                                        order_type=1 if self.manipulation_side == "BUY" else -1,
                                    )
                                    orders.append(order)

                        elif self.manipulation_type == "PUSH_DOWN":
                            if self.manipulation_side == "SELL":
                                self.quantity = 0
                            else:
                                if self.price_to_reach > 0 and self.quantity > 0:
                                    order = order_class(
                                        order_id=self.next_order_id(),
                                        price=self.price_to_reach,
                                        quantity=int(self.quantity),
                                        agent_id=self.agent_id,
                                        asset_id=asset_id,
                                        day=day,
                                        time=current_time,
                                        order_type=1 if self.manipulation_side == "BUY" else -1,
                                    )
                                    orders.append(order)

                        else:
                            raise ValueError(f"Invalid manipulation type {self.manipulation_type}")
                    else:
                        self.logger.info(f"WT waiting turn in time {current_time}.")

            else:
                # TODO: be a normal ZI agent :)  (sometimes smoothly align position using PVs)
                if random_value(self, purpose="activity", asset_id=asset_id) < self.lam:
                    # but if we are after washtrading then let's try to rebalance as much as we can
                    # so let only one side of the orders
                    if current_time < self.manipulation_period_start:
                        side = choice(self, [BUY, SELL], purpose="order_side", asset_id=asset_id)
                        quantity = (
                            poisson(
                                self,
                                lam=self.mean_volume,
                                purpose="order_quantity",
                                asset_id=asset_id,
                            )
                            if abs(positions[asset_id]) < self.q_max
                            else 1
                        )
                    else:
                        # so we are after the manipulation period - let's just rebalance here
                        side = 1 if self.manipulation_side == "BUY" else -1
                        # but how not to exceed the q_max? - like this:   # but we don't know how many steps are left
                        # till the end of the simulation, it should depend on the momentary liquidity

                        # taking into account the total position of the WT pool
                        pool_position = (
                            inputs[asset_id].pool_position
                            if gateway is not None
                            else self.wt_pool.get_position(asset_id=asset_id)
                        )
                        if pool_position is None:
                            raise RuntimeError("Missing authorized simulated pool position")
                        quantity = 0
                        if pool_position > 10:
                            if side == SELL:
                                quantity = int(
                                    (self.q_max - abs(positions[asset_id]))
                                    * (
                                        0.5
                                        + 0.5
                                        * random_value(
                                            self, purpose="rebalance_quantity", asset_id=asset_id
                                        )
                                    )
                                    / length
                                )
                        if pool_position < 10:
                            if side == BUY:
                                quantity = int(
                                    (self.q_max - abs(positions[asset_id]))
                                    * (
                                        0.5
                                        + 0.5
                                        * random_value(
                                            self, purpose="rebalance_quantity", asset_id=asset_id
                                        )
                                    )
                                    / length
                                )

                    spread = self.spread  # maybe some other spread should be put here
                    # TODO: some rebalance spread parameter?
                    price = market.last_traded_price + Price(
                        0.05
                        * spread
                        * (random_value(self, purpose="price_offset", asset_id=asset_id) - 0.5)
                    )

                    if price > 0 and quantity > 0:
                        order = order_class(
                            order_id=self.next_order_id(),
                            price=price,
                            quantity=int(quantity),
                            agent_id=self.agent_id,
                            asset_id=asset_id,
                            day=day,
                            time=current_time,
                            order_type=int(side),
                        )
                        orders.append(order)
            if gateway is None:
                market.add_orders(orders)
            else:
                for instruction in orders:
                    gateway.submit(instruction)

    def __str__(self):
        return f"WT_{self.pool_id}_{self.agent_id}"

    def reset(self):
        self.position = 0
        # self.cash = 0

    def get_pos_value(self) -> float:
        return 0

    def set_wt_pool(self, wt_pool: WashTradingPool):
        self.wt_pool = wt_pool


class WashTradingPool:
    def __init__(self, *, buy_pool: list, sell_pool: list):
        # manipulation_type: str, manipulation_start: int, manipulation_end: int):
        # TODO: maybe we could store a reciprocal hook in each of those agents in the pool so that they can
        # check the balance of each other and push their position towards equilibrium?
        # self.market = market
        # self.id = pool_id
        # self.type = manipulation_type # 'PULL_UP' or 'PUSH_DOWN'
        # self.manipulation_start = manipulation_start # tau_1, manipulation starts here
        # self.manipulation_end = manipulation_end # tau_2, manipulation ends here
        self.buy_pool = buy_pool
        self.sell_pool = sell_pool

    def get_id(self) -> int:
        return self.id

    def manipulation_start(self):
        # send signal to all agents in the pool
        pass

    def get_position(self, *, asset_id: int) -> int:
        position = 0
        for agent in self.buy_pool:
            position += agent.position[asset_id]
        for agent in self.sell_pool:
            position += agent.position[asset_id]

        return position
