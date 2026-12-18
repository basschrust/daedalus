from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.rng import choice
from marketsim.market import FXRateProvider, Price
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.messages import OrderInstruction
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
    from marketsim.market.security import Security


class SpoofingAgent(Agent):
    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.SCENARIO_SIGNALS),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "Spoofers",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ):
        default_configuration = {
            "q_max": 1000,
            "pv_var": 0.2,
            "order_size": 10,
            "spoofing_size": 15000,
            # "normalizers": dict,
            "normalizers": {"fundamental": 100.0, "invt": 12, "cash": 1000000},
            # spoofing_times: list[int] | None
            "spoofing_times": [23, 67],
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

        if final_configuration["pv_var"] is not None:
            self.pv = final_configuration["pv_var"]
        else:
            self.pv = PrivateValues(
                final_configuration["q_max"], float(final_configuration["pv_var"])
            )
        self.spoofing_size = final_configuration["spoofing_size"]
        self.order_size = final_configuration["order_size"]
        self.last_value = 0  # value at last time step (liquidate all inventory)
        self.normalizers = final_configuration[
            "normalizers"
        ]  # A dictionary {"fundamental": float, "invt": float, "cash": float}
        self.spoofing_size = final_configuration["spoofing_size"]
        self.regular_order_size = final_configuration["order_size"]

        self.q_max = final_configuration["q_max"]
        self.pv_var = final_configuration["pv_var"]

        if final_configuration["spoofing_times"] is None:
            self.spoofing_times = [50, 1300, 2345, 3709]
        else:
            self.spoofing_times = final_configuration["spoofing_times"]

    def get_id(self) -> int:
        return self.agent_id

    def estimate_fundamental(self, asset_id: int):
        mean, r, T = self.markets[asset_id].get_info()
        t = self.markets[asset_id].get_time()
        val = self.markets[asset_id].get_fundamental_value()

        rho = (1 - r) ** (T - t)

        estimate = (1 - rho) * mean + rho * val
        # print(f'It is time {t} with final time {T} and I observed {val} and my estimate is {rho, estimate}')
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
            if current_time in self.spoofing_times:
                if gateway is None:
                    market.withdraw_all(agent_id=self.get_id())
                else:
                    gateway.cancel_all(
                        asset_id=asset_id,
                        request_id="withdraw-old-quotes",
                        resting_before_tick=current_time,
                    )
                spoof_side = choice(self, [-1, 1], purpose="spoof_side", asset_id=asset_id)

                # TODO - calculate them - we can inspect LOB (just like WTs)!
                if spoof_side == 1:
                    regular_order_price = market.last_traded_price + Price(0.4)
                    spoofing_order_price = market.last_traded_price - Price(0.01)
                else:
                    regular_order_price = market.last_traded_price - Price(0.4)
                    spoofing_order_price = market.last_traded_price + Price(0.01)
                    # TODO: make those prices configurable

                # TODO: we can make it a little more sophisticated! lol
                # 1. toss sides
                # 2. take action in some special time ticks (high or low volume? or defined tick numer)
                # 3. add valid_until field to the Order class and cancel each order which reaches this value
                # (cancel at the beginning of the step)

                # The gateway rejects nonpositive prices and quantities. A
                # malformed pair must not leave only one instruction buffered.
                if gateway is not None and (
                    Price(regular_order_price) <= 0
                    or Price(spoofing_order_price) <= 0
                    or not 0 < int(self.order_size) < 1 << 31
                    or not 0 < int(self.spoofing_size) < 1 << 31
                ):
                    continue

                # Regular order.
                # self.logger.info(f"Normalizers fundamental: {self.normalizers['fundamental'].__class__}")
                regular_order = order_class(
                    order_id=self.next_order_id(),
                    price=Price(
                        float(regular_order_price)
                    ),  # * float(self.normalizers["fundamental"])),
                    quantity=int(self.order_size),
                    agent_id=self.get_id(),
                    day=day,
                    time=current_time,
                    order_type=-int(spoof_side),
                    asset_id=asset_id,
                    valid_until=current_time + 100,
                )
                orders.append(regular_order)

                # Spoofing Order
                # TODO: we have to cancel the order very quickly, before it is executed!
                # TODO: but the traders to be tricked are HBL - so they have to trade some reasonable volume!
                spoofing_order = order_class(
                    order_id=self.next_order_id(),
                    price=Price(
                        float(spoofing_order_price)
                    ),  # * float(self.normalizers["fundamental"])),
                    quantity=int(self.spoofing_size),
                    agent_id=self.get_id(),
                    day=day,
                    time=current_time,
                    order_type=int(spoof_side),
                    asset_id=asset_id,
                    valid_until=current_time + 2,  # TODO: check, maybe +1 would be enough
                )
                orders.append(spoofing_order)

            if gateway is None:
                market.add_orders(orders)
            else:
                for order in orders:
                    gateway.submit(order)

    def __str__(self):
        return f"SP{self.agent_id}"

    def get_pos_value(self) -> float:
        return 0  # TODO: check self.pv.value_at_position(self.position)

    def reset(self):
        self.pv = PrivateValues(self.q_max, self.pv_var)
        self.position = 0
        # self.cash = 0
        self.last_value = 0
