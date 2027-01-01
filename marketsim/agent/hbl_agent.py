from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.agent.helpers.hbl_optimizer import HBLPriceOptimizer
from marketsim.agent.helpers.rng import choice, random_value
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.order_flow_view import OrderFlowView
from marketsim.market.market_data.participant_view import ParticipantView
from marketsim.market.price import Price
from marketsim.market.private_values.private_values import PrivateValues
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from database.connectors.duckdb_storage import Repository

    from marketsim.market.instruments.security import Security


class HBLAgent(Agent):
    """Historical belief learner driven by completed anonymous order flow."""

    decision_workload_hint: int = 470

    decision_configuration_fields = Agent.decision_configuration_fields + (
        "L",
        "buy_half_shade",
        "buy_upper_mid_shade",
        "grace_period",
        "q_max",
        "sell_half_shade",
        "sell_upper_mid_shade",
        "shade",
    )
    decision_state_fields = Agent.decision_state_fields + ("pv",)

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (
            ObservationRequest(ObservationChannel.ORDER_FLOW, lookback=self.L),
            ObservationRequest(
                ObservationChannel.HBL_EVIDENCE,
                lookback=self.L,
                grace_period=self.grace_period,
            ),
        )

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository: Repository,
        configuration: dict | None = None,
        group: str = "HBL",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        default_configuration = {
            "q_max": 1000,
            "shade": [0.1, 0.2],
            "L": 25,
            "pv_var": 0.4,
            "arrival_rate": 0.4,
            "pv": None,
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

        if final_configuration["pv"] is not None:
            self.pv = final_configuration["pv"]
        else:
            self.pv = PrivateValues(
                final_configuration["q_max"], float(final_configuration["pv_var"])
            )
        self.shade = final_configuration["shade"]
        self.L = final_configuration["L"]
        arrival_rate = float(final_configuration["arrival_rate"])
        if type(self.L) is not int or self.L <= 0:
            raise ValueError("HBL L must be a positive execution count")
        if not math.isfinite(arrival_rate) or arrival_rate <= 0:
            raise ValueError("HBL arrival_rate must be positive and finite")
        self.grace_period = 1 / arrival_rate

        # spoofing accuracy mid point
        self.buy_upper_mid_shade = 99 / 100  # can be tuned based on order pricing distribution
        self.buy_half_shade = 1 / 2
        self.sell_half_shade = 1 / 2
        self.sell_upper_mid_shade = 99 / 100
        self.prices_before_spoofer = []
        self.prices_after_spoofer = []
        self.sell_before_spoofer = []
        self.sell_after_spoofer = []
        self.sell_count = [0, 0]
        self.buy_count = [0, 0]

        self.q_max = final_configuration["q_max"]
        self.pv_var = final_configuration["pv_var"]

    def get_id(self) -> int:
        return self.agent_id

    def _optimal_price(
        self,
        *,
        side: int,
        flow: OrderFlowView,
        estimate: Decimal,
        position: int,
        best_bid: Decimal | float,
        best_ask: Decimal | float,
        belief: HistoricalBelief | None = None,
    ) -> tuple[Price | float, float] | None:
        optimizer = HBLPriceOptimizer(
            buy_upper_mid_shade=self.buy_upper_mid_shade,
            buy_half_shade=self.buy_half_shade,
            sell_upper_mid_shade=self.sell_upper_mid_shade,
            sell_half_shade=self.sell_half_shade,
        )
        return optimizer.optimize(
            side=side,
            flow=flow,
            estimate=Price(estimate),
            private_value=self.pv.value_for_exchange(position, side, asset_id=flow.asset_id),
            best_buy=float(best_bid),
            best_ask=float(best_ask),
            grace_period=self.grace_period,
            belief=belief,
        )

    def determine_optimal_price(
        self, side: int, current_time: int, asset_id: int
    ) -> tuple[Price | float, float] | None:
        """Standalone compatibility; managed decisions supply detached inputs."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed HBL optimization requires detached order flow")
        market = self.markets[asset_id]
        flow = OrderFlowPublisher.capture(
            market, day=self.current_day, tick=current_time, lookback=self.L
        )
        bid = market.order_book.get_best_bid()
        ask = market.order_book.get_best_ask()
        if bid is None or ask is None:
            return None
        return self._optimal_price(
            side=side,
            flow=flow,
            estimate=market.last_traded_price,
            position=self.position[asset_id],
            best_bid=bid,
            best_ask=ask,
        )

    def _quote(
        self,
        *,
        side: int,
        asset_id: int,
        estimate: Decimal,
        position: int,
        optimum: tuple[Price | float, float] | None,
    ) -> tuple[Price, int] | None:
        """Shared HBL/ZI fallback pricing and quantity, before ID allocation."""
        if optimum is not None:
            price, surplus = optimum
            self.logger.info(f"HBL opt_price, opt_price_est_surplus: {price}, {surplus}")
            quantity = max(int(self.q_max / 10), 1)
        else:
            valuation_offset = (self.shade[1] - self.shade[0]) * random_value(
                self, purpose="price_offset", asset_id=asset_id
            ) + self.shade[0]
            offset = (
                self.pv.value_for_exchange(position, side, asset_id=asset_id)
                - side * valuation_offset
            )
            if not math.isfinite(float(offset)):
                return None
            price = Price(estimate) + Price(offset)
            quantity = 1
        if not math.isfinite(float(price)):
            return None
        price = Price(price)
        if price <= 0:
            self.logger.debug(
                "Skipping non-positive HBL quote: asset_id={}, side={}, price={}",
                asset_id,
                side,
                price,
            )
            return None
        return price, quantity

    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Use settled public observations and our private inventory only."""
        if (participant_view.agent_id, participant_view.day, participant_view.tick) != (
            gateway.agent_id,
            gateway.day,
            gateway.tick,
        ) or gateway.agent_id != self.agent_id:
            raise RuntimeError("HBL observations disagree with the decision identity")
        positions = {p.asset_id: p.quantity for p in participant_view.positions}
        evidence_by_asset = {item.asset_id: item for item in participant_view.hbl_evidence}
        if len(evidence_by_asset) != len(participant_view.hbl_evidence) or not set(
            evidence_by_asset
        ).issubset(flow.asset_id for flow in participant_view.order_flow):
            raise ValueError("Unexpected shared HBL evidence")
        for flow in participant_view.order_flow:
            asset_id = flow.asset_id
            market = market_views[asset_id]
            if asset_id not in gateway.asset_ids or not market.is_tradable:
                raise RuntimeError("Unauthorized HBL observation")
            if (flow.day, flow.tick) != (gateway.day, gateway.tick) or (
                market.day,
                market.tick,
            ) != (gateway.day, gateway.tick):
                raise RuntimeError("Stale HBL observation")
            evidence = evidence_by_asset.get(asset_id)
            if evidence is not None:
                evidence.require_flow(flow, lookback=self.L, grace_period=self.grace_period)
            side = choice(self, [BUY, SELL], purpose="order_side", asset_id=asset_id)
            position = positions.get(asset_id, 0)
            optimum = None
            if (
                flow.execution_count >= self.L
                and market.best_bid is not None
                and market.best_ask is not None
            ):
                optimum = self._optimal_price(
                    side=side,
                    flow=flow,
                    estimate=market.last_traded_price,
                    position=position,
                    best_bid=market.best_bid,
                    best_ask=market.best_ask,
                    belief=evidence.belief if evidence is not None else None,
                )
            quote = self._quote(
                side=side,
                asset_id=asset_id,
                estimate=market.last_traded_price,
                position=position,
                optimum=optimum,
            )
            if quote is not None:
                price, quantity = quote
                gateway.submit_order(
                    asset_id=asset_id,
                    order_id=self.next_order_id(),
                    order_type=side,
                    price=price,
                    quantity=quantity,
                )

    def __str__(self) -> str:
        return f"HBL{self.agent_id}"

    def reset(self) -> None:
        self.position = 0
        self._cash = 0
        self.pv = PrivateValues(self.q_max, self.pv_var)

    def get_pos_value(self) -> float:
        return self.pv.value_at_position(self.position)
