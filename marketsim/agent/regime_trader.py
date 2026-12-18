"""Regime-switching trader with optional fundamental-gap price discovery."""

from __future__ import annotations

import math
import random  # noqa: F401 - legacy test patch target
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: F401 - legacy test patch target

from marketsim.agent.agent import Agent
from marketsim.agent.helpers.rng import current_logical_time, poisson, random_value
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.messages import OrderInstruction
from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.utils.seed import PurposeStreams
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from collections.abc import Mapping

    from marketsim.market import FXRateProvider
    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.instruments.security import Security
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class RegimeTraderAgent(Agent):
    """Cross the spread using shared sentiment or optional fundamental gaps.

    Default configuration retains the original shared-sentiment strategy.
    With fundamental_price_discovery enabled, stocks with a calibrated
    fundamental process use the log gap to choose direction and intensity.
    """

    requires_regime_inputs = True

    def information_requirements(self) -> tuple[ObservationRequest, ...]:
        return (ObservationRequest(ObservationChannel.SCENARIO_SIGNALS),)

    def __init__(
        self,
        *,
        markets: list[Security | InstrumentLifecycleView],
        repository,
        configuration: dict | None = None,
        group: str = "Regime",
        output_dir: Path | str = "tmp",
        fx_rate_provider: FXRateProvider | None = None,
    ) -> None:
        defaults = {
            "lam": 0.20,
            "mean_volume": 120,
            "regime_switch_probability": 0.002,
            "bullish_probability": 0.45,
            "bearish_probability": 0.45,
            "aggression_ticks": 5,
            "tick_size": 0.01,
            "validity_period": 2,
            "max_position": 5000,
            "initial_cash": {"PLN": 2_000_000},
            "fundamental_price_discovery": False,
            "fundamental_gap_threshold": 0.002,
            "fundamental_gap_sensitivity": 25.0,
            "fundamental_max_activity_multiplier": 3.0,
            "fundamental_max_size_multiplier": 3.0,
        }
        cfg = defaults | (configuration or {})
        if not 0 <= cfg["lam"] <= 1:
            raise ValueError("lam must be between 0 and 1")
        if not 0 <= cfg["regime_switch_probability"] <= 1:
            raise ValueError("regime_switch_probability must be between 0 and 1")
        if (
            cfg["bullish_probability"] < 0
            or cfg["bearish_probability"] < 0
            or cfg["bullish_probability"] + cfg["bearish_probability"] > 1
        ):
            raise ValueError("Invalid regime probabilities")
        if cfg["mean_volume"] <= 0 or cfg["tick_size"] <= 0 or cfg["aggression_ticks"] < 0:
            raise ValueError("Order parameters must be positive")
        if cfg["validity_period"] < 1 or cfg["max_position"] < 1:
            raise ValueError("Invalid order lifetime or position limit")
        if (
            not math.isfinite(float(cfg["fundamental_gap_threshold"]))
            or cfg["fundamental_gap_threshold"] < 0
            or not math.isfinite(float(cfg["fundamental_gap_sensitivity"]))
            or cfg["fundamental_gap_sensitivity"] <= 0
            or not math.isfinite(float(cfg["fundamental_max_activity_multiplier"]))
            or cfg["fundamental_max_activity_multiplier"] < 1
            or not math.isfinite(float(cfg["fundamental_max_size_multiplier"]))
            or cfg["fundamental_max_size_multiplier"] < 1
        ):
            raise ValueError("Invalid fundamental price-discovery parameters")
        super().__init__(
            markets=markets,
            repository=repository,
            configuration=cfg,
            group=group,
            output_dir=output_dir,
            fx_rate_provider=fx_rate_provider,
        )

    def get_id(self) -> int:
        return self.agent_id

    def _sentiment_owner(self, market):
        # Shared sentiment belongs to the market, never the first acting agent.
        if isinstance(getattr(market, "rng_streams", None), PurposeStreams):
            return market
        return self  # standalone fixtures

    def _draw_regime(self, market=None, *, slot: str = "transition") -> int:
        return StrategyInputsPublisher.draw_sentiment(
            rng_owner=self._sentiment_owner(market),
            asset_id=getattr(market, "asset_id", None),
            configuration=self.configuration,
            slot=slot,
        )

    @classmethod
    def prepare_market_sentiment(
        cls,
        market: Security,
        *,
        current_time: int,
        participants: tuple[Agent, ...] | None = None,
    ) -> None:
        """Resolve one market-level sentiment process before strategy dispatch."""
        TickContext.require(TickPhase.PREPARATION, asset_id=market.asset_id, tick=current_time)
        if market.status != "active" or not market.is_tradable:
            return
        users = [
            agent
            for agent in (market.agents.values() if participants is None else participants)
            if isinstance(agent, cls) and agent._fundamental_signal(market) is None
        ]
        if not users:
            return
        # All consumers of one market process must agree on its parameters.
        # Never let the first dispatched agent silently choose them.
        keys = ("regime_switch_probability", "bullish_probability", "bearish_probability")
        owner = min(users, key=lambda agent: agent.agent_id)
        expected = tuple(owner.configuration[key] for key in keys)
        if any(tuple(agent.configuration[key] for key in keys) != expected for agent in users):
            raise ValueError(
                f"Conflicting shared sentiment parameters for market {market.asset_id}"
            )
        owner._advance_market_regime(market, current_time)

    def _market_regime(self, market, current_time: int) -> int:
        context = TickContext.current()
        if context is not None:
            TickContext.require_owner(self.agent_id, tick=current_time)
            state = getattr(market, "regime_sentiment", None)
            if state is None or (state.get("day"), state["tick"]) != (context.day, context.tick):
                raise RuntimeError("Market sentiment was not prepared before decisions")
            return state["regime"]
        # Standalone strategy fixtures preserve their original behavior.
        return self._advance_market_regime(market, current_time)

    def _advance_market_regime(self, market, current_time: int) -> int:
        TickContext.require(TickPhase.PREPARATION, asset_id=market.asset_id, tick=current_time)
        address = current_logical_time()
        day = address[0] if address is not None else getattr(self, "current_day", 0)
        if address is not None and address[1] != current_time:
            raise ValueError("Sentiment tick disagrees with logical RNG clock")
        state = getattr(market, "regime_sentiment", None)
        if state is None:
            state = {
                "day": None,
                "tick": None,
                "regime": self._draw_regime(market, slot="initial"),
            }
            market.regime_sentiment = state
        if (state.get("day"), state["tick"]) != (day, current_time):
            if (
                random_value(
                    self._sentiment_owner(market),
                    purpose="sentiment_switch",
                    asset_id=market.asset_id,
                )
                < self.configuration["regime_switch_probability"]
            ):
                state["regime"] = self._draw_regime(market, slot="transition")
            state["day"] = day
            state["tick"] = current_time
        return state["regime"]

    def _fundamental_signal(self, market) -> tuple[int, float] | None:
        """Return (direction, normalized gap strength), or None for legacy mode."""
        if not self.configuration["fundamental_price_discovery"]:
            return None
        regime = getattr(self, "fundamental_return_regime", None)
        if regime is None or market.instrument_class != "stock":
            return None
        symbol = str(market.symbol).upper()
        if symbol not in regime.symbols:
            return None
        initial = getattr(self, "fundamental_initial_prices", {}).get(symbol)
        if initial is None:
            return None
        traded = float(market.last_traded_price)
        fundamental = float(regime.value(self.current_day, symbol, float(initial)))
        if not (
            math.isfinite(traded) and traded > 0 and math.isfinite(fundamental) and fundamental > 0
        ):
            return (0, 0.0)
        gap = math.log(fundamental / traded)
        excess = max(0.0, abs(gap) - float(self.configuration["fundamental_gap_threshold"]))
        if excess <= 0:
            return (0, 0.0)
        strength = excess * float(self.configuration["fundamental_gap_sensitivity"])
        return (BUY if gap > 0 else SELL, strength)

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
        cfg = self.configuration
        for asset_id, market in markets.items():
            if market.instrument_class == "index" or (
                TickContext.current() is not None and market.status != "active"
            ):
                continue
            observation = inputs[asset_id] if gateway is not None else None
            signal = (
                observation.fundamental_signal
                if observation is not None
                else self._fundamental_signal(market)
            )
            if signal is None:
                regime = (
                    observation.sentiment
                    if observation is not None
                    else self._market_regime(market, current_time)
                )
                if regime is None:
                    raise RuntimeError("Missing prepared sentiment")
                activity = float(cfg["lam"])
                size_multiplier = 1.0
            else:
                regime, strength = signal
                activity = min(
                    1.0,
                    float(cfg["lam"])
                    * min(float(cfg["fundamental_max_activity_multiplier"]), 1.0 + strength),
                )
                size_multiplier = min(float(cfg["fundamental_max_size_multiplier"]), 1.0 + strength)
            if regime == 0 or random_value(self, purpose="activity", asset_id=asset_id) >= activity:
                continue
            position = positions[asset_id]
            max_position = int(cfg["max_position"])
            capacity = max_position - position if regime == BUY else max_position + position
            if capacity <= 0:
                continue
            mean_volume = (
                observation.mean_order_quantity
                if observation is not None
                else self.get_order_mean_volume(asset_id, fallback=float(cfg["mean_volume"]))
            )
            if mean_volume is None:
                raise RuntimeError("Missing calibrated regime order size")
            draw = poisson(
                self,
                mean_volume * size_multiplier,
                purpose="order_quantity",
                asset_id=asset_id,
            )
            quantity = min(max(1, int(draw)), capacity)
            opposing = (
                market.order_book.get_best_ask()
                if regime == BUY
                else market.order_book.get_best_bid()
            )
            if opposing is None or not math.isfinite(float(opposing)):
                continue
            offset = float(cfg["aggression_ticks"]) * float(cfg["tick_size"])
            limit = float(opposing) + offset if regime == BUY else float(opposing) - offset
            if (
                not math.isfinite(limit)
                or limit <= 0
                or (gateway is not None and Price(limit) <= 0)
            ):
                continue
            if regime == BUY and Price(limit) < Price(opposing):
                raise AssertionError("Regime BUY limit below opposing ask")
            if regime == SELL and Price(limit) > Price(opposing):
                raise AssertionError("Regime SELL limit above opposing bid")
            order = order_class(
                order_id=self.next_order_id(),
                price=Price(limit),
                quantity=int(quantity),
                agent_id=self.agent_id,
                day=day,
                time=current_time,
                order_type=int(regime),
                asset_id=asset_id,
                valid_until=current_time + int(cfg["validity_period"]),
            )
            if gateway is None:
                market.add_orders([order])
            else:
                gateway.submit(order)

    def get_pos_value(self):
        return (
            sum(
                (
                    market.last_traded_price * self.position[asset_id]
                    for asset_id, market in self.markets.items()
                ),
                Price(0),
            )
            + self.get_cash_balance()
        )

    def __str__(self) -> str:
        return f"Regime_{self.agent_id}"
