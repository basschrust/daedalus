"""Trusted preparation of actor-specific calibration values during dispatch.

Only opted-in strategies receive these detached scalars. No live market, agent,
registry, history frame, stochastic process or callback crosses the decision
boundary. Session-stable sizing inputs are cached on the owner, not globally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from marketsim.agent.helpers.fundamental_signal import fundamental_reference
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.participant_view import TradingParametersView
from marketsim.market.market_data.shared_observations import SharedObservations
from marketsim.utils.tick_phases import TickContext


@dataclass(frozen=True, slots=True)
class _DailyTradingParameters:
    mean_order_quantity: float | None
    volume_factor: float | None
    fundamental_price: float | None


class TradingParametersPublisher:
    """Prepare private calibration on the trusted side of the strategy interface."""

    @classmethod
    def capture(
        cls,
        agent,
        markets,
        market_views,
        *,
        asset_ids,
        day: int,
        tick: int,
        shared: SharedObservations | None = None,
    ) -> tuple[TradingParametersView, ...]:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Trading parameters require the owner's decision context")
        shared = shared if shared is not None else SharedObservations(day=day, tick=tick)
        shared.require_tick(day=day, tick=tick)
        cache_day, daily = getattr(agent, "_trading_parameters_cache", (None, {}))
        if cache_day != day:
            daily = {}
            agent._trading_parameters_cache = (day, daily)
        result = []
        # Preserve the original agent subscription order, even when gateway
        # authorization and market registration dictionaries use another order.
        for asset_id in agent.markets:
            if asset_id not in asset_ids:
                continue
            market, view = markets[asset_id], market_views[asset_id]
            if (view.day, view.tick) != (day, tick) or not view.is_tradable:
                raise RuntimeError("Trading parameters require a current authorized MarketView")
            if asset_id not in daily:
                daily[asset_id] = cls._daily(agent, market, day=day)
            calibration = daily[asset_id]
            kind = view.instrument_class
            group_size, group_slot = 1, 0
            if kind in ("future", "option"):
                group_size, group_slot = shared.group_allocation(
                    market, agent_id=agent.agent_id, group=agent.group
                )
            index_option = kind == "option" and (
                getattr(getattr(market, "underlying", None), "instrument_class", None) == "index"
            )
            active_otm_policy = kind == "option" and (
                float(agent.configuration["option_otm_activity_strength"]) > 0
                or float(agent.configuration["option_otm_size_strength"]) > 0
            )
            result.append(
                TradingParametersView(
                    asset_id=asset_id,
                    group_size=group_size,
                    group_slot=group_slot,
                    mean_order_quantity=calibration.mean_order_quantity,
                    price_std=cls._price_std(agent, view),
                    volume_factor=calibration.volume_factor,
                    fundamental_price=calibration.fundamental_price,
                    index_option_flow=index_option,
                    option_otm_distance=shared.otm_distance(market) if active_otm_policy else 0.0,
                )
            )
        return tuple(result)

    @staticmethod
    def _daily(agent, market, *, day: int) -> _DailyTradingParameters:
        asset_id, kind = market.asset_id, market.instrument_class
        mean = None
        if kind not in ("future", "option") and float(agent.lam) > 0:
            # Reuse the exact existing historical-volume and coverage calibration.
            # This trusted adapter is transitional until base Agent settlement /
            # historical-knowledge access is separated in the final migration.
            mean = agent.get_order_mean_volume(asset_id, fallback=agent.mean_volume)
            if not math.isfinite(mean) or mean <= 0:
                mean = float(agent.mean_volume)
            mean = float(mean * agent.get_order_volume_multiplier(asset_id))
        volume_factor = None
        regime = getattr(agent, "volume_regime", None)
        if regime is not None and (
            kind == "stock"
            or (
                kind == "future"
                and agent.future_historical_volume.get(asset_id) is not None
                and "future_lam_multiplier" not in agent.future_explicit_limits
                and agent.configuration.get("volume_fraction") is not None
            )
        ):
            volume_factor = float(regime.factor(day, asset_id))
        fundamental = fundamental_reference(agent, market, math.nan)
        return _DailyTradingParameters(
            mean, volume_factor, None if math.isnan(fundamental) else float(fundamental)
        )

    @staticmethod
    def _price_std(agent, view: MarketView) -> float:
        # Same formula as Agent.get_order_price_std, but takes the frozen mark
        # rather than consulting the live Security during the strategy decision.
        fallback = float(agent.mean_spread)
        knowledge = agent.get_market_knowledge(view.asset_id)
        if knowledge is None:
            return fallback
        volatility = float(knowledge.expected_volatility())
        last_price = float(view.last_traded_price)
        scale = float(agent.configuration.get("historical_volatility_scale", 0.1))
        if not all(math.isfinite(x) and x > 0 for x in (volatility, last_price, scale)):
            return fallback
        return last_price * volatility * scale
