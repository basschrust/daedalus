"""Trusted inputs for legacy ZI, regime and simulated manipulation actors.

Only detached scalars cross the decision boundary. Pool positions are private
scenario information for their existing authorized members, not market data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from marketsim.agent.helpers.rng import random_value
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.participant_view import StrategyInputsView
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security


class StrategyInputsPublisher:
    @staticmethod
    def draw_sentiment(
        *,
        rng_owner: object,
        asset_id: int | None,
        configuration: Mapping[str, float],
        slot: str,
    ) -> int:
        draw = random_value(rng_owner, purpose="sentiment_state", asset_id=asset_id, slot=slot)
        if draw < configuration["bullish_probability"]:
            return BUY
        if draw < configuration["bullish_probability"] + configuration["bearish_probability"]:
            return SELL
        return 0

    @classmethod
    def prepare_market_sentiment(
        cls, *, market: Security, participants: tuple[Agent, ...], day: int, tick: int
    ) -> None:
        """Advance the venue's own stochastic process before publishing observations."""
        TickContext.require(TickPhase.PREPARATION, asset_id=market.asset_id, tick=tick)
        if market.status != "active" or not market.is_tradable:
            return
        users = [
            agent
            for agent in participants
            if getattr(type(agent), "requires_regime_inputs", False) is True
            and agent._fundamental_signal(agent.markets[market.asset_id]) is None
        ]
        if not users:
            return
        keys = ("regime_switch_probability", "bullish_probability", "bearish_probability")
        owner = min(users, key=lambda agent: agent.agent_id)
        config = owner.configuration
        expected = tuple(config[key] for key in keys)
        if any(tuple(agent.configuration[key] for key in keys) != expected for agent in users):
            raise ValueError(
                f"Conflicting shared sentiment parameters for market {market.asset_id}"
            )
        state = getattr(market, "regime_sentiment", None)
        if state is None:
            state = {
                "day": None,
                "tick": None,
                "regime": cls.draw_sentiment(
                    rng_owner=market, asset_id=market.asset_id, configuration=config, slot="initial"
                ),
            }
            market.regime_sentiment = state
        if (state["day"], state["tick"]) != (day, tick):
            if (
                random_value(
                    market,
                    purpose="sentiment_switch",
                    asset_id=market.asset_id,
                )
                < config["regime_switch_probability"]
            ):
                state["regime"] = cls.draw_sentiment(
                    rng_owner=market,
                    asset_id=market.asset_id,
                    configuration=config,
                    slot="transition",
                )
            state["day"], state["tick"] = day, tick

    @staticmethod
    def _prepared_sentiment(*, market: Security, day: int, tick: int) -> int:
        state = getattr(market, "regime_sentiment", None)
        if state is None or (state.get("day"), state["tick"]) != (day, tick):
            raise RuntimeError("Market sentiment was not prepared before decisions")
        return int(state["regime"])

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
        pool_positions: Mapping[int, int] | None = None,
    ) -> tuple[StrategyInputsView, ...]:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Strategy inputs require the owner's decision context")
        regime = getattr(type(agent), "requires_regime_inputs", False) is True
        pool = getattr(type(agent), "requires_pool_positions", False) is True
        cache_day, means = getattr(agent, "_regime_mean_cache", (None, {}))
        if regime and cache_day != day:
            means = {}
            agent._regime_mean_cache = (day, means)
        result = []
        for asset_id in agent.markets:
            if asset_id not in asset_ids:
                continue
            market, view = markets[asset_id], market_views[asset_id]
            if (view.asset_id, view.day, view.tick) != (
                asset_id,
                day,
                tick,
            ) or not view.is_tradable:
                raise RuntimeError("Strategy inputs require a current authorized MarketView")
            signal = sentiment = mean = pool_position = None
            if regime:
                signal = agent._fundamental_signal(agent.markets[asset_id])
                if signal is None:
                    # PREPARATION already advanced the shared process; reading
                    # it here cannot consume the market's RNG or change it.
                    sentiment = cls._prepared_sentiment(market=market, day=day, tick=tick)
                else:
                    signal = int(signal[0]), float(signal[1])
                direction = signal[0] if signal is not None else sentiment
                position = agent.position[asset_id]
                cap = int(agent.configuration["max_position"])
                capacity = cap - position if direction == 1 else cap + position
                if direction and agent.configuration["lam"] > 0 and capacity > 0:
                    if asset_id not in means:
                        means[asset_id] = float(
                            agent.get_order_mean_volume(
                                asset_id, fallback=float(agent.configuration["mean_volume"])
                            )
                        )
                    mean = means[asset_id]
            if pool and tick > agent.manipulation_period_end and agent.lam > 0:
                member_pool = agent.wt_pool
                if pool_positions is not None:
                    pool_position = int(pool_positions.get(asset_id, 0))
                elif member_pool is not None:
                    # The existing Simulator constructs a pool explicitly. Do
                    # not reveal an aggregate to a nonmember, nor any peer IDs.
                    if not any(
                        member is agent
                        for member in (*member_pool.buy_pool, *member_pool.sell_pool)
                    ):
                        raise RuntimeError("Participant is not a member of its simulated pool")
                    pool_position = int(member_pool.get_position(asset_id=asset_id))
            result.append(StrategyInputsView(asset_id, signal, sentiment, mean, pool_position))
        return tuple(result)
