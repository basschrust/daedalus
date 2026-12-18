"""Trusted inputs for legacy ZI, regime and simulated manipulation actors.

Only detached scalars cross the decision boundary. Pool positions are private
scenario information for their existing authorized members, not market data.
"""

from __future__ import annotations

from marketsim.market.market_data.participant_view import StrategyInputsView
from marketsim.utils.tick_phases import TickContext


class StrategyInputsPublisher:
    @classmethod
    def capture(
        cls, agent, markets, market_views, *, asset_ids, day: int, tick: int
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
                signal = agent._fundamental_signal(market)
                if signal is None:
                    # PREPARATION already advanced the shared process; reading
                    # it here cannot consume the market's RNG or change it.
                    sentiment = int(agent._market_regime(market, tick))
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
                if member_pool is not None:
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
