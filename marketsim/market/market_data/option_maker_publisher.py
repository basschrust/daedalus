"""Trusted model inputs for option market makers, scoped to existing subscriptions."""

from __future__ import annotations

from marketsim.market.market_data.participant_view import (
    OptionMakerInputsView,
    OptionSeriesParametersView,
)
from marketsim.market.market_data.shared_observations import SharedObservations
from marketsim.utils.tick_phases import TickContext


class OptionMakerInputsPublisher:
    @staticmethod
    def capture(
        agent,
        markets,
        market_views,
        *,
        asset_ids,
        day: int,
        tick: int,
        shared: SharedObservations | None = None,
    ) -> OptionMakerInputsView:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Option maker inputs require the owner's decision context")
        shared = shared if shared is not None else SharedObservations(day=day, tick=tick)
        shared.require_tick(day=day, tick=tick)
        underlying_ids = tuple(agent.underlying_markets)
        future_ids = tuple(agent.hedge_futures)
        series = []
        active_otm = (
            float(agent.configuration["option_otm_spread_strength"]) > 0
            or float(agent.configuration["option_otm_size_strength"]) > 0
        )
        # Validate all referenced public observations, even nontradable indices
        # and old hedge expiries with residual settled positions.
        for asset_id in (*underlying_ids, *future_ids, *agent.option_markets):
            view = market_views[asset_id]
            if (view.asset_id, view.day, view.tick) != (asset_id, day, tick):
                raise RuntimeError("Option maker inputs require current MarketViews")
        for asset_id in future_ids:
            view = market_views[asset_id]
            if (
                view.instrument_class != "future"
                or view.instrument.underlying_asset_id not in underlying_ids
            ):
                raise RuntimeError("Invalid option maker hedge subscription")
        for asset_id in agent.option_markets:
            market, view = markets[asset_id], market_views[asset_id]
            if (
                view.instrument_class != "option"
                or view.instrument.underlying_asset_id not in underlying_ids
                or agent.agent_id not in market.agents
            ):
                raise RuntimeError("Invalid option maker series subscription")
            if view.status == "expired":
                # Normal SOD removes expired options; fail rather than hide a
                # residual position that would otherwise escape the risk aggregate.
                if agent.position.get(asset_id, 0):
                    raise RuntimeError("Expired option still carries a position")
                continue
            rate, volatility = shared.option_model(market)
            series.append(
                OptionSeriesParametersView(
                    asset_id=asset_id,
                    rate=rate,
                    volatility=volatility,
                    otm_distance=(
                        shared.otm_distance(market) if active_otm and asset_id in asset_ids else 0.0
                    ),
                )
            )
        return OptionMakerInputsView(tuple(series), underlying_ids, future_ids)
