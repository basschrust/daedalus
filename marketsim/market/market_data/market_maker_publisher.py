"""Trusted, detached maker inputs. No strategy receives a live history or DB handle."""

from __future__ import annotations

from decimal import Decimal

from marketsim.market.market_data.participant_view import (
    MarketMakerInputsView,
    MarketMakerParametersView,
)
from marketsim.market.price import Price
from marketsim.utils.tick_phases import TickContext


class MarketMakerInputsPublisher:
    @staticmethod
    def _calibration(agent, market, *, day: int):
        amplitude = (
            float(agent.get_recent_amplitude(agent.markets[market.asset_id]))
            if market.instrument_class == "stock"
            else 0.0
        )
        schedule = None
        if getattr(market, "price_rule_set", None) is not None:
            dates = getattr(market, "simulation_dates", None)
            as_of = dates[day] if dates and day < len(dates) else None
            schedule = tuple(
                (Decimal(lower), None if upper is None else Decimal(upper), Decimal(tick))
                for lower, upper, tick in market.load_price_rule_schedule(as_of=as_of)
            )
        return amplitude, schedule

    @classmethod
    def capture(
        cls, agent, markets, market_views, *, asset_ids, day: int, tick: int
    ) -> MarketMakerInputsView:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Market-maker inputs require the owner's decision context")

        # No per-tick recalibration of static historical amplitude or effective-
        # dated venue rules. Only immutable numbers/tuples are cached.
        cache_day, daily = getattr(agent, "_market_maker_inputs_cache", (None, {}))
        if cache_day != day:
            daily = {}
            agent._market_maker_inputs_cache = (day, daily)
        if tick and agent.rebalance_by == "volume":
            # Preserve the old aggregate across all assigned markets, including
            # zero-quote-volume subscriptions. Never read an unfinished bar.
            previous_volume = sum(
                int(markets[asset_id].traded_prices.get(tick - 1, {}).get("volume", 0))
                for asset_id in agent.markets
            )
        else:
            previous_volume = 0
        if tick and agent.rebalance_by == "time" and tick % agent.rebalance_period != 0:
            return MarketMakerInputsView((), previous_volume)

        result = []
        # Preserve configured subscription order, not the gateway's set order.
        for asset_id in agent.markets:
            if asset_id not in asset_ids or agent.volume_by_asset.get(asset_id, 0) <= 0:
                continue
            market, view = markets[asset_id], market_views[asset_id]
            if (view.asset_id, view.day, view.tick) != (
                asset_id,
                day,
                tick,
            ) or not view.is_tradable:
                raise RuntimeError("Market-maker inputs require a current authorized MarketView")
            if asset_id not in daily:
                daily[asset_id] = cls._calibration(agent, market, day=day)
            amplitude, schedule = daily[asset_id]
            future_reference = None
            if view.instrument_class == "future":
                # Preserve the existing generic MM futures branch, including
                # its special non-index underlying reference. No new pricing model.
                underlying = market_views[view.instrument.underlying_asset_id]
                if (underlying.day, underlying.tick) != (day, tick):
                    raise RuntimeError("Stale futures underlying observation")
                future_reference = (
                    view.theoretical_price
                    if underlying.instrument_class == "index"
                    else Decimal(Price(underlying.last_traded_price))
                )
                if future_reference is None:
                    raise RuntimeError("Missing futures theoretical price")
            result.append(
                MarketMakerParametersView(asset_id, amplitude, schedule, future_reference)
            )
        return MarketMakerInputsView(tuple(result), previous_volume)
