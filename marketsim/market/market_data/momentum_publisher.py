"""Trusted point-in-time historical inputs for the two momentum strategies.

Do not expose a Security, a historical DataFrame or a callback to a decision.
Daily calibrations are cached per agent and session, while intraday lags use
exact completed ticks, including lookbacks beyond MarketView's bounded tape.
"""

from __future__ import annotations

import pandas as pd

from marketsim.market.market_data.participant_view import (
    DailyMomentumBar,
    DailyMomentumHistory,
    MomentumParametersView,
    RelativeMomentumHistoryView,
)
from marketsim.utils.tick_phases import TickContext


class MomentumInputsPublisher:
    @staticmethod
    def _require_owner(agent, *, day: int, tick: int) -> None:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Momentum inputs require the owner's decision context")

    @staticmethod
    def _require_view(view, *, day: int, tick: int) -> None:
        if (view.day, view.tick) != (day, tick) or not view.is_tradable:
            raise RuntimeError("Momentum inputs require a current authorized MarketView")

    @classmethod
    def capture_momentum(
        cls, agent, markets, market_views, *, asset_ids, day: int, tick: int
    ) -> tuple[MomentumParametersView, ...]:
        cls._require_owner(agent, day=day, tick=tick)
        cache_day, daily = getattr(agent, "_momentum_parameters_cache", (None, {}))
        if cache_day != day:
            daily = {}
            agent._momentum_parameters_cache = (day, daily)
        mode = agent.configuration.get("momentum_mode", "intraday")
        result = []
        for asset_id in agent.markets:
            if asset_id not in asset_ids:
                continue
            market, view = markets[asset_id], market_views[asset_id]
            cls._require_view(view, day=day, tick=tick)
            if view.instrument_class == "index":
                continue
            previous = None
            pair = None
            if mode == "daily":
                key = (asset_id, "daily_closes", agent.daily_lookback)
                if key not in daily:
                    daily[key] = agent.daily_close_pair(
                        agent.markets[asset_id], agent.daily_lookback
                    )
                pair = daily[key]
            elif agent.period > 0 and tick >= agent.period:
                row = market.traded_prices.get(tick - agent.period)
                if row is not None:
                    previous = float(row["close"])
            mean = None
            # Cache the existing historical/volume-regime calculation for the
            # day. No sizing is needed before a valid intraday lag exists.
            if agent.lam > 0 and (mode == "daily" or (previous is not None and previous > 0)):
                key = (asset_id, "mean_order_quantity")
                if key not in daily:
                    daily[key] = float(
                        agent.get_order_mean_volume(
                            asset_id, fallback=float(agent.configuration.get("mean_volume", 300))
                        )
                    )
                mean = daily[key]
            result.append(MomentumParametersView(asset_id, previous, pair, mean))
        return tuple(result)

    @classmethod
    def capture_relative(
        cls, agent, markets, market_views, *, asset_ids, day: int, tick: int
    ) -> RelativeMomentumHistoryView | None:
        cls._require_owner(agent, day=day, tick=tick)
        if not agent.rebalance_due(day=day, tick=tick):
            return None
        # Reuse the legacy history assembly (including simulated EOD bars) on
        # the trusted side. The strategy receives only immutable scalar rows.
        histories, symbols, as_of = agent._histories(asset_ids=asset_ids)
        result = []
        for symbol, history in histories.items():
            asset_id = symbols[symbol].asset_id
            cls._require_view(market_views[asset_id], day=day, tick=tick)
            required = {"date", "close", "volume"}
            if not required.issubset(history.columns):
                missing = sorted(required - set(history.columns))
                raise ValueError(f"{symbol}: missing columns {missing}")
            dates = pd.to_datetime(history["date"], errors="raise")
            # Never transmit rows after the strategy's completed-session cutoff.
            eligible = dates.dt.date <= as_of
            dates = dates.loc[eligible]
            closes = pd.to_numeric(history.loc[eligible, "close"], errors="coerce")
            volumes = pd.to_numeric(history.loc[eligible, "volume"], errors="coerce")
            bars = tuple(
                DailyMomentumBar(
                    date=value.isoformat() if not pd.isna(value) else None,
                    close=float(close) if not pd.isna(close) else None,
                    volume=float(volume) if not pd.isna(volume) else None,
                )
                for value, close, volume in zip(dates, closes, volumes, strict=True)
            )
            result.append(DailyMomentumHistory(int(asset_id), str(symbol), bars))
        return RelativeMomentumHistoryView(as_of.isoformat(), tuple(result))
