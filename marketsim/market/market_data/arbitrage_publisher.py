"""Trusted extraction of subscribed futures replication baskets."""

from __future__ import annotations

from decimal import Decimal

from marketsim.agent.helpers.index_arbitrage_portfolio import FuturesHedgePortfolio
from marketsim.market.market_data.participant_view import (
    ArbitrageInputsView,
    FuturesReplicationView,
)
from marketsim.utils.tick_phases import TickContext


class ArbitrageInputsPublisher:
    @staticmethod
    def capture(
        agent, markets, market_views, *, asset_ids, day: int, tick: int
    ) -> ArbitrageInputsView:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Arbitrage inputs require the owner's decision context")
        futures = []
        stocks = []
        # Coefficients are common to maturities of an index. Extract once in
        # this capture, without assuming weights cannot change across ticks.
        coefficients = {}
        for asset_id in agent.markets:
            market, view = markets[asset_id], market_views[asset_id]
            if (view.asset_id, view.day, view.tick) != (asset_id, day, tick):
                raise RuntimeError("Arbitrage inputs require current MarketViews")
            if view.instrument_class == "stock":
                stocks.append(asset_id)
            elif view.instrument_class == "future":
                if agent.agent_id not in market.agents:
                    raise RuntimeError("Invalid arbitrage futures subscription")
                underlying = market.underlying
                if underlying.instrument_class != "index":
                    raise ValueError("Index futures arbitrage requires an index underlying")
                if underlying.asset_id != view.instrument.underlying_asset_id:
                    raise RuntimeError("Futures underlying disagrees with MarketView")
                if asset_id in asset_ids and view.theoretical_price is None:
                    raise RuntimeError("Missing carry-adjusted futures fair value")
                if underlying.asset_id not in coefficients:
                    coefficients[underlying.asset_id] = FuturesHedgePortfolio.index_coefficients(
                        underlying
                    )
                multiplier = view.instrument.multiplier
                if multiplier is None or not multiplier.is_finite() or multiplier <= 0:
                    raise ValueError("Invalid futures multiplier")
                futures.append(
                    FuturesReplicationView(
                        asset_id, Decimal(multiplier), coefficients[underlying.asset_id]
                    )
                )
        return ArbitrageInputsView(tuple(futures), tuple(stocks))
