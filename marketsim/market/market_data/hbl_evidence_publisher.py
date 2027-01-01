"""Publish derived HBL evidence using the same authorized public history feed."""

from __future__ import annotations

import math

from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.order_flow_view import HBLBeliefView
from marketsim.market.market_data.shared_observations import SharedObservations


class HBLEvidencePublisher:
    @staticmethod
    def capture(
        agent,
        markets,
        market_views,
        *,
        asset_ids,
        day: int,
        tick: int,
        lookback: int,
        grace_period: float,
        shared: SharedObservations,
    ) -> tuple[HBLBeliefView, ...]:
        shared.require_tick(day=day, tick=tick)
        # Reuse the raw feed's owner, subscription, tradability and cutoff
        # checks. It returns the existing interned immutable history windows.
        flows = OrderFlowPublisher.capture_subscriptions(
            agent,
            markets,
            market_views,
            asset_ids=asset_ids,
            day=day,
            tick=tick,
            lookback=lookback,
        )
        result = []
        for flow in flows:
            market = market_views[flow.asset_id]
            bid, ask = market.best_bid, market.best_ask
            if bid is None or ask is None:
                continue
            bid, ask = float(bid), float(ask)
            if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
                continue
            evidence = shared.hbl_evidence(flow, lookback=lookback, grace_period=grace_period)
            if evidence is not None:
                result.append(evidence)
        return tuple(result)
