"""Tick-scoped reuse of reference inputs on the trusted observation side.

Caches are owned by one ObservationService for one (day, tick). They never
cross the agent boundary, contain no live markets/agents, and cannot be
reused for a later tick. Actor-specific signals/positions are not shared.
"""

from __future__ import annotations

from decimal import Decimal

from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.agent.helpers.index_arbitrage_portfolio import FuturesHedgePortfolio
from marketsim.agent.helpers.option_liquidity import option_otm_distance
from marketsim.market.market_data.order_flow_view import HBLBeliefView, OrderFlowView


class SharedObservations:
    def __init__(self, *, day: int, tick: int) -> None:
        self._day = day
        self._tick = tick
        self._replication: dict[int, tuple[tuple[int, Decimal], ...]] = {}
        self._option_models: dict[int, tuple[float, float]] = {}
        self._otm_distances: dict[int, float] = {}
        self._hbl_evidence: dict[
            tuple[int, int, float], tuple[OrderFlowView, bool, HBLBeliefView]
        ] = {}
        # Private allocation registry. Only (size, own slot) ever leaves it.
        self._group_slots: dict[tuple[int, str], dict[int, int]] = {}

    def require_tick(self, *, day: int, tick: int) -> None:
        if (day, tick) != (self._day, self._tick):
            raise RuntimeError("Shared observations belong to another decision tick")

    def replication_coefficients(self, index) -> tuple[tuple[int, Decimal], ...]:
        asset_id = index.asset_id
        if asset_id not in self._replication:
            self._replication[asset_id] = FuturesHedgePortfolio.index_coefficients(index)
        return self._replication[asset_id]

    def option_model(self, market) -> tuple[float, float]:
        asset_id = market.asset_id
        if asset_id not in self._option_models:
            self._option_models[asset_id] = float(market.r), float(market.volatility)
        return self._option_models[asset_id]

    def otm_distance(self, market) -> float:
        asset_id = market.asset_id
        if asset_id not in self._otm_distances:
            self._otm_distances[asset_id] = option_otm_distance(market)
        return self._otm_distances[asset_id]

    def group_allocation(self, market, *, agent_id: int, group: str) -> tuple[int, int]:
        key = market.asset_id, group
        if key not in self._group_slots:
            members = sorted(
                member.agent_id for member in market.agents.values() if member.group == group
            )
            # Agent IDs are unique in the registered market. Keep the existing
            # sorted-ID budget allocation, but avoid repeated sort/search.
            self._group_slots[key] = {member_id: slot for slot, member_id in enumerate(members)}
        slots = self._group_slots[key]
        if agent_id not in slots:
            raise ValueError("Participant is not registered in its requested allocation group")
        return len(slots), slots[agent_id]

    def hbl_evidence(
        self,
        flow: OrderFlowView,
        *,
        lookback: int,
        grace_period: float,
        book_eligible: bool = True,
    ) -> HBLBeliefView:
        self.require_tick(day=flow.day, tick=flow.tick)
        key = flow.asset_id, lookback, grace_period
        cached = self._hbl_evidence.get(key)
        if cached is not None:
            original, eligible, evidence = cached
            # The order-flow publisher interns each exact frozen window.
            if original is not flow or eligible != book_eligible:
                raise RuntimeError("Conflicting public order-flow snapshots in one tick")
            return evidence
        belief = None
        if book_eligible and flow.execution_count >= lookback and flow.has_both_sides:
            # Both sides must be available before private side choice. Keep
            # the original exact sequential sums on each side.
            belief = HistoricalBelief(flow, grace_period=grace_period)
        evidence = HBLBeliefView(
            asset_id=flow.asset_id,
            day=flow.day,
            tick=flow.tick,
            start_tick=flow.start_tick,
            execution_count=flow.execution_count,
            lookback=lookback,
            grace_period=grace_period,
            belief=belief,
        )
        self._hbl_evidence[key] = (flow, book_eligible, evidence)
        return evidence
