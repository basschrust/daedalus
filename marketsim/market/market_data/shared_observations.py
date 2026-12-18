"""Tick-scoped reuse of reference inputs on the trusted observation side.

Caches are owned by one ObservationService for one (day, tick). They never
cross the agent boundary, contain no live markets/agents, and cannot be
reused for a later tick. Actor-specific signals/positions are not shared.
"""

from __future__ import annotations

from decimal import Decimal

from marketsim.agent.helpers.index_arbitrage_portfolio import FuturesHedgePortfolio
from marketsim.agent.helpers.option_liquidity import option_otm_distance


class SharedObservations:
    def __init__(self, *, day: int, tick: int) -> None:
        self._day = day
        self._tick = tick
        self._replication: dict[int, tuple[tuple[int, Decimal], ...]] = {}
        self._option_models: dict[int, tuple[float, float]] = {}
        self._otm_distances: dict[int, float] = {}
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
