"""Tick-scoped reuse of reference inputs on the trusted observation side.

Each ObservationService owns its tick-scoped values. Only the coordinator's
separate HBLBeliefCache retains derived public evidence across ticks of one
session. Neither cache crosses the agent boundary or retains live markets
or agents. Actor-specific signals and positions are not shared.
"""

from __future__ import annotations

from decimal import Decimal

from marketsim.agent.helpers.hbl_belief import HistoricalBelief, IncrementalHistoricalBelief
from marketsim.agent.helpers.index_arbitrage_portfolio import FuturesHedgePortfolio
from marketsim.agent.helpers.option_liquidity import option_otm_distance
from marketsim.market.market_data.order_flow_view import HBLBeliefView, OrderFlowView
from marketsim.utils.phase_timings import PhaseTimings


class HBLBeliefCache:
    """Coordinator-owned derived evidence for the current trading session."""

    def __init__(self, *, day: int) -> None:
        self.day = day
        self._tick = -1
        self._windows: dict[tuple[int, int, type, float], IncrementalHistoricalBelief] = {}

    def capture(
        self, flow: OrderFlowView, *, lookback: int, grace_period: float
    ) -> HistoricalBelief:
        if flow.day != self.day or flow.tick < self._tick:
            raise RuntimeError("HBL cache belongs to another session or a newer tick")
        if flow.tick != self._tick:
            # Keep only policies observed on the preceding tick. Strategies
            # may change their lookback or grace; departed windows must not
            # retain an unbounded history of policy-specific evidence.
            self._windows = {
                key: window for key, window in self._windows.items() if window.tick == flow.tick - 1
            }
            self._tick = flow.tick
        # Distinguish numeric representations across ticks (int vs float
        # division), even when their policy values compare equal.
        key = flow.asset_id, lookback, type(grace_period), grace_period
        window = self._windows.get(key)
        if window is None:
            window = IncrementalHistoricalBelief(
                day=flow.day, asset_id=flow.asset_id, grace_period=grace_period
            )
        belief = window.capture(flow)
        self._windows[key] = window
        return belief


class SharedObservations:
    def __init__(
        self,
        *,
        day: int,
        tick: int,
        hbl_cache: HBLBeliefCache | None = None,
        timings: PhaseTimings | None = None,
    ) -> None:
        self._day = day
        self._tick = tick
        if hbl_cache is not None and hbl_cache.day != day:
            raise RuntimeError("HBL cache belongs to another session")
        self._hbl_cache = hbl_cache
        self._timings = timings if timings is not None else PhaseTimings()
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
            with self._timings.measure("decision.observations.hbl_evidence.belief"):
                if self._hbl_cache is None:
                    # Direct router/standalone observations retain the complete
                    # reference implementation without session state.
                    belief = HistoricalBelief(flow, grace_period=grace_period)
                else:
                    belief = self._hbl_cache.capture(
                        flow, lookback=lookback, grace_period=grace_period
                    )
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
