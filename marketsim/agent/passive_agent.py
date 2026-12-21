"""Economically inactive control actor for counterfactual experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from marketsim.agent.agent import Agent

if TYPE_CHECKING:
    from collections.abc import Mapping

    from marketsim.market.gateway.market_gateway import MarketGateway
    from marketsim.market.market_data.market_view import MarketView
    from marketsim.market.market_data.participant_view import ParticipantView


class PassiveAgent(Agent):
    """Use normal identity, market registration and accounting without trading.

    No private values, strategy state, random draws, order allocations,
    submissions, cancellations, or market access in its decision method. The usual
    Simulator-injected RNG and agent-local allocator deliberately remain unused.
    """

    decision_workload_hint: int = 1

    def get_id(self) -> int:
        return self.agent_id

    def get_pos_value(self) -> float:
        return 0.0

    def take_action(
        self,
        *,
        market_views: Mapping[int, MarketView],
        participant_view: ParticipantView,
        gateway: MarketGateway,
    ) -> None:
        """Emit no instructions, inspect no market, consume no RNG or IDs."""
        return None
