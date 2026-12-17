"""Economically inactive control actor for counterfactual experiments."""

from marketsim.agent.agent import Agent
from marketsim.utils.tick_phases import TickContext


class PassiveAgent(Agent):
    """Use normal identity, market registration and accounting without trading.

    No private values, strategy state, random draws, order allocations,
    submissions, cancellations, or market access in either decision path. The usual
    Simulator-injected RNG and agent-local allocator deliberately remain unused.
    """

    def get_id(self) -> int:
        return self.agent_id

    def get_pos_value(self) -> float:
        return 0.0

    def take_action(self, current_time: int) -> None:
        """Standalone compatibility; managed decisions use the gateway."""
        if TickContext.current() is not None:
            raise RuntimeError("Managed PassiveAgent decisions must use MarketGateway")
        return None

    def decide_with_gateway(self, *, market_views, participant_view, gateway) -> None:
        """Emit no instructions, inspect no market, consume no RNG or IDs."""
        return None
