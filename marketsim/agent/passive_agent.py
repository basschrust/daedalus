"""Economically inactive control actor for counterfactual experiments."""

from marketsim.agent.agent import Agent


class PassiveAgent(Agent):
    """Use normal identity, market registration and accounting without trading.

    No private values, strategy state, random draws, order allocations,
    submissions, cancellations, or market access in take_action(). The usual
    Simulator-injected RNG and agent-local allocator deliberately remain unused.
    """

    def get_id(self) -> int:
        return self.agent_id

    def get_pos_value(self) -> float:
        return 0.0

    def take_action(self, current_time: int) -> None:
        """Do nothing, even when assigned to many markets."""
        return None
