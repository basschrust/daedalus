"""Detached strategy execution without coordinator observation providers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.gateway.messages import Instruction
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.participant_view import ParticipantView
from marketsim.utils.phase_timings import PhaseTimings

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent


@dataclass(frozen=True, slots=True)
class PreparedDecision:
    """One actor and its detached inputs; no exchange or observation service."""

    agent: Agent
    market_views: Mapping[int, MarketView]
    participant: ParticipantView
    gateway: MarketGateway

    def run_strategy(self, *, timings: PhaseTimings | None = None) -> tuple[Instruction, ...]:
        """Run exactly one strategy and close its outbox, even on failure."""
        try:
            with timings.measure("decision.strategy") if timings else nullcontext():
                with (
                    timings.measure(f"decision.strategy.{type(self.agent).__name__}")
                    if timings
                    else nullcontext()
                ):
                    self.agent.take_action(
                        market_views=self.market_views,
                        participant_view=self.participant,
                        gateway=self.gateway,
                    )
        finally:
            with timings.measure("decision.outbox_close") if timings else nullcontext():
                messages = self.gateway._close()
        return messages
