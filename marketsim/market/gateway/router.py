"""Exchange-side routing: only this layer converts messages into live Orders."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from marketsim.market.fourheap.exchange_events import ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.gateway.messages import Instruction, OrderInstruction
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.market_data.participant_view import ParticipantReports, ParticipantView
from marketsim.market.price import Price
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security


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


class MarketMessageRouter:
    @staticmethod
    def _authorized_assets(markets, *, agent_id: int, day: int) -> frozenset[int]:
        return frozenset(
            asset_id
            for asset_id, market in markets.items()
            if market.status == "active"
            and market.is_tradable
            and market.current_day == day
            and agent_id in market.agents
        )

    @classmethod
    def route(
        cls,
        markets,
        messages: tuple[Instruction, ...],
        *,
        agent_id: int,
        day: int,
        tick: int,
        session_ticks: int,
    ) -> None:
        """Validate the entire outbox before scheduling; venue acceptance is not atomic.

        The authoritative actor/session/permissions are supplied by the dispatcher,
        never trusted from an agent-provided gateway. Existing venue APIs perform
        queue sealing, submission auditing and deterministic matching.
        """
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Routing requires the authenticated participant's decision context")
        allowed = cls._authorized_assets(markets, agent_id=agent_id, day=day)
        validator = MarketGateway(
            agent_id=agent_id, day=day, tick=tick, asset_ids=allowed, session_ticks=session_ticks
        )
        for message in messages:
            validator.submit(message)
        validated = validator._close()
        if not validated:
            return
        pending_commands = {
            (asset_id, command.time, command.request_id): command
            for asset_id in allowed
            for command in markets[asset_id].event_queue.own_pending_commands(
                agent_id=agent_id, current_time=tick
            )
        }
        reserved_roots = {
            command.replacement_order_id
            for command in pending_commands.values()
            if isinstance(command, ModifyOrder)
        }
        for message in validated:
            # A newly allocated root must not already have been submitted in any
            # authorized market of the current session. Lifetime uniqueness is
            # provided by the actor's existing OwnedOrderIds allocator.
            new_root = (
                message.order_id
                if isinstance(message, OrderInstruction)
                else (message.replacement_order_id if isinstance(message, ModifyOrder) else None)
            )
            if new_root is not None and (
                new_root in reserved_roots
                or any(
                    new_root in markets[asset_id]._submitted_order_records for asset_id in allowed
                )
            ):
                raise ValueError(
                    "Root order ID has already been submitted or reserved in this session"
                )
            if (
                not isinstance(message, OrderInstruction)
                and (message.asset_id, message.time, message.request_id) in pending_commands
            ):
                raise ValueError("Duplicate pending exchange command identity")
        for message in validated:
            market = markets[message.asset_id]
            if isinstance(message, OrderInstruction):
                market.add_orders(
                    [
                        Order(
                            order_id=message.order_id,
                            agent_id=agent_id,
                            asset_id=message.asset_id,
                            day=day,
                            time=message.time,
                            order_type=message.order_type,
                            quantity=message.quantity,
                            price=Price(message.price),
                            valid_until=message.valid_until,
                        )
                    ]
                )
            else:
                market.submit_command(message)

    @classmethod
    def prepare_decision(
        cls,
        *,
        agent: Agent,
        markets: Mapping[int, Security],
        market_views: Mapping[int, MarketView],
        agent_id: int,
        day: int,
        tick: int,
        session_ticks: int,
        previous_session_reports: ParticipantReports | None = None,
        timings: PhaseTimings | None = None,
        observations: ObservationService | None = None,
    ) -> PreparedDecision:
        """Capture trusted observations on the coordinator before workers start."""
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day or agent.agent_id != agent_id:
            raise RuntimeError("Gateway dispatch requires the authenticated participant")
        if observations is None:
            observations = ObservationService(day=day, tick=tick, timings=timings)
        elif timings is not None and timings is not observations.timings:
            raise ValueError("Router and observation service must share one timing accumulator")
        observations.require_tick(day=day, tick=tick)
        timings = observations.timings
        with timings.measure("decision.gateway_setup"):
            gateway = MarketGateway(
                agent_id=agent_id,
                day=day,
                tick=tick,
                asset_ids=cls._authorized_assets(markets, agent_id=agent_id, day=day),
                session_ticks=session_ticks,
            )
        try:
            participant = observations.capture_participant(
                agent,
                markets,
                market_views,
                agent_id=agent_id,
                asset_ids=gateway.asset_ids,
                previous_session_reports=previous_session_reports,
            )
        except BaseException:
            gateway._close()
            raise
        return PreparedDecision(agent, market_views, participant, gateway)

    @classmethod
    def dispatch(
        cls,
        agent,
        markets,
        market_views,
        *,
        agent_id: int,
        day: int,
        tick: int,
        session_ticks: int,
        previous_session_reports: ParticipantReports | None = None,
        timings: PhaseTimings | None = None,
        observations: ObservationService | None = None,
    ) -> None:
        """Standalone single-participant dispatch using the same decision boundary."""
        if observations is None:
            observations = ObservationService(day=day, tick=tick, timings=timings)
        decision = cls.prepare_decision(
            agent=agent,
            markets=markets,
            market_views=market_views,
            agent_id=agent_id,
            day=day,
            tick=tick,
            session_ticks=session_ticks,
            previous_session_reports=previous_session_reports,
            timings=timings,
            observations=observations,
        )
        timings = observations.timings
        messages = decision.run_strategy(timings=timings)
        with timings.measure("decision.routing"):
            cls.route(
                markets,
                messages,
                agent_id=agent_id,
                day=day,
                tick=tick,
                session_ticks=session_ticks,
            )
