"""Exchange-side routing: only this layer converts messages into live Orders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from marketsim.market.fourheap.exchange_events import ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.gateway.messages import Instruction, OrderInstruction
from marketsim.market.gateway.prepared_decision import PreparedDecision
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.market_data.participant_view import ParticipantReports
from marketsim.market.price import Price
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security


class MarketMessageRouter:
    @staticmethod
    def _authorized_assets(
        markets: Mapping[int, Security], *, agent_id: int, day: int
    ) -> frozenset[int]:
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
        markets: Mapping[int, Security],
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
        validated = validator._validate_outbox(messages=messages)
        if not validated:
            return
        cls._validate_venue_conflicts(
            markets=markets, allowed=allowed, messages=validated, agent_id=agent_id, tick=tick
        )
        # Preserve the original outbox order and venue APIs. All conflicts
        # are checked before the first instruction reaches a market.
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

    @staticmethod
    def _new_root(message: Instruction) -> int | None:
        if isinstance(message, OrderInstruction):
            return message.order_id
        if isinstance(message, ModifyOrder):
            return message.replacement_order_id
        return None

    @classmethod
    def _validate_venue_conflicts(
        cls,
        *,
        markets: Mapping[int, Security],
        allowed: frozenset[int],
        messages: tuple[Instruction, ...],
        agent_id: int,
        tick: int,
    ) -> None:
        # Probe each authorized ledger once with the complete candidate set.
        # dict.keys() intersection uses the existing index without copying the
        # full session ledger, and retains only actual collisions.
        roots = tuple(cls._new_root(message) for message in messages)
        root_ids = {root for root in roots if root is not None}
        command_keys: dict[int, set[tuple[int, str]]] = {}
        for message in messages:
            if not isinstance(message, OrderInstruction):
                command_keys.setdefault(message.asset_id, set()).add(
                    (message.time, message.request_id)
                )
        root_conflicts: set[int] = set()
        command_conflicts: set[tuple[int, int, str]] = set()
        for asset_id in allowed:
            market = markets[asset_id]
            if root_ids:
                root_conflicts.update(market._submitted_order_records.keys() & root_ids)
            keys = command_keys.get(asset_id, ())
            if root_ids or keys:
                reserved, duplicates = market.event_queue.pending_routing_conflicts(
                    agent_id=agent_id, current_time=tick, root_ids=root_ids, command_keys=keys
                )
                root_conflicts.update(reserved)
                command_conflicts.update(
                    (asset_id, time, request_id) for time, request_id in duplicates
                )

        # Report conflicts in the same original message order as before, with
        # root conflicts taking precedence over command identity conflicts.
        for message, new_root in zip(messages, roots, strict=True):
            if new_root is not None and new_root in root_conflicts:
                raise ValueError(
                    "Root order ID has already been submitted or reserved in this session"
                )
            if (
                not isinstance(message, OrderInstruction)
                and (message.asset_id, message.time, message.request_id) in command_conflicts
            ):
                raise ValueError("Duplicate pending exchange command identity")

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
