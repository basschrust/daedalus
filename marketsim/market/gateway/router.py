"""Exchange-side routing: only this layer converts messages into live Orders."""

from __future__ import annotations

from dataclasses import replace

from marketsim.market.fourheap.exchange_events import ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.gateway.messages import Instruction, OrderInstruction
from marketsim.market.market_data.arbitrage_publisher import ArbitrageInputsPublisher
from marketsim.market.market_data.market_maker_publisher import MarketMakerInputsPublisher
from marketsim.market.market_data.momentum_publisher import MomentumInputsPublisher
from marketsim.market.market_data.option_maker_publisher import OptionMakerInputsPublisher
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.participant_publisher import ParticipantViewPublisher
from marketsim.market.market_data.participant_view import ParticipantReports
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.market.market_data.trading_parameters_publisher import TradingParametersPublisher
from marketsim.market.price import Price
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext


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
    ) -> None:
        """Opt-in strategy dispatch, while legacy take_action remains unchanged."""
        context = TickContext.require_owner(agent_id, tick=tick)
        if context is None or context.day != day or agent.agent_id != agent_id:
            raise RuntimeError("Gateway dispatch requires the authenticated participant")
        timings = timings if timings is not None else PhaseTimings()
        # All public views are visible; trading authorization is a separate concern.
        with timings.measure("decision.gateway_setup"):
            gateway = MarketGateway(
                agent_id=agent_id,
                day=day,
                tick=tick,
                asset_ids=cls._authorized_assets(markets, agent_id=agent_id, day=day),
                session_ticks=session_ticks,
            )
        try:
            with timings.measure("decision.observations"):
                with timings.measure("decision.observations.participant"):
                    participant = ParticipantViewPublisher.capture(
                        agent,
                        markets,
                        agent_id=agent_id,
                        day=day,
                        tick=tick,
                        previous_session_reports=previous_session_reports,
                    )
                if getattr(type(agent), "requires_trading_parameters", False) is True:
                    with timings.measure("decision.observations.trading_parameters"):
                        participant = replace(
                            participant,
                            trading_parameters=TradingParametersPublisher.capture(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_momentum_parameters", False) is True:
                    with timings.measure("decision.observations.momentum_parameters"):
                        participant = replace(
                            participant,
                            momentum_parameters=MomentumInputsPublisher.capture_momentum(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_relative_momentum_history", False) is True:
                    with timings.measure("decision.observations.relative_momentum_history"):
                        participant = replace(
                            participant,
                            relative_momentum_history=MomentumInputsPublisher.capture_relative(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_strategy_inputs", False) is True:
                    with timings.measure("decision.observations.strategy_inputs"):
                        participant = replace(
                            participant,
                            strategy_inputs=StrategyInputsPublisher.capture(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_market_maker_inputs", False) is True:
                    with timings.measure("decision.observations.market_maker_inputs"):
                        participant = replace(
                            participant,
                            market_maker_inputs=MarketMakerInputsPublisher.capture(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_option_maker_inputs", False) is True:
                    with timings.measure("decision.observations.option_maker_inputs"):
                        participant = replace(
                            participant,
                            option_maker_inputs=OptionMakerInputsPublisher.capture(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_arbitrage_inputs", False) is True:
                    with timings.measure("decision.observations.arbitrage_inputs"):
                        participant = replace(
                            participant,
                            arbitrage_inputs=ArbitrageInputsPublisher.capture(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                            ),
                        )
                if getattr(type(agent), "requires_order_flow", False) is True:
                    with timings.measure("decision.observations.order_flow"):
                        participant = replace(
                            participant,
                            order_flow=OrderFlowPublisher.capture_subscriptions(
                                agent,
                                markets,
                                market_views,
                                asset_ids=gateway.asset_ids,
                                day=day,
                                tick=tick,
                                lookback=agent.order_flow_lookback,
                            ),
                        )
            with timings.measure("decision.strategy"):
                with timings.measure(f"decision.strategy.{type(agent).__name__}"):
                    agent.decide_with_gateway(
                        market_views=market_views, participant_view=participant, gateway=gateway
                    )
        finally:
            with timings.measure("decision.outbox_close"):
                messages = gateway._close()
        # A failed decision propagates and never forwards its partially built outbox.
        with timings.measure("decision.routing"):
            cls.route(
                markets,
                messages,
                agent_id=agent_id,
                day=day,
                tick=tick,
                session_ticks=session_ticks,
            )
