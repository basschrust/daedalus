"""Unified observation boundary; dispatch is independent of strategy classes.

Existing extraction algorithms are provider adapters, not routing rules. A
registry maps data channels to trusted providers. New strategies subscribe to
existing channels without changing the coordinator or message router.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields, replace

from marketsim.market.market_data.arbitrage_publisher import ArbitrageInputsPublisher
from marketsim.market.market_data.hbl_evidence_publisher import HBLEvidencePublisher
from marketsim.market.market_data.market_maker_publisher import MarketMakerInputsPublisher
from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.momentum_publisher import MomentumInputsPublisher
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.market_data.option_maker_publisher import OptionMakerInputsPublisher
from marketsim.market.market_data.order_flow_publisher import OrderFlowPublisher
from marketsim.market.market_data.participant_publisher import (
    CompletedReportCache,
    ParticipantOrderBatch,
    ParticipantOrderViewCache,
    ParticipantReportBatch,
    ParticipantViewPublisher,
)
from marketsim.market.market_data.participant_view import ParticipantReports, ParticipantView
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.market_data.shared_observations import HBLBeliefCache, SharedObservations
from marketsim.market.market_data.strategy_inputs_publisher import StrategyInputsPublisher
from marketsim.market.market_data.trading_parameters_publisher import TradingParametersPublisher
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickPhase


@dataclass(frozen=True, slots=True)
class ObservationProvider:
    """Trusted registry binding, never supplied by a strategy's request."""

    channel: ObservationChannel
    capture: Callable
    shared: bool = False


class ObservationService:
    """One short-lived service per tick, with immutable observations as outputs.

    Requests and exchange membership/authorization are separate. Optional
    providers retain their existing owner, subscription and policy checks;
    requests cannot specify peer identities, bypass the trusted registry,
    or access arbitrary ParticipantView fields.
    """

    def __init__(
        self,
        *,
        day: int,
        tick: int,
        timings: PhaseTimings | None = None,
        providers: Iterable[ObservationProvider] | None = None,
        pool_positions: Mapping[int, Mapping[int, int]] | None = None,
        order_cache: ParticipantOrderViewCache | None = None,
        hbl_cache: HBLBeliefCache | None = None,
    ) -> None:
        self.day = day
        self.tick = tick
        self.timings = timings if timings is not None else PhaseTimings()
        self._pool_positions = pool_positions or {}
        self._shared = SharedObservations(
            day=day, tick=tick, hbl_cache=hbl_cache, timings=self.timings
        )
        self._completed_reports = CompletedReportCache()
        self._report_batch: ParticipantReportBatch | None = None
        self._order_cache = order_cache
        self._order_batch: ParticipantOrderBatch | None = None
        self._providers: dict[ObservationChannel, ObservationProvider] = {}
        view_fields = {field.name for field in fields(ParticipantView)}
        registered = self.default_providers() if providers is None else providers
        for provider in registered:
            if not isinstance(provider.channel, ObservationChannel):
                raise TypeError("Invalid registered observation channel")
            if provider.channel.value not in view_fields:
                raise ValueError("Observation channel has no ParticipantView field")
            if provider.channel in self._providers:
                raise ValueError(f"Duplicate observation provider: {provider.channel.value}")
            self._providers[provider.channel] = provider

    @staticmethod
    def default_providers() -> tuple[ObservationProvider, ...]:
        # The default provider registry defines the supported information channels.
        return (
            ObservationProvider(
                ObservationChannel.TRADING_CALIBRATION,
                TradingParametersPublisher.capture,
                shared=True,
            ),
            ObservationProvider(
                ObservationChannel.MOMENTUM_HISTORY, MomentumInputsPublisher.capture_momentum
            ),
            ObservationProvider(
                ObservationChannel.DAILY_HISTORY, MomentumInputsPublisher.capture_relative
            ),
            ObservationProvider(
                ObservationChannel.SCENARIO_SIGNALS, StrategyInputsPublisher.capture
            ),
            ObservationProvider(
                ObservationChannel.QUOTE_CALIBRATION, MarketMakerInputsPublisher.capture
            ),
            ObservationProvider(
                ObservationChannel.OPTION_MODEL, OptionMakerInputsPublisher.capture, shared=True
            ),
            ObservationProvider(
                ObservationChannel.FUTURES_REPLICATION,
                ArbitrageInputsPublisher.capture,
                shared=True,
            ),
            ObservationProvider(
                ObservationChannel.ORDER_FLOW,
                OrderFlowPublisher.capture_subscriptions,
            ),
            ObservationProvider(
                ObservationChannel.HBL_EVIDENCE,
                HBLEvidencePublisher.capture,
                shared=True,
            ),
        )

    def requests_for(self, agent) -> tuple[ObservationRequest, ...]:
        requests = tuple(agent.information_requirements())
        seen = set()
        for request in requests:
            if not isinstance(request, ObservationRequest):
                raise TypeError("Information requirements must contain ObservationRequest values")
            if request.channel not in self._providers:
                raise ValueError(f"No provider registered for {request.channel.value}")
            if request.channel in seen:
                raise ValueError(f"Duplicate observation request: {request.channel.value}")
            seen.add(request.channel)
        return requests

    def require_tick(self, *, day: int, tick: int) -> None:
        self._shared.require_tick(day=day, tick=tick)

    def capture_public(
        self, markets, *, previous: Mapping[int, MarketView] | None = None
    ) -> dict[int, MarketView]:
        context = TickContext.require(TickPhase.PREPARATION, tick=self.tick)
        if context is not None and context.day != self.day:
            raise RuntimeError("Public observations belong to another session")
        return {
            asset_id: MarketViewPublisher.capture(
                market,
                day=self.day,
                tick=self.tick,
                previous=previous.get(asset_id) if previous is not None else None,
            )
            for asset_id, market in markets.items()
        }

    def prepare_private_orders(self, markets) -> None:
        """Freeze private order collections before any participant or outbox runs."""
        if self._order_cache is None:
            return
        if self._order_batch is not None:
            raise RuntimeError("Private order observations already published")
        with (
            self.timings.measure("decision.observations"),
            self.timings.measure("decision.observations.participant"),
            self.timings.measure("decision.observations.participant.orders_and_pending"),
        ):
            self._order_batch = self._order_cache.publish(
                markets, tick=self.tick, timings=self.timings
            )

    def prepare_completed_reports(self, markets) -> None:
        """Publish the prior tick's private reports before any actor runs."""
        context = TickContext.require_coordinator_decision(tick=self.tick)
        if context.day != self.day:
            raise RuntimeError("Completed reports belong to another session")
        if self.tick == 0:
            # Opening observations carry the previous session's final reports.
            return
        if self._report_batch is not None:
            raise RuntimeError("Completed participant reports already published")
        with (
            self.timings.measure("decision.observations"),
            self.timings.measure("decision.observations.participant"),
            self.timings.measure("decision.observations.participant.completed_reports"),
            self.timings.measure("decision.observations.participant.completed_reports.batch"),
        ):
            self._report_batch = ParticipantReportBatch.publish(
                markets, day=self.day, tick=self.tick - 1
            )

    def capture_participant(
        self,
        agent,
        markets,
        market_views,
        *,
        agent_id: int,
        asset_ids: frozenset[int],
        previous_session_reports: ParticipantReports | None = None,
    ) -> ParticipantView:
        context = TickContext.require_owner(agent_id, tick=self.tick)
        if context is None or context.day != self.day or agent.agent_id != agent_id:
            raise RuntimeError("Observations require the authenticated participant's decision")
        with self.timings.measure("decision.observations"):
            with self.timings.measure("decision.observations.participant"):
                participant = ParticipantViewPublisher.capture(
                    agent,
                    markets,
                    agent_id=agent_id,
                    day=self.day,
                    tick=self.tick,
                    previous_session_reports=previous_session_reports,
                    report_cache=self._completed_reports,
                    report_batch=self._report_batch,
                    order_cache=self._order_cache,
                    order_batch=self._order_batch,
                    timings=self.timings,
                )
            updates = {}
            for request in self.requests_for(agent):
                provider = self._providers[request.channel]
                kwargs = {}
                if request.lookback is not None:
                    kwargs["lookback"] = request.lookback
                if request.grace_period is not None:
                    kwargs["grace_period"] = request.grace_period
                if provider.shared:
                    kwargs["shared"] = self._shared
                if (
                    request.channel == ObservationChannel.SCENARIO_SIGNALS
                    and agent_id in self._pool_positions
                ):
                    kwargs["pool_positions"] = self._pool_positions[agent_id]
                with self.timings.measure(f"decision.observations.{request.channel.value}"):
                    updates[request.channel.value] = provider.capture(
                        agent,
                        markets,
                        market_views,
                        asset_ids=asset_ids,
                        day=self.day,
                        tick=self.tick,
                        **kwargs,
                    )
            # One immutable replacement even for multiple requested channels.
            return replace(participant, **updates) if updates else participant

    def final_reports(self, markets, *, agent_ids: Iterable[int]) -> dict[int, ParticipantReports]:
        """Collect settled final-tick reports for the next session's opening."""
        context = TickContext.require(TickPhase.VALUATION, tick=self.tick)
        if context is None or context.day != self.day:
            raise RuntimeError("Final reports require the current valuation phase")
        batch = ParticipantReportBatch.publish(markets, day=self.day, tick=self.tick)
        # Preserve the coordinator's participant order for checkpoint state.
        return {
            agent_id: batch.for_owner(agent_id=agent_id, day=self.day, tick=self.tick)
            for agent_id in agent_ids
        }
