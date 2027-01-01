"""Generic subscriptions, trusted provider selection and tick-local reuse."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.agent.hbl_agent import HBLAgent
from marketsim.agent.market_maker_zoh import MMZOHAgent
from marketsim.agent.momentum import MomentumAgent
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.agent.passive_agent import PassiveAgent
from marketsim.agent.regime_trader import RegimeTraderAgent
from marketsim.agent.relative_momentum_agent import RelativeMomentumAgent
from marketsim.agent.spoofing import SpoofingAgent
from marketsim.agent.washtrading import WashTradingAgent
from marketsim.agent.zi_not_informed import ZIAgentNotInformed
from marketsim.market.market_data.observation_requirements import (
    ObservationChannel,
    ObservationRequest,
)
from marketsim.market.market_data.observation_service import (
    ObservationProvider,
    ObservationService,
)
from marketsim.market.market_data.participant_view import StrategyInputsView
from marketsim.market.market_data.shared_observations import SharedObservations
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickController, TickPhase


@pytest.mark.parametrize(
    "agent_type, channel",
    [
        (NoiseAgent, ObservationChannel.TRADING_CALIBRATION),
        (MomentumAgent, ObservationChannel.MOMENTUM_HISTORY),
        (RelativeMomentumAgent, ObservationChannel.DAILY_HISTORY),
        (PassiveAgent, None),
        (ZIAgentNotInformed, ObservationChannel.SCENARIO_SIGNALS),
        (RegimeTraderAgent, ObservationChannel.SCENARIO_SIGNALS),
        (SpoofingAgent, ObservationChannel.SCENARIO_SIGNALS),
        (WashTradingAgent, ObservationChannel.SCENARIO_SIGNALS),
        (MMZOHAgent, ObservationChannel.QUOTE_CALIBRATION),
        (OptionMMZOHAgent, ObservationChannel.OPTION_MODEL),
        (IndexFuturesArbitrageAgent, ObservationChannel.FUTURES_REPLICATION),
        (HBLAgent, ObservationChannel.ORDER_FLOW),
    ],
)
def test_all_existing_strategy_declarations_are_supported(agent_type, channel):
    actor = object.__new__(agent_type)
    if agent_type is HBLAgent:
        actor.L = 37
        actor.grace_period = 2.5
    service = ObservationService(day=0, tick=0)
    expected = (
        ()
        if channel is None
        else (ObservationRequest(channel, lookback=37 if agent_type is HBLAgent else None),)
    )
    if agent_type is HBLAgent:
        expected += (
            ObservationRequest(ObservationChannel.HBL_EVIDENCE, lookback=37, grace_period=2.5),
        )
    assert service.requests_for(actor) == expected


class NewStrategy:
    # No existing agent class/flag is involved in this declaration.
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.position = {7: agent_id}
        self.futures_position = {}
        self.futures_value = {}
        self.cash = {"PLN": 100 * agent_id}
        self.base_currency = "PLN"

    def information_requirements(self):
        return (
            ObservationRequest(ObservationChannel.SCENARIO_SIGNALS),
            ObservationRequest(ObservationChannel.ORDER_FLOW, lookback=13),
        )


def test_generic_requests_use_registered_providers_and_private_owner_scope():
    signals = Mock(return_value=(StrategyInputsView(asset_id=7, sentiment=1),))
    flow = Mock(return_value=())
    timing = PhaseTimings(enabled=True)
    timing.begin_day(0)
    service = ObservationService(
        day=0,
        tick=0,
        timings=timing,
        providers=(
            ObservationProvider(ObservationChannel.SCENARIO_SIGNALS, signals),
            ObservationProvider(ObservationChannel.ORDER_FLOW, flow),
        ),
    )
    controller = TickController(day=0, tick=0)
    a, b = NewStrategy(1), NewStrategy(2)
    with controller.phase(TickPhase.PREPARATION):
        pass
    with controller.phase(TickPhase.DECISION):
        with controller.actor(1):
            first = service.capture_participant(a, {}, {}, agent_id=1, asset_ids=frozenset())
            with pytest.raises(RuntimeError):
                service.capture_participant(b, {}, {}, agent_id=2, asset_ids=frozenset())
        with controller.actor(2):
            second = service.capture_participant(b, {}, {}, agent_id=2, asset_ids=frozenset())
    assert first.cash_for("PLN") == 100
    assert second.cash_for("PLN") == 200
    assert first.position_for(7).quantity == 1
    assert second.position_for(7).quantity == 2
    assert first.strategy_inputs == second.strategy_inputs == signals.return_value
    assert signals.call_count == flow.call_count == 2
    assert flow.call_args.kwargs["lookback"] == 13
    assert flow.call_args.kwargs["asset_ids"] == frozenset()
    stages = {row["stage"]: row["calls"] for row in timing.rows()}
    assert stages == {
        "decision.observations": 2,
        "decision.observations.order_flow": 2,
        "decision.observations.participant": 2,
        "decision.observations.participant.positions": 2,
        "decision.observations.participant.cash": 2,
        "decision.observations.participant.orders_and_pending": 2,
        "decision.observations.participant.completed_reports": 2,
        "decision.observations.strategy_inputs": 2,
    }


def test_explicit_empty_declaration_and_missing_contract():
    class Empty:
        def information_requirements(self):
            return ()

    service = ObservationService(day=0, tick=0)
    assert service.requests_for(Empty()) == ()
    with pytest.raises(AttributeError):
        service.requests_for(object())


@pytest.mark.parametrize("lookback", [None, 0, -1, True, 2.5])
def test_order_flow_request_validates_lookback(lookback):
    with pytest.raises(ValueError):
        ObservationRequest(ObservationChannel.ORDER_FLOW, lookback=lookback)


def test_invalid_duplicate_and_unregistered_requests():
    request = ObservationRequest(ObservationChannel.SCENARIO_SIGNALS)
    with pytest.raises(TypeError):
        ObservationRequest("cash_balances")
    with pytest.raises(ValueError):
        ObservationRequest(ObservationChannel.SCENARIO_SIGNALS, lookback=1)

    class Duplicate:
        def information_requirements(self):
            return request, request

    service = ObservationService(day=0, tick=0)
    with pytest.raises(ValueError, match="Duplicate observation request"):
        service.requests_for(Duplicate())
    with pytest.raises(ValueError, match="No provider"):
        ObservationService(day=0, tick=0, providers=()).requests_for(Duplicate())
    provider = ObservationProvider(request.channel, Mock())
    with pytest.raises(ValueError, match="Duplicate observation provider"):
        ObservationService(day=0, tick=0, providers=(provider, provider))


def test_tick_cache_reuses_public_inputs_and_keeps_allocations_owner_scoped(monkeypatch):
    from marketsim.market.market_data.shared_observations import FuturesHedgePortfolio

    coefficient = Mock(return_value=((9, Decimal("0.25")),))
    distance = Mock(return_value=1.5)
    monkeypatch.setattr(FuturesHedgePortfolio, "index_coefficients", coefficient)
    monkeypatch.setattr(
        "marketsim.market.market_data.shared_observations.option_otm_distance", distance
    )
    option = SimpleNamespace(asset_id=7, r=0.03, volatility=0.2, agents={})
    index = SimpleNamespace(asset_id=8)
    option.agents = {
        9: SimpleNamespace(agent_id=9, group="a"),
        3: SimpleNamespace(agent_id=3, group="a"),
        4: SimpleNamespace(agent_id=4, group="b"),
    }
    shared = SharedObservations(day=0, tick=1)
    a = shared.replication_coefficients(index)
    assert shared.replication_coefficients(index) is a
    assert coefficient.call_count == 1
    assert shared.option_model(option) == (0.03, 0.2)
    assert shared.otm_distance(option) == shared.otm_distance(option) == 1.5
    assert distance.call_count == 1
    assert shared.group_allocation(option, agent_id=9, group="a") == (2, 1)
    assert shared.group_allocation(option, agent_id=3, group="a") == (2, 0)
    assert shared.group_allocation(option, agent_id=4, group="b") == (1, 0)
    with pytest.raises(ValueError, match="not registered"):
        shared.group_allocation(option, agent_id=4, group="a")
    with pytest.raises(RuntimeError, match="another decision tick"):
        shared.require_tick(day=0, tick=2)
    option.volatility = 0.4
    fresh = SharedObservations(day=0, tick=2)
    assert fresh.option_model(option) == (0.03, 0.4)
    assert fresh.replication_coefficients(index) == a
    assert coefficient.call_count == 2
    assert fresh.otm_distance(option) == 1.5
    assert distance.call_count == 2


def test_service_rejects_stale_tick_and_wrong_phase():
    service = ObservationService(day=0, tick=0)
    with pytest.raises(RuntimeError, match="another decision tick"):
        service.require_tick(day=1, tick=0)
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        with pytest.raises(RuntimeError):
            service.capture_participant(NewStrategy(1), {}, {}, agent_id=1, asset_ids=frozenset())


def test_replication_provider_reuses_same_coefficients_for_different_owners(monkeypatch):
    from marketsim.market.market_data.shared_observations import FuturesHedgePortfolio

    class ArbitrageSubscriber(NewStrategy):
        def information_requirements(self):
            return (ObservationRequest(ObservationChannel.FUTURES_REPLICATION),)

    index = SimpleNamespace(asset_id=9, instrument_class="index")
    a, b = ArbitrageSubscriber(1), ArbitrageSubscriber(2)
    venue = SimpleNamespace(
        asset_id=7,
        status="active",
        current_day=0,
        is_tradable=True,
        agents={1: a, 2: b},
        underlying=index,
        own_open_orders=Mock(return_value=()),
        event_queue=SimpleNamespace(own_pending_commands=Mock(return_value=())),
    )
    a.markets = b.markets = {7: venue}
    a.futures_position = {7: 2}
    b.futures_position = {7: -3}
    views = {
        7: SimpleNamespace(
            asset_id=7,
            day=0,
            tick=0,
            instrument_class="future",
            theoretical_price=Decimal("100"),
            instrument=SimpleNamespace(underlying_asset_id=9, multiplier=Decimal("20")),
        )
    }
    calculate = Mock(return_value=((10, Decimal("0.5")),))
    monkeypatch.setattr(FuturesHedgePortfolio, "index_coefficients", calculate)
    service = ObservationService(day=0, tick=0)
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        pass
    result = []
    with controller.phase(TickPhase.DECISION):
        for actor in (a, b):
            with controller.actor(actor.agent_id):
                result.append(
                    service.capture_participant(
                        actor,
                        {7: venue},
                        views,
                        agent_id=actor.agent_id,
                        asset_ids=frozenset({7}),
                    )
                )
    first, second = result
    assert (
        first.arbitrage_inputs.futures[0].coefficients
        is second.arbitrage_inputs.futures[0].coefficients
    )
    assert first.position_for(7).futures_quantity == 2
    assert second.position_for(7).futures_quantity == -3
    calculate.assert_called_once_with(index)
