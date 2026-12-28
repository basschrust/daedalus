from decimal import Decimal
from unittest.mock import Mock, call

import pytest

from marketsim.market.market_data.lifecycle_view import InstrumentLifecycleView
from marketsim.simulator.simulator import Simulator
from marketsim.utils.tick_phases import TickContext, TickPhase


@pytest.fixture
def simulator(tmp_path):
    """Minimal simulator with a real temporary DuckDB repository."""
    sim = Simulator(
        sim_time=3,
        days=2,
        markets={},
        agents={},
        output_dir=tmp_path,
        lob_plot_interval=10,
    )
    yield sim
    sim.repository.connection.close()


def test_initialization(simulator):
    assert simulator.sim_time == 3
    assert simulator.days == 2
    assert simulator.current_time == 0
    assert simulator.day == 0
    assert simulator.markets == {}
    assert simulator.agents == {}


def test_fx_rates_initialized(tmp_path):
    sim = Simulator(
        sim_time=1,
        markets={},
        agents={},
        output_dir=tmp_path,
        fx_rates={
            0: {
                "USD/PLN": 3.80,
                "EUR/PLN": 4.30,
            },
        },
    )

    try:
        assert sim.fx_rate_provider.get_rate(day=0, base="USD", quote="PLN") == Decimal("3.8")

        assert sim.fx_rate_provider.get_rate(day=0, base="EUR", quote="USD") == Decimal(
            "4.30"
        ) / Decimal("3.80")
    finally:
        sim.repository.connection.close()


def test_sod_resets_time_and_initializes_markets_first(simulator):
    events = []

    market = Mock()
    market.initialize_session.side_effect = lambda: events.append("market_sod")
    market.prepare_session_reference_data.side_effect = lambda: events.append("reference")

    agent = Mock()
    agent.sod.side_effect = lambda: events.append("agent_sod")

    simulator.markets = {1: market}
    simulator.agents = {2: agent}
    simulator.current_time = 99

    simulator.sod(day=0)

    assert simulator.current_time == 0
    assert events == ["market_sod", "reference", "agent_sod"]


def test_eod_processes_markets_before_agents(simulator):
    events = []

    market = Mock()
    market.close_session.side_effect = lambda: events.append("close")
    market.finalize_session_prices.side_effect = lambda: events.append("prices")
    market.prepare_expiry.side_effect = lambda: events.append("expiry")
    market.persist_eod.side_effect = lambda: events.append("market_eod")

    agent = Mock()
    agent.prepare_eod_settlement.side_effect = lambda: events.append("margin")
    agent.value_eod.side_effect = lambda: events.append("value")
    agent.persist_eod.side_effect = lambda: events.append("agent_eod")

    simulator.markets = {1: market}
    simulator.agents = {2: agent}

    simulator._session_state = "ready"
    simulator.current_time = simulator.sim_time
    simulator.eod(day=0)

    assert events == ["close", "prices", "expiry", "margin", "market_eod", "value", "agent_eod"]


def test_step_executes_agents_before_markets_and_valuation(simulator):
    events = []

    def observe(label, phase, *, agent_id=None, asset_id=None):
        def callback(**kwargs):
            if label == "market_step":
                assert kwargs.pop("timings") is simulator._phase_timings
            assert kwargs == {"current_time": 0}
            context = TickContext.current()
            assert context is not None
            assert (context.day, context.tick, context.phase) == (0, 0, phase)
            assert context.agent_id == agent_id
            assert context.asset_id == asset_id
            events.append(label)

        return callback

    agent = Mock()
    agent.agent_id = 1
    agent.position = {}
    agent.futures_position = {}
    agent.futures_value = {}
    agent.cash = {}
    agent.base_currency = "PLN"
    agent.information_requirements.return_value = ()

    def decide(*, market_views, participant_view, gateway):
        assert set(market_views) == {2}
        assert participant_view.agent_id == gateway.agent_id == 1
        observe("agent_action", TickPhase.DECISION, agent_id=1)(current_time=gateway.tick)

    agent.take_action.side_effect = decide
    agent.record_valuation.side_effect = observe("valuation", TickPhase.VALUATION)

    market = Mock()
    market.asset_id = 2
    market.status = "active"
    market.instrument_class = "stock"
    market.is_tradable = True
    market.current_day = 0
    market.name = "Test stock"
    market.short_name = "TEST"
    market.currency = "PLN"
    market.last_traded_price = market.reference_price = Decimal("100")
    market.underlying = None
    market.traded_prices = {}
    market._executions = []
    market.own_open_orders.return_value = ()
    market.private_observation_partitions.return_value = ({}, {})
    market.event_queue.own_pending_commands.return_value = ()
    market.agents = {1: agent}
    market.prepare_tick.side_effect = observe("prepare", TickPhase.PREPARATION)
    market.event_queue.seal_tick.side_effect = observe("seal", TickPhase.SEAL)
    market.order_book = Mock()
    market.order_book.resting_orders.return_value = ()

    market.order_book.buy_matched.heap = []
    market.order_book.sell_matched.heap = []
    for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched):
        queue.order_dict = {}
        queue.deleted_ids = set()

    market.order_book.buy_unmatched.peek.return_value = None
    market.order_book.sell_unmatched.peek.return_value = None

    def execute(**kwargs):
        observe("market_step", TickPhase.EXECUTION, asset_id=2)(**kwargs)
        return []

    market.step.side_effect = execute

    simulator.agents = {1: agent}
    simulator.markets = {2: market}

    simulator._session_state = "ready"
    simulator.step()

    assert events == [
        "prepare",
        "agent_action",
        "seal",
        "market_step",
        "valuation",
    ]

    view = simulator.market_views[2]
    assert (view.day, view.tick, view.asset_id) == (0, 0, 2)
    assert view.last_traded_price == Decimal("100")
    market.prepare_tick.assert_called_once_with(current_time=0)
    market.event_queue.seal_tick.assert_called_once_with(current_time=0)
    assert TickContext.current() is None
    agent.take_action.assert_called_once()
    market.step.assert_called_once_with(current_time=0, timings=simulator._phase_timings)
    agent.record_valuation.assert_called_once_with(current_time=0)
    assert simulator.current_time == 1


def test_step_skips_inactive_markets(simulator):
    market = Mock()
    market.status = "expired"
    market.asset_id = 1
    market.instrument_class = "stock"
    market.name = "Expired test stock"
    market.short_name = "EXPIRED"
    market.currency = "PLN"
    market.is_tradable = True
    market.underlying = None
    market.last_traded_price = market.reference_price = Decimal("100")

    simulator.markets = {1: market}

    simulator._session_state = "ready"
    simulator.step()

    market.step.assert_not_called()
    assert simulator.market_views[1].status == "expired"
    assert not simulator.market_views[1].is_tradable
    assert not simulator.market_views[1].order_book.bids
    assert simulator.current_time == 1


def test_run_calls_lifecycle_correct_number_of_times(simulator):
    simulator.sod = Mock()
    simulator.step = Mock()
    simulator.eod = Mock()
    simulator.end_sim = Mock()
    simulator.show_progress_bar = Mock()

    simulator.run()

    assert simulator.sod.call_args_list == [
        call(day=0),
        call(day=1),
    ]

    assert simulator.step.call_count == 6

    assert simulator.eod.call_args_list == [
        call(day=0),
        call(day=1),
    ]

    simulator.end_sim.assert_called_once()


def test_add_agents_registers_agent_and_injects_fx(simulator):
    market = Mock()
    market.asset_id = 7
    market.underlying = None
    market.instrument_class = "stock"
    market.last_traded_price = Decimal(100)
    market.multiplier = 1
    market.margin_rate = 0
    market.expiration = market.strike = market.option_type = market.option_side = None
    market.simulation_dates = market.historical_ohlcv = None
    market.completed_daily_closes = []
    simulator.markets[7] = market

    agent = Mock()
    agent.agent_id = 42
    agent.group = "test"
    agent.get_id.return_value = 42
    agent.configuration = {
        "base_currency": "usd",
        "initial_cash": {
            "USD": 10000,
            "PLN": 5000,
        },
    }
    agent.markets = {7: market}

    simulator.add_agents([agent])

    assert simulator.agents[42] is agent
    assert agent.fx_rate_provider is simulator.fx_rate_provider
    assert agent.base_currency == "USD"

    assert agent.credit_cash.call_count == 2
    assert {c.kwargs["currency"] for c in agent.credit_cash.call_args_list} == {"USD", "PLN"}

    market.register_participant.assert_called_once_with(agent_id=42, group="test")
    agent.bind_market_lifecycle.assert_called_once_with(views=simulator._lifecycle_views)
    assert isinstance(simulator._lifecycle_views[7], InstrumentLifecycleView)


def test_create_agents_resolves_selected_markets(simulator):
    market_a = Mock()
    market_b = Mock()

    simulator.markets = {
        10: market_a,
        20: market_b,
    }
    simulator.market_map = {
        "stock_a": 10,
        "stock_b": 20,
    }
    simulator.add_agent_group = Mock()

    simulator.create_agents(
        agent_group={
            "agent_class": "NoiseAgent",
            "number": 1,
            "markets": ["stock_b"],
        },
        group_name="test_agents",
    )

    kwargs = simulator.add_agent_group.call_args.kwargs

    assert kwargs["markets"] == [market_b]
    assert kwargs["group_name"] == "test_agents"


def test_create_agents_all_markets(simulator):
    market_a = Mock()
    market_b = Mock()

    simulator.markets = {10: market_a, 20: market_b}
    simulator.add_agent_group = Mock()

    simulator.create_agents(
        agent_group={
            "agent_class": "NoiseAgent",
            "number": 1,
            "markets": "ALL",
        },
        group_name="global_agents",
    )

    kwargs = simulator.add_agent_group.call_args.kwargs

    assert kwargs["markets"] == [market_a, market_b]
