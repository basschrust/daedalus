"""Passive control actors must not perturb existing market or RNG trajectories."""

import pickle
import random
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from marketsim.agent.passive_agent import PassiveAgent
from marketsim.simulator import simulator as simulator_module
from marketsim.simulator.simulator import Simulator
from marketsim.utils.distributed_ids import StableIdPlan
from marketsim.utils.id_generator import IdGenerator, use_id_generator
from marketsim.utils.seed import philox_rng


def rng_state(agent):
    # NumPy's Philox state contains arrays; compare the exact serialized state.
    streams = getattr(agent, "rng_streams", None)
    return (
        pickle.dumps(agent.rng.bit_generator.state),
        streams.snapshot() if streams is not None else None,
    )


def test_passive_action_never_touches_markets_or_randomness(tmp_path, monkeypatch):
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    owner = IdGenerator()
    market = SimpleNamespace(asset_id=0, instrument_class="stock", status="active")
    with use_id_generator(owner):
        agent = PassiveAgent(
            markets=[market], repository=Mock(), configuration={}, output_dir=tmp_path
        )
    agent.rng = philox_rng(123)
    assert agent.get_id() == 0
    assert agent.markets == {0: market}
    assert agent.get_pos_value() == 0.0
    initial_ids = owner.snapshot()
    initial_rng = rng_state(agent)
    global_random = random.getstate()
    global_numpy = pickle.dumps(np.random.get_state())
    initial_position = agent.position.copy()
    initial_cash = agent.cash.copy()
    # Any market access in take_action, even iteration, is forbidden.
    agent.markets = Mock()
    agent.next_order_id = Mock(side_effect=AssertionError("Passive agent allocated an order"))
    for _ in range(100):
        assert agent.take_action(market_views={}, participant_view=Mock(), gateway=Mock()) is None
    assert not agent.markets.mock_calls
    agent.next_order_id.assert_not_called()
    assert owner.snapshot() == initial_ids
    assert rng_state(agent) == initial_rng
    assert random.getstate() == global_random
    assert pickle.dumps(np.random.get_state()) == global_numpy
    assert agent.position == initial_position
    assert agent.cash == initial_cash
    assert not agent.trade_history


@pytest.mark.parametrize("assignment", ["ALL", ["PKO"]])
def test_passive_yaml_group_preserves_real_trading_trajectory(tmp_path, monkeypatch, assignment):
    # Real Simulator, Stock, NoiseAgent, EventQueue and FourHeap. Only persistence
    # and file loggers are replaced to keep this deterministic test lightweight.
    monkeypatch.setattr(simulator_module, "create_repository", lambda **kw: Mock())
    monkeypatch.setattr("marketsim.agent.agent.setup_agent_logger", lambda **kw: Mock())
    monkeypatch.setattr(
        "marketsim.market.instruments.security.setup_market_logger", lambda **kw: Mock()
    )
    markets = {
        "PKO": {"name": "PKO", "reference_price": 100, "market_type": "continuous"},
        "PZU": {"name": "PZU", "reference_price": 50, "market_type": "continuous"},
    }
    agents = {
        "noise": {
            "agent_class": "NoiseAgent",
            "number": 6,
            "markets": "ALL",
            "config": {
                "lam": 1.0,
                "mean_volume": 3.0,
                "stock_coverage_fraction": 1.0,
                "mean_spread": 0.0,
                "initial_cash": {"PLN": 100000},
            },
        },
    }
    treated = {
        **agents,
        "passive_control": {
            "agent_class": "PassiveAgent",
            "number": 1,
            "markets": assignment,
        },
    }
    common = dict(sim_time=12, days=1, seed=67, lob_plot_interval=1000)
    a = Simulator(
        **common, markets=deepcopy(markets), agents=deepcopy(agents), output_dir=tmp_path / "a"
    )
    b = Simulator(
        **common, markets=deepcopy(markets), agents=deepcopy(treated), output_dir=tmp_path / "b"
    )
    assert list(a.agents) == list(range(6))
    assert list(b.agents) == list(range(7))
    assert list(a.markets) == list(b.markets) == [0, 1]
    passive = b.agents[6]
    assert isinstance(passive, PassiveAgent)
    assert set(passive.markets) == ({0, 1} if assignment == "ALL" else {0})
    for market_id, market in b.markets.items():
        assert (6 in market.agents) == (market_id in passive.markets)
    base_plan = StableIdPlan.read(tmp_path / "a" / "actor_id_plan.json")
    treated_plan = StableIdPlan.read(tmp_path / "b" / "actor_id_plan.json")
    treated_plan.require_extension_of(base_plan)
    unused_rng = rng_state(passive)
    unused_ids = passive.order_ids.snapshot()
    a.sod(day=0)
    b.sod(day=0)
    for _ in range(common["sim_time"]):
        a.step()
        b.step()
        for agent_id, left in a.agents.items():
            right = b.agents[agent_id]
            assert left.actor_key == right.actor_key
            assert rng_state(left) == rng_state(right)
            assert left.rng_streams.snapshot() == right.rng_streams.snapshot()
            assert left.order_ids.snapshot() == right.order_ids.snapshot()
            assert left.position == right.position
            assert left.cash == right.cash
            assert left.portfolio_value == right.portfolio_value
        for market_id, left in a.markets.items():
            right = b.markets[market_id]
            assert left.submitted_orders == right.submitted_orders
            assert left._order_arrivals == right._order_arrivals
            assert left._executions == right._executions
            assert left._order_remainders == right._order_remainders
            assert left._order_cancellations == right._order_cancellations
            assert left.traded_prices == right.traded_prices
            assert left.last_traded_price == right.last_traded_price
            assert left.event_queue.rand.getstate() == right.event_queue.rand.getstate()
            assert left.child_ids.snapshot() == right.child_ids.snapshot()
        assert rng_state(passive) == unused_rng
        assert passive.order_ids.snapshot() == unused_ids
        assert not any(passive.position.values())
        assert not passive.trade_history
    # Avoid a vacuous pass on a market that never traded.
    assert any(market.submitted_orders for market in a.markets.values())
    assert any(market._executions for market in a.markets.values())
