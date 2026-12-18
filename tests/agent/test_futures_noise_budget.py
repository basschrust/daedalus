"""Futures noise shares historical contracts across a group, not per agent."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from marketsim.agent.noise_agent import NoiseAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY
from tests.standalone_actions import StandaloneActions


def test_futures_history_budget_is_shared_across_group(tmp_path):
    market = SimpleNamespace(
        asset_id=101,
        instrument_class="future",
        historical_ohlcv=pd.DataFrame({"volume": [1000, 1000, 1000]}),
        last_traded_price=Price(3000),
        calculate_theoretical_value=MagicMock(return_value=Price(3000)),
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=Price(2999)),
            get_best_ask=MagicMock(return_value=Price(3001)),
        ),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
        agents={},
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agents = [
            NoiseAgent(
                markets=[market],
                repository=MagicMock(),
                group="noise",
                configuration={
                    "lam": 1,
                    "future_lam_multiplier": 1,
                    "volume_fraction": 0.006,
                },
                output_dir=tmp_path,
            )
            for _ in range(3)
        ]
    market.agents = {agent.agent_id: agent for agent in agents}
    for agent in agents:
        agent.sim_time = 20

    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=100),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        for agent in agents:
            StandaloneActions.run(agent, current_time=1)
            StandaloneActions.run(agent, current_time=2)

    # 1000 historical daily contracts * 0.006 group participation = 6.
    orders = [call.args[0][0] for call in market.add_orders.call_args_list]
    assert len(orders) == 3
    assert [order.quantity for order in orders] == [2, 2, 2]
    assert sum(order.quantity for order in orders) == 6


def test_futures_zero_historical_volume_produces_no_noise_orders(tmp_path):
    market = SimpleNamespace(
        asset_id=101,
        instrument_class="future",
        historical_ohlcv=pd.DataFrame({"volume": [0, 0]}),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
        agents={},
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={"lam": 1, "future_lam_multiplier": 1, "volume_fraction": 0.1},
            output_dir=tmp_path,
        )
    with patch("marketsim.agent.noise_agent.random.random", return_value=0):
        StandaloneActions.run(agent, current_time=1)
    market.add_orders.assert_not_called()


def test_futures_history_calibration_not_capped_by_synthetic_defaults(tmp_path):
    """The former 1.5/order, 5/order, 10/day ceilings caused near-zero volume."""
    market = SimpleNamespace(
        asset_id=101,
        instrument_class="future",
        historical_ohlcv=pd.DataFrame({"volume": [20000, 20000]}),
        last_traded_price=Price(3000),
        calculate_theoretical_value=MagicMock(return_value=Price(3000)),
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=Price(2999)),
            get_best_ask=MagicMock(return_value=Price(3001)),
        ),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
        agents={},
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            group="noise",
            configuration={"lam": 1, "future_lam_multiplier": 1, "volume_fraction": 0.01},
            output_dir=tmp_path,
        )
    agent.sim_time = 20
    market.agents = {agent.agent_id: agent}
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=30) as poisson,
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)
    order = market.add_orders.call_args.args[0][0]
    assert poisson.call_args.args == (10.0,)
    assert order.quantity == 30
    assert agent.future_daily_volume[101] == 30


def test_explicit_futures_limits_are_still_respected(tmp_path):
    market = SimpleNamespace(
        asset_id=101,
        instrument_class="future",
        historical_ohlcv=pd.DataFrame({"volume": [20000]}),
        last_traded_price=Price(3000),
        calculate_theoretical_value=MagicMock(return_value=Price(3000)),
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=Price(2999)),
            get_best_ask=MagicMock(return_value=Price(3001)),
        ),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
        agents={},
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={
                "lam": 1,
                "future_lam_multiplier": 1,
                "volume_fraction": 0.01,
                "future_mean_contracts": 2,
                "future_max_order_contracts": 4,
                "future_max_position_contracts": 8,
                "future_max_daily_contracts": 3,
            },
            output_dir=tmp_path,
        )
    agent.sim_time = 20
    market.agents = {agent.agent_id: agent}
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=20) as poisson,
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)
    assert poisson.call_args.args == (2.0,)
    assert market.add_orders.call_args.args[0][0].quantity == 3
