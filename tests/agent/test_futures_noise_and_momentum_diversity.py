"""Regression checks for automatic futures liquidity and momentum diversity."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from marketsim.agent.momentum import MomentumAgent
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.agent.relative_momentum_agent import RelativeMomentumAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY
from tests.standalone_actions import StandaloneActions


def _market():
    return SimpleNamespace(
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


def test_automatic_futures_liquidity_is_shared_within_group(tmp_path):
    market = _market()
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agents = [
            NoiseAgent(
                markets=[market],
                repository=MagicMock(),
                group="noise_medium",
                configuration={"lam": 1, "volume_fraction": 0.02},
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
        for tick in range(1, 11):
            for agent in agents:
                StandaloneActions.run(agent, current_time=tick)

    # The automatic 8.5x futures recovery is a GROUP budget, not a per-agent
    # multiplier: 1000 historical contracts * 0.02 * 8.5 = 170 contracts.
    orders = [call.args[0][0] for call in market.add_orders.call_args_list]
    assert sum(order.quantity for order in orders) == 170
    assert sorted(agent.future_daily_volume[101] for agent in agents) == [56, 57, 57]


def test_futures_noise_can_take_fairly_priced_available_liquidity(tmp_path):
    market = _market()
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            group="noise_medium",
            configuration={"lam": 1, "volume_fraction": 0.02},
            output_dir=tmp_path,
        )
    market.agents = {agent.agent_id: agent}
    agent.sim_time = 20
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=2),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)

    order = market.add_orders.call_args.args[0][0]
    assert order.order_type == BUY
    assert order.price == Price(3001)


def test_futures_noise_does_not_cross_implausibly_wide_quote(tmp_path):
    market = _market()
    market.order_book.get_best_ask.return_value = Price(3500)
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            group="noise_medium",
            configuration={"lam": 1, "volume_fraction": 0.02},
            output_dir=tmp_path,
        )
    market.agents = {agent.agent_id: agent}
    agent.sim_time = 20
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=2),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)

    order = market.add_orders.call_args.args[0][0]
    assert order.price == Price(3000)


def test_momentum_agents_keep_distinct_stable_horizons(tmp_path):
    market = MagicMock()
    market.asset_id = 101
    market.instrument_class = "stock"
    market.last_traded_price = Price(100)
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agents = [
            MomentumAgent(
                markets=[market],
                repository=MagicMock(),
                group="momentum_fast",
                configuration={"period": 5, "threshold": 0.001},
                output_dir=tmp_path,
            )
            for _ in range(5)
        ]
    assert sorted({agent.period for agent in agents}) == [3, 4, 5, 6, 8]
    assert all(agent.threshold > 0 for agent in agents)
    assert len({agent.threshold for agent in agents}) > 1


def test_daily_momentum_agents_have_different_signal_windows(tmp_path):
    market = MagicMock()
    market.asset_id = 101
    market.instrument_class = "stock"
    market.last_traded_price = Price(100)
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agents = [
            MomentumAgent(
                markets=[market],
                repository=MagicMock(),
                group="momentum_slow",
                configuration={"daily_lookback": 10},
                output_dir=tmp_path,
            )
            for _ in range(5)
        ]
    assert sorted({agent.daily_lookback for agent in agents}) == [6, 8, 10, 13, 16]


def test_relative_momentum_diversifies_selection_windows(tmp_path):
    market = MagicMock()
    market.asset_id = 101
    market.instrument_class = "stock"
    market.last_traded_price = Price(100)
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agents = [
            RelativeMomentumAgent(
                markets=[market],
                repository=MagicMock(),
                group="relative_momentum",
                configuration={"lookback_sessions": 252, "portfolio_size": 10},
                output_dir=tmp_path,
            )
            for _ in range(4)
        ]
    assert sorted({agent.settings.lookback_sessions for agent in agents}) == [
        126,
        164,
        214,
        252,
    ]
    assert {agent.settings.portfolio_size for agent in agents} == {8, 10, 12}


def test_futures_default_remains_backwards_compatible(tmp_path):
    market = _market()
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(markets=[market], repository=MagicMock(), output_dir=tmp_path)
    assert agent.configuration["future_lam_multiplier"] == 0.25


def test_synthetic_futures_with_zero_dispersion_preserve_fair_price(tmp_path):
    market = _market()
    market.historical_ohlcv = None
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={"lam": 1},
            output_dir=tmp_path,
        )
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=2),
        patch.object(agent, "get_order_price_std", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)
    assert market.add_orders.call_args.args[0][0].price == Price(3000)


def test_historical_futures_zero_dispersion_preserves_fair_price(tmp_path):
    market = _market()
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={"lam": 1, "volume_fraction": 0.02},
            output_dir=tmp_path,
        )
    market.agents = {agent.agent_id: agent}
    agent.sim_time = 20
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=2),
        patch.object(agent, "get_order_price_std", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.run(agent, current_time=1)
    assert market.add_orders.call_args.args[0][0].price == Price(3000)


def test_explicit_futures_multiplier_preserves_legacy_arrival_rate(tmp_path):
    market = _market()
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={
                "lam": 1,
                "volume_fraction": 0.02,
                "future_lam_multiplier": 0.25,
            },
            output_dir=tmp_path,
        )
    market.agents = {agent.agent_id: agent}
    agent.sim_time = 20
    with patch("marketsim.agent.noise_agent.random.random", return_value=0.5):
        StandaloneActions.run(agent, current_time=1)
    market.add_orders.assert_not_called()
