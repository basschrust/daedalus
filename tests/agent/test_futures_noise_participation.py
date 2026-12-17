"""Historical futures participation is shared, bounded and opt-out compatible."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.noise_agent import (
    _FUTURES_ACTIVITY_FACTOR,
    _FUTURES_PARTICIPATION_FACTOR,
)
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY
from marketsim.utils.distributed_ids import OwnedOrderIds
from tests.standalone_actions import StandaloneActions


def _market():
    return SimpleNamespace(
        instrument_class="future",
        asset_id=101,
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


def _agent(market, *, volume=1000.0, explicit=False, group="noise_medium", agent_id=800):
    settings = {
        "future_lam_multiplier": 0.25,
        "future_mean_contracts": 1.5,
        "future_max_order_contracts": 5,
        "future_max_daily_contracts": 10,
        "future_max_position_contracts": 20,
        "max_price_deviation": 0.02,
        "volume_fraction": 0.075,
    }
    agent = SimpleNamespace(
        markets={101: market},
        option_historical_volume={},
        future_historical_volume={101: volume},
        option_daily_orders={},
        future_daily_volume={},
        futures_position={101: 0},
        position={},
        configuration=settings,
        future_explicit_limits={"future_lam_multiplier"} if explicit else set(),
        lam=0.3,
        sim_time=40,
        group=group,
        agent_id=agent_id,
        next_order_id=OwnedOrderIds(owner_id=agent_id).next_root,
        current_day=0,
        q_max=10000,
        mean_spread=1.5,
        withdraw_old=False,
        validity_period=3,
        get_order_price_std=lambda *args, **kwargs: 0.0,
    )
    market.agents[agent_id] = agent
    return agent


def test_history_based_futures_increase_both_activity_and_group_budget():
    market = _market()
    agent = _agent(market)

    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.29) as random,
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=1) as poisson,
    ):
        StandaloneActions.noise_agent(agent, current_time=1)

    assert _FUTURES_PARTICIPATION_FACTOR == 8.5
    assert _FUTURES_ACTIVITY_FACTOR == 4.0
    assert random.called
    assert market.add_orders.call_count == 1
    expected_budget = int(1000 * min(1.0, 0.075 * _FUTURES_PARTICIPATION_FACTOR))
    expected_activity = min(1.0, agent.lam * 0.25 * _FUTURES_ACTIVITY_FACTOR)
    assert poisson.call_args.args[0] == pytest.approx(expected_budget / (40 * expected_activity))
    assert agent.future_daily_volume[101] == 1


def test_futures_group_budget_is_never_multiplied_per_agent():
    market = _market()
    agents = [_agent(market, agent_id=800 + n) for n in range(3)]
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=9999),
    ):
        # Agent positions are intentionally static here to isolate submitted-volume caps.
        for tick in range(1, 21):
            for agent in agents:
                StandaloneActions.noise_agent(agent, current_time=tick)

    total_budget = int(1000 * min(1, 0.075 * _FUTURES_PARTICIPATION_FACTOR))
    assert sum(a.future_daily_volume.get(101, 0) for a in agents) == total_budget
    assert sorted(a.future_daily_volume.get(101, 0) for a in agents) == [212, 212, 213]
    assert (
        sum(order.quantity for call in market.add_orders.call_args_list for order in call.args[0])
        == total_budget
    )


def test_explicit_activity_multiplier_keeps_original_participation():
    market = _market()
    agent = _agent(market, explicit=True)
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=1) as poisson,
    ):
        StandaloneActions.noise_agent(agent, current_time=1)
    # Historical 0.075 fraction, without automatic 8.5x group participation.
    # Activity is 0.3 * 0.25, without automatic 4x arrival boost.
    assert poisson.call_args.args == pytest.approx((75 / (40 * 0.3 * 0.25),))
    assert agent.future_daily_volume[101] == 1


def test_zero_history_does_not_create_futures_orders():
    market = _market()
    agent = _agent(market, volume=0.0)
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=9999),
    ):
        StandaloneActions.noise_agent(agent, current_time=1)
    market.add_orders.assert_not_called()
