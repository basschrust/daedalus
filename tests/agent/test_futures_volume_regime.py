"""Futures daily activity uses the existing shared VolumeRegime without YAML changes."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.noise_agent import _FUTURES_PARTICIPATION_FACTOR
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY
from marketsim.market.volume_regime import VolumeRegime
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


def _agent(
    market,
    *,
    agent_id=800,
    day=0,
    regime=None,
    explicit=False,
    volume=1000.0,
    explicit_daily_limit=None,
):
    config = {
        "future_lam_multiplier": 0.25,
        "future_mean_contracts": 1.5,
        "future_max_order_contracts": 5,
        "future_max_daily_contracts": 10,
        "future_max_position_contracts": 20,
        "max_price_deviation": 0.02,
        "volume_fraction": 0.02,
    }
    limits = set()
    if explicit:
        limits.add("future_lam_multiplier")
    if explicit_daily_limit is not None:
        limits.add("future_max_daily_contracts")
        config["future_max_daily_contracts"] = explicit_daily_limit
    agent = SimpleNamespace(
        markets={101: market},
        option_historical_volume={},
        future_historical_volume={101: volume},
        option_daily_orders={},
        future_daily_volume={},
        futures_position={101: 0},
        position={},
        configuration=config,
        future_explicit_limits=limits,
        lam=0.3,
        sim_time=40,
        group="noise_medium",
        agent_id=agent_id,
        next_order_id=OwnedOrderIds(owner_id=agent_id).next_root,
        current_day=day,
        volume_regime=regime,
        q_max=10000,
        mean_spread=1.5,
        withdraw_old=False,
        validity_period=3,
        get_order_price_std=lambda *args, **kwargs: 0.0,
    )
    market.agents[agent_id] = agent
    return agent


def _act(agent, tick=1, poisson_result=9999):
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=poisson_result) as draw,
    ):
        StandaloneActions.noise_agent(agent, current_time=tick)
    return draw


def test_futures_budget_and_arrivals_share_one_daily_factor():
    market = _market()
    regime = SimpleNamespace(factor=MagicMock(return_value=2.25))
    agents = [_agent(market, agent_id=800 + i, regime=regime) for i in range(3)]
    draws = [_act(agent, poisson_result=1) for agent in agents]

    budget = int(1000 * 0.02 * _FUTURES_PARTICIPATION_FACTOR * 2.25)
    assert budget == 382
    allowances = [128, 127, 127]
    expected_arrival = min(1.0, 0.3 * 0.25 * 4.0 * math.sqrt(2.25))
    for allowance, draw in zip(allowances, draws):
        assert draw.call_args.args[0] == pytest.approx(allowance / (40 * expected_arrival))
    for tick in range(2, 22):
        for agent in agents:
            _act(agent, tick=tick)
    assert sorted(agent.future_daily_volume[101] for agent in agents) == [127, 127, 128]
    assert sum(agent.future_daily_volume[101] for agent in agents) == budget
    assert regime.factor.call_count == 3 * (1 + 20)
    regime.factor.assert_any_call(0, 101)


def test_futures_regime_changes_budget_across_sessions_and_is_reproducible():
    factors = VolumeRegime(seed=67)
    same_seed = VolumeRegime(seed=67)
    values = [factors.factor(day, 101) for day in range(30)]
    assert all(value > 0 and math.isfinite(value) for value in values)
    assert values == [same_seed.factor(day, 101) for day in range(30)]
    assert len({int(1000 * 0.02 * _FUTURES_PARTICIPATION_FACTOR * v) for v in values}) > 5
    assert any(value > 1 for value in values)
    assert any(value < 1 for value in values)
    # Calling for the same day returns exactly the same group-wide factor.
    assert factors.factor(5, 101) == factors.factor(5, 101)


def test_explicit_activity_override_ignores_futures_regime():
    market = _market()
    regime = SimpleNamespace(factor=MagicMock(return_value=5.0))
    agent = _agent(market, regime=regime, explicit=True)
    draw = _act(agent)
    assert agent.future_daily_volume[101] == 20
    assert draw.call_args.args == pytest.approx((20 / (40 * 0.3 * 0.25),))
    regime.factor.assert_not_called()


def test_explicit_daily_cap_remains_authoritative():
    market = _market()
    regime = SimpleNamespace(factor=MagicMock(return_value=5.0))
    agent = _agent(market, regime=regime, explicit_daily_limit=3)
    _act(agent)
    assert agent.future_daily_volume[101] == 3


def test_no_regime_retains_previous_futures_budget():
    market = _market()
    agent = _agent(market)
    for tick in range(1, 21):
        _act(agent, tick=tick)
    assert agent.future_daily_volume[101] == int(1000 * 0.02 * _FUTURES_PARTICIPATION_FACTOR)


def test_invalid_futures_regime_factor_rejected():
    market = _market()
    regime = SimpleNamespace(factor=lambda day, asset: float("nan"))
    agent = _agent(market, regime=regime)
    with pytest.raises(ValueError, match="Invalid futures volume regime factor"):
        _act(agent)
