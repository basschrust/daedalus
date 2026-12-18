"""Dominant front futures get extra executable noise flow, without moving the back curve."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.noise_agent import (
    _FUTURES_PARTICIPATION_FACTOR,
    _futures_liquidity_tier,
)
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY
from marketsim.utils.distributed_ids import OwnedOrderIds
from tests.standalone_actions import StandaloneActions


def _future(asset_id, expiration):
    return SimpleNamespace(
        asset_id=asset_id,
        instrument_class="future",
        expiration=expiration,
        status="active",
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


def _agent(*, first=101, explicit=None, with_history=True):
    markets = {
        m.asset_id: m
        for m in (_future(101, 8), _future(102, 60), _future(103, 120), _future(104, 180))
    }
    volumes = {101: 10000.0, 102: 1000.0, 103: 100.0, 104: 80.0}
    if not with_history:
        volumes = {asset_id: None for asset_id in volumes}
    chosen = {first: markets[first], **{k: v for k, v in markets.items() if k != first}}
    cfg = {
        "future_lam_multiplier": 0.25,
        "future_mean_contracts": 1.5,
        "future_max_order_contracts": 5,
        "future_max_daily_contracts": 10,
        "future_max_position_contracts": 20,
        "max_price_deviation": 0.02,
        "volume_fraction": 0.02,
    }
    if explicit:
        cfg.update(explicit)
    agent = SimpleNamespace(
        markets=chosen,
        option_historical_volume={},
        future_historical_volume=volumes,
        option_daily_orders={},
        future_daily_volume={},
        futures_position={asset: 0 for asset in markets},
        position={},
        configuration=cfg,
        future_explicit_limits=set(explicit or {}),
        lam=0.3,
        sim_time=40,
        group="noise_medium",
        agent_id=800,
        next_order_id=OwnedOrderIds(owner_id=800).next_root,
        current_day=0,
        volume_regime=None,
        q_max=10000,
        mean_spread=1.5,
        withdraw_old=False,
        validity_period=3,
        get_order_price_std=lambda *args, **kwargs: 1.5,
    )
    for market in markets.values():
        market.agents[agent.agent_id] = agent
    return agent, markets


def _act(agent, *, first_draw=0.0, taking_draw=0.0, quantity=1):
    draws = (
        [first_draw, 0.99, 0.99, 0.99]
        if "future_lam_multiplier" in agent.future_explicit_limits
        else [first_draw, taking_draw, 0.99, 0.99, 0.99]
    )
    with (
        patch("marketsim.agent.noise_agent.random.random", side_effect=draws),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=quantity) as draw,
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        StandaloneActions.noise_agent(agent, current_time=1)
    return draw


def test_futures_front_curve_selection_follows_expiry_and_relative_liquidity():
    agent, markets = _agent()
    assert [_futures_liquidity_tier(agent, i) for i in markets] == [0, 1, 2, 2]
    markets[101].status = "expired"
    agent.current_day = 9
    assert [_futures_liquidity_tier(agent, i) for i in markets] == [2, 0, 2, 2]
    markets[102].status = "expired"
    agent.current_day = 61
    # M27 is not dominant over U27: neither should be artificially boosted.
    assert [_futures_liquidity_tier(agent, i) for i in markets] == [2, 2, 2, 2]


@pytest.mark.parametrize(("first", "multiplier"), [(101, 1.8), (102, 1.3), (103, 1.0), (104, 1.0)])
def test_only_front_curve_receives_larger_historical_budget(first, multiplier):
    agent, markets = _agent(first=first)
    draw = _act(agent)
    expected_budget = int(
        agent.future_historical_volume[first] * 0.02 * _FUTURES_PARTICIPATION_FACTOR * multiplier
    )
    expected_mean = expected_budget / (40 * 0.3 * 0.25 * 4.0)
    assert draw.call_args.args[0] == pytest.approx(expected_mean)
    assert markets[first].add_orders.call_count == 1
    assert all(not market.add_orders.called for i, market in markets.items() if i != first)


def test_front_month_crosses_reasonably_priced_quote_more_often():
    front_agent, front_markets = _agent(first=101)
    _act(front_agent, taking_draw=0.45)
    front_order = front_markets[101].add_orders.call_args.args[0][0]
    assert front_order.price == Price(3001)

    distant_agent, distant_markets = _agent(first=103)
    _act(distant_agent, taking_draw=0.45)
    distant_order = distant_markets[103].add_orders.call_args.args[0][0]
    assert distant_order.price == Price(3000)


def test_front_month_wont_cross_quote_far_from_theoretical():
    agent, markets = _agent(first=101)
    markets[101].order_book.get_best_ask.return_value = Price(3500)
    _act(agent, taking_draw=0.0)
    assert markets[101].add_orders.call_args.args[0][0].price == Price(3000)


def test_explicit_activity_and_volume_limits_override_auto_front_boost():
    agent, markets = _agent(first=101, explicit={"future_lam_multiplier": 0.25})
    assert _act(agent).call_args.args[0] == pytest.approx(int(10000 * 0.02) / (40 * 0.3 * 0.25))
    agent, markets = _agent(first=101, explicit={"future_max_daily_contracts": 3})
    _act(agent, quantity=100)
    assert agent.future_daily_volume[101] == 3


def test_synthetic_futures_and_unknown_expiry_do_not_receive_auto_boost():
    agent, markets = _agent(first=101, with_history=False)
    assert _futures_liquidity_tier(agent, 101) == 2
    agent, markets = _agent(first=101)
    del markets[101].expiration
    assert _futures_liquidity_tier(agent, 101) == 2


def test_boosted_participation_is_capped_at_historical_group_share():
    agent, markets = _agent(first=101)
    agent.configuration["volume_fraction"] = 0.9
    draw = _act(agent)
    assert math.isclose(draw.call_args.args[0], 10000 / (40 * 0.3))


def test_boosted_front_budget_is_shared_across_group_not_repeated_per_agent():
    agent, markets = _agent(first=101)
    front = markets[101]
    front.agents = {
        agent.agent_id: agent,
        801: SimpleNamespace(agent_id=801, group="noise_medium"),
        802: SimpleNamespace(agent_id=802, group="noise_medium"),
    }
    draw = _act(agent)
    total = int(10000 * 0.02 * _FUTURES_PARTICIPATION_FACTOR * 1.8)
    first_agent_share = total // 3 + int(total % 3 > 0)
    assert draw.call_args.args[0] == pytest.approx(first_agent_share / (40 * 0.3))
