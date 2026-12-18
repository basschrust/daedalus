"""SpoofingAgent draws from the per-agent RNG, never Python's global RNG."""

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from marketsim.agent.spoofing import SpoofingAgent
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from marketsim.utils.seed import derive_seed
from tests.standalone_actions import StandaloneActions


def _order_sides(root_seed: int) -> tuple[int, ...]:
    market = SimpleNamespace(
        asset_id=17,
        last_traded_price=Price(100),
        withdraw_all=MagicMock(),
        add_orders=MagicMock(),
    )
    agent = SpoofingAgent.__new__(SpoofingAgent)
    agent.portfolio = Portfolio(agent_id=31, instrument_classes={})
    agent.agent_id = 31
    agent.current_day = 0
    agent.markets = {market.asset_id: market}
    agent.spoofing_times = range(16)
    agent.order_size = 2
    agent.spoofing_size = 10
    agent.rng = np.random.default_rng(derive_seed(root_seed, "agent", agent.agent_id))

    sides = []
    for tick in range(16):
        StandaloneActions.run(agent, current_time=tick)
        regular, spoofing = market.add_orders.call_args.args[0]
        assert regular.order_type == -spoofing.order_type
        sides.append(spoofing.order_type)
    return tuple(sides)


def test_spoofing_repeatable_for_same_scenario_seed():
    assert _order_sides(12345) == _order_sides(12345)


def test_spoofing_changes_with_scenario_seed():
    assert _order_sides(12345) != _order_sides(12346)


def test_spoofing_does_not_consume_python_global_random_state():
    random.seed(9876)
    before = random.getstate()
    expected = _order_sides(12345)
    assert random.getstate() == before

    for _ in range(500):
        random.random()
    assert _order_sides(12345) == expected
