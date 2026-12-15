"""Sparse WIG20 option orders and maker quoting: no new YAML settings."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from marketsim.agent.helpers.mm_instrument_limits import InstrumentLimitMixin
from marketsim.agent.noise_agent import NoiseAgent
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.utils.distributed_ids import OwnedOrderIds


def _index_option(*, observed: float | None = 0.0, strike: float = 4000.0):
    market = SimpleNamespace(
        instrument_class="option",
        asset_id=7,
        name="OW20X",
        status="active",
        historical_ohlcv=(
            None if observed is None else pd.DataFrame({"volume": [observed, observed]})
        ),
        last_traded_price=Price(40),
        underlying=SimpleNamespace(
            asset_id=99,
            instrument_class="index",
            last_traded_price=Price(4000),
        ),
        strike=strike,
        volatility=0.2,
        expiration=60,
        option_side="CALL",
        current_day=0,
        r=0.0,
        agents={n: SimpleNamespace(group="noise_wide", agent_id=n) for n in range(8)},
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=Price(39.9)),
            get_best_ask=MagicMock(return_value=Price(40.1)),
        ),
        get_theoretical_price=MagicMock(return_value=Price(40)),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
    )
    return market


def _noise_stub(market, observed):
    return SimpleNamespace(
        markets={market.asset_id: market},
        option_historical_volume={market.asset_id: observed},
        future_historical_volume={},
        option_daily_orders={},
        configuration={
            "option_otm_activity_strength": 1.2,
            "option_otm_size_strength": 0.8,
            "option_otm_threshold": 0.75,
            "max_price_deviation": 0.02,
            "volume_fraction": 0.003,
        },
        q_max=10000,
        lam=0.2,
        sim_time=40,
        group="noise_wide",
        agent_id=800,
        next_order_id=OwnedOrderIds(owner_id=800).next_root,
        current_day=0,
        position={market.asset_id: 0},
        withdraw_old=False,
        validity_period=3,
        mean_spread=4.0,
        get_order_price_std=lambda *args, **kwargs: 0.0,
    )


@pytest.mark.parametrize("observed", [None, 0.0, 0.25, 1.0, 2.0])
def test_sparse_index_option_one_contract_and_daily_cap(observed):
    market = _index_option(observed=observed)
    agent = _noise_stub(market, observed)
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
    ):
        NoiseAgent.take_action(agent, current_time=1)
        NoiseAgent.take_action(agent, current_time=2)
    assert market.add_orders.call_count == 1
    order = market.add_orders.call_args.args[0][0]
    assert order.quantity == 1
    assert order.order_type == BUY
    assert order.price == Price(40.1)  # a controlled liquidity-taking order
    assert agent.option_daily_orders[7] == 1


def test_sparse_option_arrivals_are_rare_not_per_tick():
    market = _index_option(observed=0)
    agent = _noise_stub(market, 0)
    # 0.08 contracts/day, 8 agents, 40 ticks => p = 0.00025/tick.
    with patch("marketsim.agent.noise_agent.random.random", return_value=0.0003):
        NoiseAgent.take_action(agent, current_time=1)
    market.add_orders.assert_not_called()


def test_untraded_non_index_options_keep_existing_no_trade_policy():
    market = _index_option(observed=0)
    market.underlying.instrument_class = "stock"
    agent = _noise_stub(market, 0)
    with patch("marketsim.agent.noise_agent.random.random", return_value=0):
        NoiseAgent.take_action(agent, current_time=1)
    market.add_orders.assert_not_called()


def test_deep_otm_options_arrive_less_often():
    atm = _index_option(observed=0)
    far = _index_option(observed=0, strike=6000)
    atm_agent, far_agent = _noise_stub(atm, 0), _noise_stub(far, 0)
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0001),
        patch("marketsim.agent.noise_agent.random.choice", return_value=SELL),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0),
    ):
        NoiseAgent.take_action(atm_agent, current_time=1)
        NoiseAgent.take_action(far_agent, current_time=1)
    atm.add_orders.assert_called_once()
    far.add_orders.assert_not_called()


class _Limits(InstrumentLimitMixin):
    position = {7: 0}
    futures_position = {}


def test_positive_but_tiny_option_history_retains_quote_capacity():
    market = _index_option(observed=0.25)
    market.is_tradable = True
    mm = _Limits()
    mm.initialize_instrument_limits(
        {7: market},
        {"K": 3, "q_max": 300, "option_inventory_fraction": 1.0},
    )
    assert mm.q_max_by_asset[7] == 8
    assert mm.daily_volume_limit_by_asset[7] == 12
    assert mm.limited_quote_sizes(7, 1, 3) == (1, 1)


def test_zero_history_still_requires_explicit_maker_permission():
    market = _index_option(observed=0)
    market.is_tradable = True
    mm = _Limits()
    mm.initialize_instrument_limits({7: market}, {"K": 3, "q_max": 300})
    assert mm.limited_quote_sizes(7, 1, 3) == (0, 0)
    mm.initialize_instrument_limits(
        {7: market}, {"K": 3, "q_max": 300, "option_quote_untraded": True}
    )
    assert mm.limited_quote_sizes(7, 1, 3) == (1, 1)


def test_market_maker_quotes_every_sparse_series_at_rebalance():
    markets = [_index_option(observed=value) for value in (0.0, 0.25)]
    for number, market in enumerate(markets):
        market.asset_id = 7 + number
        market.is_tradable = True
    maker = SimpleNamespace(
        option_markets={market.asset_id: market for market in markets},
        agent_id=999,
        next_order_id=OwnedOrderIds(owner_id=999).next_root,
        logger=SimpleNamespace(info=lambda *args: None),
        current_day=0,
        configuration={
            "option_otm_threshold": 0.75,
            "option_otm_spread_strength": 0.0,
            "option_otm_size_strength": 0.0,
        },
        volume_by_asset={7: 1, 8: 1},
        daily_volume_limit_by_asset={7: 60, 8: 12},
        daily_executed_volume_by_asset={7: 0, 8: 0},
        omega=Decimal("0.02"),
        xi=Decimal("0.01"),
        K=3,
        sim_time=40,
        rebalance_period=5,
        should_rebalance=lambda **kwargs: True,
        limited_quote_sizes=lambda asset_id, desired, levels: (1, 1),
        calculate_greeks=lambda: None,
        hedge=lambda **kwargs: None,
    )
    OptionMMZOHAgent.take_action(maker, current_time=0)
    for market in markets:
        placed = market.add_orders.call_args.args[0]
        assert {order.order_type for order in placed} == {BUY, SELL}
        assert all(order.quantity >= 1 for order in placed)
