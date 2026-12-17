"""Private marginal inventory values for the active stock NoiseAgent."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.noise_agent import NoiseAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY, SELL
from tests.standalone_actions import StandaloneActions


@pytest.fixture
def make_agent(tmp_path):
    def factory(*, instrument_class="stock", asset_id=101, config=None):
        market = SimpleNamespace(
            asset_id=asset_id,
            instrument_class=instrument_class,
            last_traded_price=Price(100),
            order_book=SimpleNamespace(
                get_best_bid=MagicMock(return_value=Price(99)),
                get_best_ask=MagicMock(return_value=Price(101)),
            ),
            add_orders=MagicMock(),
            withdraw_all=MagicMock(),
        )
        if instrument_class == "future":
            market.calculate_theoretical_value = MagicMock(return_value=Price(100))
        if instrument_class == "option":
            market.get_theoretical_price = MagicMock(return_value=Price(100))
        with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
            agent = NoiseAgent(
                markets=[market],
                repository=MagicMock(),
                configuration={"lam": 1, "max_price_deviation": 0.20, **(config or {})},
                output_dir=tmp_path,
            )
        return agent, market

    return factory


def act(agent, *, side=BUY):
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=side),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
        patch("marketsim.agent.noise_agent.np.random.poisson", return_value=3),
    ):
        StandaloneActions.run(agent, current_time=1)


def order(market):
    assert market.add_orders.called
    return market.add_orders.call_args.args[0][0]


def test_stock_order_uses_private_value_for_its_whole_quantity(make_agent):
    agent, market = make_agent()
    with (
        patch.object(agent, "get_order_quantity", return_value=37),
        patch.object(agent, "get_order_price_std", return_value=10.0),
        patch.object(agent.private_values, "value_for_order", return_value=0.5) as pv,
    ):
        act(agent)
    submitted = order(market)
    assert submitted.quantity == 37
    assert submitted.price == Price(106)  # 101 ask + 10 * 0.5
    pv.assert_called_once_with(position=0, order_type=BUY, quantity=37, asset_id=101)


def test_inventory_changes_private_value_and_limit_price(make_agent):
    agent, market = make_agent()
    with (
        patch.object(agent, "get_order_quantity", return_value=50),
        patch.object(agent, "get_order_price_std", return_value=2.0),
        patch.object(agent.private_values, "_offset", return_value=0.0),
    ):
        agent.position[101] = -500
        act(agent)
        short_position_bid = float(order(market).price)
        market.add_orders.reset_mock()
        agent.position[101] = 500
        act(agent)
        long_position_bid = float(order(market).price)
    assert short_position_bid > long_position_bid


def test_stock_price_cap_still_applies(make_agent):
    agent, market = make_agent(config={"max_price_deviation": 0.01})
    with (
        patch.object(agent, "get_order_quantity", return_value=15),
        patch.object(agent, "get_order_price_std", return_value=100.0),
        patch.object(agent.private_values, "value_for_order", return_value=50.0),
    ):
        act(agent)
    assert order(market).price == Price(102.01)  # reference ask=101, 1% cap


@pytest.mark.parametrize("instrument_class", ["future", "option"])
def test_derivative_orders_never_consult_private_values(make_agent, instrument_class):
    agent, market = make_agent(instrument_class=instrument_class)
    with (
        patch.object(
            agent.private_values, "value_for_order", side_effect=AssertionError("PV used")
        ),
        patch.object(agent, "get_order_price_std", return_value=0.0),
    ):
        act(agent)
    assert order(market).price == Price(100)


def test_sell_order_uses_the_same_stock_specific_curve(make_agent):
    agent, market = make_agent()
    with (
        patch.object(agent, "get_order_quantity", return_value=10),
        patch.object(agent, "get_order_price_std", return_value=2.0),
        patch.object(agent.private_values, "value_for_order", return_value=-0.5) as pv,
    ):
        act(agent, side=SELL)
    assert order(market).price == Price(98)  # bid 99 - 1
    pv.assert_called_once_with(position=0, order_type=SELL, quantity=10, asset_id=101)
