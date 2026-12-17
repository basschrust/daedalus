"""Orders with sub-tick option premiums must never reach the order book."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.market.fourheap.constants import BUY
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import OwnedOrderIds
from tests.standalone_actions import StandaloneActions


@pytest.mark.parametrize(
    ("raw_price", "expected"),
    [(0.004, None), (0.005, Price("0.01")), (0.006, Price("0.01"))],
)
def test_noise_order_validates_quantized_price(raw_price, expected):
    # Synthetic stock-underlying option: no historical data, one exploratory
    # order allowed; no OTM penalty or other noise-agent behavior involved.
    market = SimpleNamespace(
        instrument_class="option",
        asset_id=7,
        name="tiny_premium_option",
        status="active",
        underlying=SimpleNamespace(instrument_class="stock"),
        last_traded_price=Price("1.00"),
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=None),
            get_best_ask=MagicMock(return_value=None),
        ),
        get_theoretical_price=MagicMock(return_value=raw_price),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
    )
    agent = SimpleNamespace(
        markets={7: market},
        option_historical_volume={7: None},
        future_historical_volume={},
        option_daily_orders={},
        configuration={
            "option_otm_activity_strength": 0.0,
            "option_otm_size_strength": 0.0,
            "option_otm_threshold": 0.75,
            "max_price_deviation": 0.02,
        },
        q_max=10,
        lam=1.0,
        sim_time=10,
        group="noise",
        agent_id=800,
        next_order_id=OwnedOrderIds(owner_id=800).next_root,
        current_day=3,
        position={7: 0},
        withdraw_old=False,
        validity_period=3,
        mean_spread=1.0,
        get_order_price_std=lambda *args, **kwargs: 0.0,
    )

    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=BUY),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
    ):
        StandaloneActions.noise_agent(agent, current_time=2)

    if expected is None:
        market.add_orders.assert_not_called()
        assert agent.option_daily_orders == {}
    else:
        market.add_orders.assert_called_once()
        order = market.add_orders.call_args.args[0][0]
        assert order.price == expected
        assert agent.option_daily_orders == {7: 1}
