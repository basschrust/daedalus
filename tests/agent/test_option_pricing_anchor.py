"""Prevents options order flow from reverting to the historical cutoff price."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from marketsim.agent.noise_agent import NoiseAgent
from marketsim.market import Price
from marketsim.market.fourheap.exchange_events import CancelAllOrders
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.option import Option
from marketsim.market.instruments.security import Security
from tests.market_test_session import MarketTestSession
from tests.standalone_actions import StandaloneActions


def test_option_opening_mark_tracks_current_model_price() -> None:
    option = object.__new__(Option)
    option.status = "active"
    option.current_day = 3
    option.eod_status = "closed"
    option.last_traded_price = Price(30)
    option.logger = MagicMock()
    with (
        patch.object(Security, "sod", lambda instance: setattr(instance, "eod_status", "open")),
        patch.object(Option, "get_theoretical_price", return_value=Price(6.75)),
    ):
        option.sod()
    assert option.last_traded_price == Price(6.75)
    assert option.traded_prices[0]["open"] == Price(6.75)


def test_noise_quotes_options_from_theory_not_stale_last_trade(tmp_path) -> None:
    market = SimpleNamespace(
        asset_id=3,
        instrument_class="option",
        last_traded_price=Price(30),  # stale cutoff-day mark
        get_theoretical_price=MagicMock(return_value=Price(6.75)),
        order_book=SimpleNamespace(
            get_best_bid=MagicMock(return_value=Price(30)),
            get_best_ask=MagicMock(return_value=Price(31)),
        ),
        add_orders=MagicMock(),
        withdraw_all=MagicMock(),
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = NoiseAgent(
            markets=[market],
            repository=MagicMock(),
            configuration={"lam": 1},
            output_dir=tmp_path,
        )
    with (
        patch("marketsim.agent.noise_agent.random.random", return_value=0.0),
        patch("marketsim.agent.noise_agent.random.choice", return_value=1),
        patch("marketsim.agent.noise_agent.np.random.normal", return_value=0.0),
        patch.object(agent, "get_order_quantity", return_value=1),
    ):
        StandaloneActions.run(agent, current_time=1)
    order = market.add_orders.call_args.args[0][0]
    assert order.price == Price(6.75)
    market.get_theoretical_price.assert_called_once_with()


def test_zero_history_option_mm_submits_real_orders(option, repository, monkeypatch) -> None:
    import pandas as pd

    from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent

    option.historical_ohlcv = pd.DataFrame({"volume": [0, 0]})
    maker = OptionMMZOHAgent(
        markets=[option],
        repository=repository,
        configuration={
            "K": 3,
            "q_max": 300,
            "volume": 2,
            "xi": 0.01,
            "omega": 0.02,
            "option_quote_untraded": True,
            "option_untraded_inventory_limit": 30,
            "option_untraded_daily_volume_limit": 60,
        },
    )
    MarketTestSession.register(market=option, agents=[maker])
    option.sod()
    monkeypatch.setattr(maker, "calculate_greeks", lambda: None)
    monkeypatch.setattr(maker, "hedge", lambda *, current_time: None)
    StandaloneActions.at(maker, day=maker.current_day, tick=0)
    events = option.event_queue.get_activities(current_time=0)
    orders = [event for event in events if isinstance(event, Order)]
    withdrawals = [event for event in events if isinstance(event, CancelAllOrders)]
    assert len(events) == len(orders) + len(withdrawals)
    assert len(withdrawals) == 1
    assert withdrawals[0].agent_id == maker.agent_id
    assert withdrawals[0].resting_before_tick == 0
    assert {order.order_type for order in orders} == {1, -1}
    assert all(order.quantity == 2 for order in orders)
    assert all(order.agent_id == maker.agent_id for order in orders)
