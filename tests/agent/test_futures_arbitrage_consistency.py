"""Fair value consistency and bounded futures arbitrage submissions."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY, SELL
from tests.standalone_actions import StandaloneActions


def _agent(tmp_path, *, theoretical=3030, bid=3000, ask=3001, daily_limit=10):
    future = SimpleNamespace(
        asset_id=101,
        instrument_class="future",
        status="active",
        underlying=SimpleNamespace(calculate_value=lambda: Price(3000)),
        calculate_theoretical_value=MagicMock(return_value=Price(theoretical)),
        order_book=SimpleNamespace(
            get_best_bid=lambda: Price(bid),
            get_best_ask=lambda: Price(ask),
        ),
        withdraw_all=MagicMock(),
        add_orders=MagicMock(),
    )
    with patch("marketsim.agent.agent.setup_agent_logger", return_value=MagicMock()):
        agent = IndexFuturesArbitrageAgent(
            markets=[future],
            repository=MagicMock(),
            configuration={"future_max_daily_contracts": daily_limit},
            output_dir=tmp_path,
        )
    agent._rebalance_all_stock_hedges = MagicMock()
    return agent, future


def test_uses_futures_theoretical_value_not_spot(tmp_path):
    agent, future = _agent(tmp_path)
    StandaloneActions.run(agent, current_time=1)
    order = future.add_orders.call_args.args[0][0]
    assert order.order_type == BUY
    assert order.price == Price(3001)
    future.calculate_theoretical_value.assert_called_once_with()


def test_at_fair_price_does_not_create_spurious_day_zero_buy_signal(tmp_path):
    agent, future = _agent(tmp_path, theoretical=3000)
    StandaloneActions.run(agent, current_time=1)
    future.add_orders.assert_not_called()


def test_daily_cap_prevents_many_replacements(tmp_path):
    agent, future = _agent(tmp_path, daily_limit=5)
    for tick in range(1, 21):
        StandaloneActions.run(agent, tick)
    orders = [call.args[0][0] for call in future.add_orders.call_args_list]
    assert sum(order.quantity for order in orders) == 5
    assert agent.future_daily_submitted[101] == 5
    agent.current_day += 1
    StandaloneActions.run(agent, 21)
    assert agent.future_daily_submitted[101] == 2


def test_explicit_daily_cap_and_sell_signal(tmp_path):
    agent, future = _agent(tmp_path, theoretical=2970, daily_limit=1)
    StandaloneActions.run(agent, 1)
    order = future.add_orders.call_args.args[0][0]
    assert order.order_type == SELL
    assert order.quantity == 1


def test_cooldown_does_not_span_daily_clock_reset(tmp_path):
    agent, future = _agent(tmp_path, daily_limit=10)
    StandaloneActions.run(agent, current_time=35)
    assert future.add_orders.call_count == 1
    agent.current_day += 1
    StandaloneActions.run(agent, current_time=0)
    assert future.add_orders.call_count == 2
