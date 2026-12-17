from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from marketsim.agent.arbitrageur import IndexFuturesArbitrageAgent
from marketsim.market import Price
from marketsim.market.fourheap.constants import BUY, SELL
from tests.standalone_actions import StandaloneActions


@pytest.fixture
def make_agent(tmp_path):
    def factory(
        *,
        fair=3000,
        bid=3000,
        ask=3001,
        position=0,
        config=None,
    ):
        stock = SimpleNamespace(
            asset_id=11,
            instrument_class="stock",
            status="active",
            order_book=SimpleNamespace(
                get_best_bid=MagicMock(return_value=Price(99)),
                get_best_ask=MagicMock(return_value=Price(100)),
            ),
            withdraw_all=MagicMock(),
            add_orders=MagicMock(),
        )

        index = SimpleNamespace(
            base_index_level=3000,
            components={
                11: {
                    "security": stock,
                    "weight": 1,
                    "base_price": 100,
                }
            },
            calculate_value=MagicMock(return_value=Price(fair)),
        )

        future = SimpleNamespace(
            asset_id=101,
            instrument_class="future",
            status="active",
            multiplier=20,
            underlying=index,
            order_book=SimpleNamespace(
                get_best_bid=MagicMock(return_value=Price(bid) if bid is not None else None),
                get_best_ask=MagicMock(return_value=Price(ask) if ask is not None else None),
            ),
            withdraw_all=MagicMock(),
            add_orders=MagicMock(),
        )

        with patch(
            "marketsim.agent.agent.setup_agent_logger",
            return_value=MagicMock(),
        ):
            agent = IndexFuturesArbitrageAgent(
                markets=[future, stock],
                repository=MagicMock(),
                configuration=config,
                output_dir=tmp_path,
            )

        agent.futures_position[future.asset_id] = position
        return agent, future, stock

    return factory


def get_order(future):
    if not future.add_orders.called:
        return None
    return future.add_orders.call_args.args[0][0]


def test_overpriced_future_is_sold(make_agent):
    agent, future, _ = make_agent(bid=3030, ask=3031)

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == SELL
    assert order.price == Price(3030)
    assert order.quantity == 2


def test_underpriced_future_is_bought(make_agent):
    agent, future, _ = make_agent(bid=2969, ask=2970)

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == BUY
    assert order.price == Price(2970)


def test_no_trade_within_threshold(make_agent):
    agent, future, _ = make_agent(bid=3002, ask=3003)

    StandaloneActions.run(agent, 1)

    future.add_orders.assert_not_called()


@pytest.mark.parametrize(
    "position,bid,ask",
    [
        (-20, 3030, 3031),
        (20, 2969, 2970),
    ],
)
def test_position_limit(make_agent, position, bid, ask):
    agent, future, _ = make_agent(
        position=position,
        bid=bid,
        ask=ask,
    )

    StandaloneActions.run(agent, 1)

    future.add_orders.assert_not_called()


def test_adaptive_order_size(make_agent):
    agent, future, _ = make_agent(
        bid=3060,
        ask=3061,
        config={
            "order_quantity": 5,
            "max_order_quantity": 40,
            "max_position": 100,
            "volume_aggression": 5.0,
        },
    )

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == SELL
    assert 5 < order.quantity <= 40


def test_adaptive_size_respects_capacity(make_agent):
    agent, future, _ = make_agent(
        bid=2960,
        ask=2970,
        position=98,
        config={
            "order_quantity": 10,
            "max_order_quantity": 50,
            "max_position": 100,
            "volume_aggression": 8.0,
        },
    )

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == BUY
    assert order.quantity == 2


def test_missing_quotes(make_agent):
    agent, future, _ = make_agent(bid=None, ask=None)

    StandaloneActions.run(agent, 1)

    future.add_orders.assert_not_called()


def test_inactive_future(make_agent):
    agent, future, _ = make_agent(bid=3030, ask=3031)
    future.status = "inactive"

    StandaloneActions.run(agent, 1)

    future.add_orders.assert_not_called()


def test_order_cooldown(make_agent):
    agent, future, _ = make_agent(
        bid=3030,
        ask=3031,
        config={
            "min_time_between_orders": 3,
        },
    )

    StandaloneActions.run(agent, 1)
    StandaloneActions.run(agent, 2)
    StandaloneActions.run(agent, 3)

    assert future.add_orders.call_count == 1

    StandaloneActions.run(agent, 4)

    assert future.add_orders.call_count == 2


def test_closing_long_never_reverses_position(make_agent):
    agent, future, _ = make_agent(
        bid=3000,
        ask=3001,
        position=1,
        config={
            "order_quantity": 10,
            "max_order_quantity": 50,
            "max_position": 100,
            "volume_aggression": 8.0,
        },
    )

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == SELL
    assert order.quantity == 1


def test_closing_short_never_reverses_position(make_agent):
    agent, future, _ = make_agent(
        bid=2999,
        ask=3000,
        position=-1,
        config={
            "order_quantity": 10,
            "max_order_quantity": 50,
            "max_position": 100,
            "volume_aggression": 8.0,
        },
    )

    StandaloneActions.run(agent, 1)

    order = get_order(future)
    assert order.order_type == BUY
    assert order.quantity == 1


def test_stock_hedge_deltas_use_filled_positions(make_agent):
    agent, future, stock = make_agent(position=-2)

    # One stock in the fixture:
    # index coefficient = 3000 / 100 = 30
    # multiplier = 20, contracts = -2
    # target = 1200 shares
    agent.position[stock.asset_id] = 400

    deltas = agent.get_combined_stock_hedge_deltas()

    assert deltas[stock.asset_id] == 800


def test_stock_hedge_deltas_reverse_for_long_future(make_agent):
    agent, future, stock = make_agent(position=1)

    deltas = agent.get_combined_stock_hedge_deltas()

    assert deltas[stock.asset_id] == -600


def test_short_futures_generates_stock_buy_orders(make_agent):
    agent, future, stock = make_agent(position=-2)

    stock.status = "active"
    stock.order_book = SimpleNamespace(
        get_best_ask=MagicMock(return_value=Price(100)),
        get_best_bid=MagicMock(return_value=Price(99)),
    )
    stock.withdraw_all = MagicMock()
    stock.add_orders = MagicMock()

    agent._rebalance_all_stock_hedges(
        current_time=2,
    )

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == BUY
    assert order.quantity == 1200
    assert order.price == Price(100)


def test_long_futures_generates_stock_sell_orders(make_agent):
    agent, future, stock = make_agent(position=2)

    stock.status = "active"
    stock.order_book = SimpleNamespace(
        get_best_ask=MagicMock(return_value=Price(100)),
        get_best_bid=MagicMock(return_value=Price(99)),
    )
    stock.withdraw_all = MagicMock()
    stock.add_orders = MagicMock()

    agent._rebalance_all_stock_hedges(
        current_time=2,
    )

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == SELL
    assert order.quantity == 1200
    assert order.price == Price(99)


def test_partial_hedge_fill_generates_remaining_order(make_agent):
    agent, future, stock = make_agent(position=-2)

    stock.status = "active"
    stock.order_book = SimpleNamespace(
        get_best_ask=MagicMock(return_value=Price(100)),
        get_best_bid=MagicMock(return_value=Price(99)),
    )
    stock.withdraw_all = MagicMock()
    stock.add_orders = MagicMock()

    # 1200 shares required, 500 already executed.
    agent.position[stock.asset_id] = 500

    agent._rebalance_all_stock_hedges(
        current_time=2,
    )

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == BUY
    assert order.quantity == 700


def test_flat_futures_unwinds_remaining_stock_hedge(make_agent):
    agent, future, stock = make_agent(position=0)

    stock.status = "active"
    stock.order_book = SimpleNamespace(
        get_best_ask=MagicMock(return_value=Price(100)),
        get_best_bid=MagicMock(return_value=Price(99)),
    )
    stock.withdraw_all = MagicMock()
    stock.add_orders = MagicMock()

    agent.position[stock.asset_id] = 800

    agent._rebalance_all_stock_hedges(
        current_time=2,
    )

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == SELL
    assert order.quantity == 800


def test_flat_portfolio_does_not_trade_stocks(make_agent):
    agent, future, stock = make_agent(
        position=0,
        bid=3000,
        ask=3001,
    )

    StandaloneActions.run(agent, current_time=1)

    stock.add_orders.assert_not_called()
    future.add_orders.assert_not_called()


def test_combined_hedge_nets_overlapping_futures(
    make_agent,
):
    agent, future, stock = make_agent(position=-2)

    # The fixture uses one constituent stock.
    # Add another future with identical index exposure.
    from types import SimpleNamespace

    second_future = SimpleNamespace(
        asset_id=102,
        instrument_class="future",
        underlying=future.underlying,
        multiplier=future.multiplier,
    )

    agent.markets[102] = second_future
    agent.futures_position[102] = 2

    deltas = agent.get_combined_stock_hedge_deltas()

    assert deltas[stock.asset_id] == 0


def test_combined_hedge_submits_one_stock_order(
    make_agent,
):
    agent, future, stock = make_agent(position=-2)

    from types import SimpleNamespace

    second_future = SimpleNamespace(
        asset_id=102,
        instrument_class="future",
        underlying=future.underlying,
        multiplier=future.multiplier,
    )

    agent.markets[102] = second_future
    agent.futures_position[102] = -1

    agent._rebalance_all_stock_hedges(
        current_time=10,
    )

    # Both futures contribute to one net stock target.
    expected = agent.get_combined_stock_hedge_deltas()[stock.asset_id]

    stock.withdraw_all.assert_called_once_with(
        agent_id=agent.agent_id,
    )
    stock.add_orders.assert_called_once()

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == BUY
    assert order.quantity == min(
        expected,
        agent.configuration.get("max_stock_order_quantity", 5000),
    )


def test_combined_hedge_unwinds_residual_stock(
    make_agent,
):
    agent, future, stock = make_agent(position=0)

    agent.position[stock.asset_id] = 100

    agent._rebalance_all_stock_hedges(
        current_time=10,
    )

    order = stock.add_orders.call_args.args[0][0]

    assert order.order_type == SELL
    assert order.quantity == 100


def test_combined_hedge_no_order_when_balanced(
    make_agent,
):
    agent, future, stock = make_agent(position=0)

    agent._rebalance_all_stock_hedges(
        current_time=10,
    )

    stock.add_orders.assert_not_called()
