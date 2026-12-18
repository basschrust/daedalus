"""HBL must not submit non-positive prices in either decision path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.agent import hbl_agent
from marketsim.agent.hbl_agent import HBLAgent
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from tests.standalone_actions import StandaloneActions


def _market(asset_id, *, optimized):
    book = Mock()
    book.buy_unmatched.peek_order.return_value = object()
    book.sell_unmatched.peek_order.return_value = object()
    return SimpleNamespace(
        asset_id=asset_id,
        status="active",
        is_tradable=True,
        last_traded_price=Price(1),
        matched_orders=[object(), object()] if optimized else [],
        order_book=book,
        add_orders=Mock(),
    )


@pytest.mark.parametrize("side", [BUY, SELL])
@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("bad_price", [-1, 0, 0.004])
def test_invalid_hbl_quote_skips_only_that_market(monkeypatch, side, optimized, bad_price):
    bad = _market(1, optimized=optimized)
    good = _market(2, optimized=optimized)
    agent = object.__new__(HBLAgent)
    agent.portfolio = Portfolio(agent_id=7, instrument_classes={})
    agent.markets = {1: bad, 2: good}
    agent.position = {1: 0, 2: 0}
    agent.agent_id = 7
    agent.current_day = 0
    agent.shade = [0, 0]
    agent.L = 1
    agent.q_max = 100
    agent.logger = Mock()
    agent.next_order_id = Mock(return_value=123)
    agent.pv = Mock()
    agent.pv.value_for_exchange.side_effect = lambda position, side, *, asset_id: (
        bad_price - 1 if asset_id == 1 else 1
    )
    agent.determine_optimal_price = Mock(
        side_effect=lambda *, side, current_time, asset_id: (
            (bad_price, 0) if asset_id == 1 else (2, 1)
        )
    )
    monkeypatch.setattr(hbl_agent, "choice", lambda *args, **kwargs: side)
    monkeypatch.setattr(hbl_agent, "random_value", lambda *args, **kwargs: 0.5)

    StandaloneActions.run(agent, current_time=3)

    bad.add_orders.assert_not_called()
    good.add_orders.assert_called_once()
    agent.next_order_id.assert_called_once_with()
    order = good.add_orders.call_args.args[0][0]
    assert order.asset_id == 2
    assert order.price == Price(2)
    assert order.order_type == side
    assert order.quantity == (10 if optimized else 1)
    assert order.time == 3
    assert agent.determine_optimal_price.call_count == (2 if optimized else 0)
