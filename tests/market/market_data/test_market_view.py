"""Immutable public depth, instrument metadata and completed-tick history."""

import math
import pickle
from dataclasses import FrozenInstanceError, fields, is_dataclass
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.market.fourheap import FourHeap
from marketsim.market.fourheap.order import Order
from marketsim.market.market_data import MarketView, PriceLevel
from marketsim.market.market_data.publisher import MarketViewPublisher
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds
from marketsim.utils.tick_phases import TickController, TickPhase


def order(order_id, price, quantity, side, *, valid_until=None):
    return Order(
        order_id=order_id,
        price=Price(price),
        quantity=quantity,
        order_type=side,
        agent_id=11,
        asset_id=7,
        day=0,
        time=0,
        valid_until=valid_until,
    )


def market_fixture():
    book = FourHeap(plus_one=True, market_id=7, child_ids=MarketChildIds(7))
    return SimpleNamespace(
        asset_id=7,
        current_day=0,
        instrument_class="stock",
        status="active",
        is_tradable=True,
        name="Test market",
        short_name="TEST",
        currency="PLN",
        last_traded_price=Price(100),
        reference_price=Price(99),
        order_book=book,
        traded_prices={},
        _executions=[],
        agents={11: Mock()},
        event_queue=Mock(),
        fundamental=Mock(),
        rng_streams=Mock(),
    )


def assert_value_tree(value):
    """Reject live objects, mutable containers and Decimal subclasses recursively."""
    if is_dataclass(value):
        assert value.__dataclass_params__.frozen
        assert not hasattr(value, "__dict__")
        for field in fields(value):
            assert_value_tree(getattr(value, field.name))
    elif type(value) is tuple:
        for child in value:
            assert_value_tree(child)
    else:
        assert type(value) in (str, int, bool, Decimal, type(None))


def test_depth_is_aggregated_sorted_and_does_not_read_pending_orders():
    market = market_fixture()
    for item in (
        order(1, 98, 3, 1),
        order(2, 99, 2, 1),
        order(3, 99, 7, 1),
        order(4, 101, 4, -1),
        order(5, 102, 5, -1),
    ):
        market.order_book.insert(item)
    market.order_book.buy_unmatched.remove(1)
    market.order_book.insert(order(6, 97, 8, 1))
    market.event_queue.reset_mock()

    view = MarketViewPublisher.capture(market, day=0, tick=1)
    assert view.order_book.bids == (
        PriceLevel(Decimal("99"), 9, 2),
        PriceLevel(Decimal("97"), 8, 1),
    )
    assert view.order_book.asks == (
        PriceLevel(Decimal("101"), 4, 1),
        PriceLevel(Decimal("102"), 5, 1),
    )
    assert view.best_bid == 99 and view.best_ask == 101
    assert view.order_book.midprice == 100
    assert view.order_book.spread == 2
    assert view.order_book.get_bid_at_volume(9) == 99
    assert view.order_book.get_bid_at_volume(10) == 97
    assert view.order_book.get_bid_at_volume(18) == -math.inf
    assert view.order_book.get_ask_at_volume(5) == 102
    assert view.order_book.get_ask_at_volume(10) == math.inf
    assert market.event_queue.mock_calls == []
    assert_value_tree(view)


def test_immutable_view_is_detached_and_pickleable():
    market = market_fixture()
    resting = order(1, 99, 4, 1)
    market.order_book.insert(resting)
    view = MarketViewPublisher.capture(market, day=0, tick=0)
    with pytest.raises(FrozenInstanceError):
        view.tick = 8
    with pytest.raises(FrozenInstanceError):
        view.order_book.bids[0].quantity = 0
    with pytest.raises(FrozenInstanceError):
        view.instrument.currency = "USD"
    assert pickle.loads(pickle.dumps(view)) == view
    market.last_traded_price = Price(105)
    market.order_book.buy_unmatched.remove(resting.order_id)
    assert view.last_traded_price == 100
    assert view.order_book.bids[0].quantity == 4
    assert MarketViewPublisher.capture(market, day=0, tick=1).best_bid is None
    assert not hasattr(view, "event_queue")
    assert not hasattr(view, "agents")
    assert not hasattr(view, "fundamental")
    assert not hasattr(view.order_book, "insert")
    assert not hasattr(view.order_book, "buy_unmatched")


def test_only_completed_public_trades_and_bars_are_retained():
    market = market_fixture()
    for tick in range(80):
        market._executions.append(
            {"day": 0, "time_tick": tick, "price": 100, "quantity": 3, "buy_agent_id": 11}
        )
        market.traded_prices[tick] = {
            "open": Price(100),
            "high": Price(101),
            "low": Price(99),
            "close": Price(100),
            "volume": 3,
            "theoretical": Price(110),
        }
    view = MarketViewPublisher.capture(market, day=0, tick=79)
    assert len(view.recent_bars) == 64
    assert (view.recent_bars[0].tick, view.recent_bars[-1].tick) == (15, 78)
    assert len(view.recent_trades) <= 64
    assert view.recent_trades[-1].tick == 78
    assert all(trade.quantity == 3 for trade in view.recent_trades)
    assert not hasattr(view.recent_trades[0], "buy_agent_id")
    assert not hasattr(view.recent_bars[0], "theoretical")
    market.traded_prices[78]["close"] = Price(110)
    market._executions[78]["quantity"] = 999
    assert view.recent_bars[-1].close == 100
    assert view.recent_trades[-1].quantity == 3
    assert_value_tree(view)


def test_expired_and_nontradable_instruments_have_no_live_depth():
    market = market_fixture()
    market.status = "expired"
    market.order_book = None
    market.traded_prices = None
    market.current_day = 0
    view = MarketViewPublisher.capture(market, day=1, tick=0)
    assert view.status == "expired"
    assert not view.is_tradable
    assert view.best_bid is None and view.best_ask is None
    assert view.order_book.get_best_bid() == -math.inf
    assert view.order_book.get_best_ask() == math.inf
    assert not view.recent_bars and not view.recent_trades
    assert_value_tree(view)


def test_underlying_and_index_components_are_identifiers_not_objects():
    market = market_fixture()
    market.instrument_class = "option"
    market.underlying = SimpleNamespace(asset_id=25, agents={})
    market.expiration = 10
    market.multiplier = 100
    market.strike = Price(120)
    market.option_side = "CALL"
    market.option_type = "European"
    option_view = MarketViewPublisher.capture(market, day=0, tick=0)
    assert option_view.instrument.underlying_asset_id == 25
    assert option_view.instrument.expiration_day == 10
    assert option_view.instrument.strike == 120
    assert option_view.instrument.multiplier == 100
    assert_value_tree(option_view)
    index = market_fixture()
    index.instrument_class = "index"
    index.is_tradable = False
    index.components = {25: {"weight": 0.6}, 20: {"weight": 0.4}}
    index_view = MarketViewPublisher.capture(index, day=0, tick=0)
    assert [(c.asset_id, c.weight) for c in index_view.instrument.components] == [
        (20, Decimal("0.4")),
        (25, Decimal("0.6")),
    ]
    index.components[20]["weight"] = 0.7
    assert index_view.instrument.components[0].weight == Decimal("0.4")
    assert not index_view.is_tradable
    assert_value_tree(index_view)


def test_capture_is_restricted_to_preparation_in_managed_ticks():
    market = market_fixture()
    controller = TickController(day=0, tick=0)
    with controller.phase(TickPhase.PREPARATION):
        view = MarketViewPublisher.capture(market, day=0, tick=0)
        assert isinstance(view, MarketView)
        with pytest.raises(RuntimeError):
            MarketViewPublisher.capture(market, day=1, tick=0)
        with pytest.raises(RuntimeError):
            MarketViewPublisher.capture(market, day=0, tick=1)
    with controller.phase(TickPhase.DECISION):
        with controller.actor(11):
            with pytest.raises(RuntimeError):
                MarketViewPublisher.capture(market, day=0, tick=0)


def test_incremental_capture_matches_fresh_capture_and_retains_only_exact_records():
    market = market_fixture()
    market.order_book.insert(order(1, 98, 3, 1))
    market.order_book.insert(order(2, 99, 2, 1))
    market.order_book.insert(order(3, 101, 4, -1))
    for tick in range(65):
        market._executions.extend(
            {"day": 0, "time_tick": tick, "price": Decimal("100.00"), "quantity": 3}
            for _ in range(2)
        )
        market.traded_prices[tick] = {
            "open": Price(100),
            "high": Price(101),
            "low": Price(99),
            "close": Decimal("100.00"),
            "volume": 6,
        }
    previous = MarketViewPublisher.capture(market, day=0, tick=65)
    original = repr(previous)
    # Change one book level, keep another level while shifting its rank,
    # and remove the ask. Update a retained print and bar by Decimal
    # representation only, not numeric value.
    market.order_book.buy_unmatched.remove(2)
    market.order_book.insert(order(4, 97, 8, 1))
    market.order_book.sell_unmatched.remove(3)
    market._executions[-1]["price"] = Decimal("100.0")
    market._executions.extend(
        {"day": 0, "time_tick": 65, "price": Decimal("100.00"), "quantity": 3} for _ in range(2)
    )
    market.traded_prices[64]["close"] = Decimal("100.0")
    market.traded_prices[65] = market.traded_prices[63].copy()
    # A missing bar must never be restored from an old snapshot.
    market.traded_prices.pop(62)
    actual = MarketViewPublisher.capture(market, day=0, tick=66, previous=previous)
    expected = MarketViewPublisher.capture(market, day=0, tick=66)
    assert repr(actual) == repr(expected)
    assert repr(previous) == original
    assert actual.order_book.bids[0] is previous.order_book.bids[1]
    assert actual.order_book.asks == ()
    old_bars = {bar.tick: bar for bar in previous.recent_bars}
    for bar in actual.recent_bars:
        if bar.tick in old_bars and bar.tick != 64:
            assert bar is old_bars[bar.tick]
    assert actual.recent_bars[-2].close.as_tuple() == Decimal("100.0").as_tuple()
    assert actual.recent_trades[0] is previous.recent_trades[2]
    assert actual.recent_trades[-3].price.as_tuple() == Decimal("100.0").as_tuple()
    assert_value_tree(actual)

    # A deliberately reordered/corrected tape must remain lossless.
    market._executions[-4:] = list(reversed(market._executions[-4:]))
    market._executions[-2]["quantity"] = 9
    actual = MarketViewPublisher.capture(market, day=0, tick=67, previous=actual)
    assert repr(actual) == repr(MarketViewPublisher.capture(market, day=0, tick=67))


def test_incremental_capture_never_carries_prior_session_or_inactive_depth():
    market = market_fixture()
    market.order_book.insert(order(1, 98, 3, 1))
    old = MarketViewPublisher.capture(market, day=0, tick=0)
    market.status = "expired"
    expired = MarketViewPublisher.capture(market, day=0, tick=1, previous=old)
    assert not expired.is_tradable and not expired.order_book.bids
    assert not expired.recent_trades and not expired.recent_bars
    market.status = "active"
    market.current_day = 1
    opened = MarketViewPublisher.capture(market, day=1, tick=0, previous=old)
    assert repr(opened) == repr(MarketViewPublisher.capture(market, day=1, tick=0))
    assert opened.order_book.bids[0] is not old.order_book.bids[0]


def test_incremental_depth_rechecks_decimal_representation_and_aggregate_counts():
    # A custom fixture can provide different Decimal scales at the same
    # numeric price; the old aggregation's first representation is preserved.
    rows = (SimpleNamespace(price=Decimal("98.00"), quantity=3),)
    first = MarketViewPublisher._levels(rows, reverse=True)
    rows[0].price = Decimal("98.0")
    second = MarketViewPublisher._levels(rows, reverse=True, previous=first)
    assert second[0].price.as_tuple() == Decimal("98.0").as_tuple()
    assert second[0] is not first[0]
    third = MarketViewPublisher._levels(rows, reverse=True, previous=second)
    assert third is second
    fourth = MarketViewPublisher._levels(
        (
            SimpleNamespace(price=Decimal("98.0"), quantity=1),
            SimpleNamespace(price=Decimal("98.0"), quantity=2),
        ),
        reverse=True,
        previous=third,
    )
    assert fourth[0].quantity == third[0].quantity
    assert fourth[0].order_count == 2
    assert fourth[0] is not third[0]
