"""Capacity-aware futures depth and venue-grid-safe maker prices."""

from decimal import Decimal

from marketsim.agent.helpers.mm_instrument_limits import InstrumentLimitMixin
from marketsim.agent.helpers.quote_ladder import quote_ladder_prices
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.price import Price


class Limits(InstrumentLimitMixin):
    def __init__(self, *, inventory, daily, position=0, executed=0):
        self.q_max_by_asset = {1: inventory}
        self.daily_volume_limit_by_asset = {1: daily}
        self.daily_executed_volume_by_asset = {1: executed}
        self.blocked_quote_calls_by_asset = {1: 0}
        self.position = {}
        self.futures_position = {1: position}


def test_thin_future_quotes_one_or_two_levels_instead_of_four():
    maker = Limits(inventory=6, daily=9)
    levels = maker.effective_quote_levels(1, 4)
    assert levels == 4
    assert maker.limited_quote_sizes(1, 1, levels) == (1, 1)
    maker.futures_position[1] = 4
    levels = maker.effective_quote_levels(1, 4)
    assert levels == 2
    assert maker.limited_quote_sizes(1, 1, levels) == (1, 1)
    maker.futures_position[1] = 5
    assert maker.effective_quote_levels(1, 4) == 1
    assert maker.limited_quote_sizes(1, 1, 1) == (1, 1)


def test_inventory_bound_does_not_prevent_one_sided_quoting():
    maker = Limits(inventory=6, daily=9, position=6)
    levels = maker.effective_quote_levels(1, 4)
    assert levels == 4
    assert maker.limited_quote_sizes(1, 1, levels) == (0, 1)


def test_daily_limit_is_not_bypassed_by_adaptive_depth():
    maker = Limits(inventory=6, daily=9, executed=8)
    assert maker.effective_quote_levels(1, 4) == 0
    assert maker.limited_quote_sizes(1, 1, 0) == (0, 0)


def test_tick_grid_is_respected_when_spacing_is_smaller_than_tick():
    schedule = ((Decimal("0"), None, Decimal("0.5")),)
    bids = quote_ladder_prices(
        center=Decimal("100"),
        side=BUY,
        levels=4,
        spacing=Decimal("0.1"),
        schedule=schedule,
    )
    asks = quote_ladder_prices(
        center=Decimal("100"),
        side=SELL,
        levels=4,
        spacing=Decimal("0.1"),
        schedule=schedule,
    )
    assert bids == [Price("99.5"), Price("99"), Price("98.5"), Price("98")]
    assert asks == [Price("100.5"), Price("101"), Price("101.5"), Price("102")]


def test_tick_band_transition_and_strictly_positive_bid():
    schedule = (
        (Decimal("0"), Decimal("50"), Decimal("0.2")),
        (Decimal("50"), None, Decimal("0.5")),
    )
    asks = quote_ladder_prices(
        center=Decimal("49.9"),
        side=SELL,
        levels=3,
        spacing=Decimal("0.1"),
        schedule=schedule,
    )
    assert asks == [Price("50"), Price("50.5"), Price("51")]
    bids = quote_ladder_prices(
        center=Decimal("0.03"),
        side=BUY,
        levels=4,
        spacing=Decimal("0.1"),
        schedule=schedule,
    )
    assert bids == []


def test_unrepresentable_subcent_ticks_never_become_off_grid_orders():
    schedule = ((Decimal("0"), None, Decimal("0.125")),)
    prices = quote_ladder_prices(
        center=Decimal("1.0"),
        side=BUY,
        levels=3,
        spacing=Decimal("0.1"),
        schedule=schedule,
    )
    assert prices == [Price("0.75"), Price("0.5"), Price("0.25")]
    assert all(Decimal(price) % Decimal("0.125") == 0 for price in prices)
