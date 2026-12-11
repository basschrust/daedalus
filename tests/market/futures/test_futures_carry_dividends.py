"""Futures discounting, dividend point adjustment, and maturity behavior."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from marketsim.market import Price
from marketsim.market.instruments.future import Future


def _future(*, current_day=0, expiry=126, rate=0.05, dividends=()):
    component = {
        "weight": 1.0,
        "base_price": 100.0,
        "expected_dividends": dividends,
    }
    index = SimpleNamespace(
        instrument_class="index",
        base_index_level=3000,
        last_traded_price=Price(3000),
        calculate_value=MagicMock(return_value=Price(3000)),
        components={1: component},
    )
    future = Future.__new__(Future)
    future.underlying = index
    future.expiration = expiry
    future.current_day = current_day
    future.financing_rate = rate
    return future


def test_5_percent_continuous_carry():
    future = _future(expiry=126)
    expected = 3000 * math.exp(0.05 * 126 / 252)
    assert float(future.calculate_theoretical_value()) == pytest.approx(expected, abs=0.02)


def test_remaining_maturity_declines_and_expiry_equals_spot():
    future = _future(expiry=126)
    first = float(future.calculate_theoretical_value())
    future.current_day = 100
    later = float(future.calculate_theoretical_value())
    future.current_day = 126
    expired = float(future.calculate_theoretical_value())
    assert first > later > expired
    assert expired == pytest.approx(3000)


def test_known_constituent_dividend_reduces_price_return_index_future():
    # WIG20 coefficient: base_index_level * weight / (base_price * sum(weights)) = 30.
    # Two PLN/share ex-day 20 is a 60-point reduction in expected index value.
    no_dividend = _future(expiry=126)
    with_dividend = _future(expiry=126, dividends=[(20, 2.0)])
    actual = float(with_dividend.calculate_theoretical_value())
    expected = (3000 - 60 * math.exp(-0.05 * 20 / 252)) * math.exp(0.05 * 126 / 252)
    assert actual == pytest.approx(expected, abs=0.02)
    assert actual < float(no_dividend.calculate_theoretical_value())


def test_only_future_dividends_prior_to_expiry_are_included():
    future = _future(current_day=25, expiry=126, dividends=[(10, 2), (125, 1)])
    with_final_dividend = float(future.calculate_theoretical_value())
    future.underlying.components[1]["expected_dividends"] = [(125, 1)]
    assert float(future.calculate_theoretical_value()) == pytest.approx(with_final_dividend)
    future.underlying.components[1]["expected_dividends"] = [(126, 1)]
    assert float(future.calculate_theoretical_value()) > with_final_dividend


def test_invalid_forecast_or_funding_rejected():
    future = _future(dividends=[(10, -1.0)])
    with pytest.raises(ValueError, match="expected dividend"):
        future.calculate_theoretical_value()
    future.underlying.components[1]["expected_dividends"] = ()
    future.financing_rate = float("nan")
    with pytest.raises(ValueError, match="Financing rate"):
        future.calculate_theoretical_value()


def test_tick_marks_receive_the_same_cost_of_carry_model():
    future = _future(expiry=20)
    future.underlying.traded_prices = {0: {"close": Price(3000)}, 1: {"close": Price(3010)}}
    future.traded_prices = {0: {}, 1: {}}
    future.fill_theoretical_value()
    assert float(future.traded_prices[1]["theoretical"]) > float(
        future.traded_prices[0]["theoretical"]
    )


def test_eod_override_uses_closed_session_tenor():
    future = _future(current_day=1, expiry=126)
    day_zero_mark = float(future.calculate_theoretical_value(day_override=0))
    day_one_mark = float(future.calculate_theoretical_value())
    assert day_zero_mark > day_one_mark
    assert day_zero_mark == pytest.approx(3000 * math.exp(0.05 * 126 / 252), abs=0.02)
