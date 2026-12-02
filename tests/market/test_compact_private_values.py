"""Compact multi-asset private values and whole-order marginal valuations."""

import math

import pytest

from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.private_values import private_values
from marketsim.market.private_values.private_values import PrivateValues


def test_per_asset_state_is_lazy_and_constant_size():
    pv = PrivateValues(q_max=10_000_000, val_var=4)
    assert pv._offsets == {}
    pv.value_for_order(50, BUY, 100, asset_id=101)
    pv.value_for_exchange(0, SELL, asset_id=202)
    assert len(pv._offsets) == 2
    assert not hasattr(pv, "values")


def test_buy_marginal_value_declines_with_position():
    pv = PrivateValues(100, 4)
    assert pv.value_for_order(-20, BUY, 5, asset_id=1) > pv.value_for_order(0, BUY, 5, asset_id=1)
    assert pv.value_for_order(0, BUY, 5, asset_id=1) > pv.value_for_order(20, BUY, 5, asset_id=1)


def test_sell_marginal_value_declines_with_position():
    pv = PrivateValues(100, 4)
    assert pv.value_for_order(-20, SELL, 5, asset_id=1) > pv.value_for_order(
        20, SELL, 5, asset_id=1
    )


def test_batch_mean_equals_cumulative_utility_difference():
    pv = PrivateValues(100, 4)
    q, n, asset_id = 17, 1000, 7
    expected = (
        pv.value_at_position(q + n, asset_id=asset_id) - pv.value_at_position(q, asset_id=asset_id)
    ) / n
    assert pv.value_for_order(q, BUY, n, asset_id=asset_id) == pytest.approx(expected)


def test_asset_offsets_separate_and_stable(monkeypatch):
    draws = iter([1.0, -1.0])
    monkeypatch.setattr(private_values.np.random, "normal", lambda *a, **k: next(draws))
    pv = PrivateValues(100, 4)
    first = pv.value_for_exchange(0, BUY, asset_id=1)
    second = pv.value_for_exchange(0, BUY, asset_id=2)
    assert first != second
    assert first == pv.value_for_exchange(0, BUY, asset_id=1)


def test_legacy_api_and_extreme_positions():
    pv = PrivateValues(100, 4)
    assert math.isfinite(pv.value_for_exchange(1_000_000_000, BUY))
    assert math.isfinite(pv.value_at_position(-1_000_000_000))
    assert pv.value_for_exchange(0, BUY) == pv.value_for_order(0, BUY, 1)


@pytest.mark.parametrize("quantity", [0, -3])
def test_invalid_quantities(quantity):
    with pytest.raises(ValueError, match="quantity"):
        PrivateValues(10).value_for_order(0, BUY, quantity)
