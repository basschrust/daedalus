"""Finite-shock curvature: test exact repricing against textbook limiting gamma."""

import math

import pytest

from marketsim.market.valuation_libs.BlackScholes import BSCall, BSPut
from marketsim.risk.spot_shock_greeks import calculate_spot_shock_greeks


@pytest.mark.parametrize("model", [BSCall, BSPut])
def test_shadow_gamma_at_zero_is_ordinary_gamma(model):
    rows = calculate_spot_shock_greeks(
        model=model,
        spot=4000.0,
        strike=4000.0,
        rate=0.0,
        sigma=0.2,
        time_years=60 / 252,
        dividend_yield=0.0,
    )
    at_zero = next(row for row in rows if row.shock_pct == 0)
    assert at_zero.shadow_gamma == pytest.approx(at_zero.shocked_gamma)
    assert at_zero.price_change == 0
    assert at_zero.delta_hedged_pnl == 0
    assert len(rows) == 9


@pytest.mark.parametrize("model", [BSCall, BSPut])
def test_small_finite_move_converges_to_local_gamma(model):
    rows = calculate_spot_shock_greeks(
        model=model,
        spot=4000.0,
        strike=4000.0,
        rate=0.02,
        sigma=0.2,
        time_years=60 / 252,
        dividend_yield=0.0,
        shocks_pct=(-0.01, 0.0, 0.01),
    )
    for row in rows:
        assert row.shadow_gamma == pytest.approx(rows[1].shocked_gamma, rel=0.01)


def test_shadow_gamma_is_finite_move_residual_not_shocked_gamma():
    rows = calculate_spot_shock_greeks(
        model=BSPut,
        spot=4000.0,
        strike=3650.0,
        rate=0.0,
        sigma=0.15,
        time_years=60 / 252,
        dividend_yield=0.0,
        shocks_pct=(-10.0, 0.0),
    )
    shocked, baseline = rows
    assert shocked.shocked_gamma != pytest.approx(shocked.shadow_gamma, rel=1e-4)
    move = shocked.shocked_spot - 4000
    assert shocked.delta_hedged_pnl == pytest.approx(0.5 * shocked.shadow_gamma * move**2)
    assert baseline.shadow_gamma > 0


def test_expiry_spot_crossing_is_finite_and_retains_kink():
    rows = calculate_spot_shock_greeks(
        model=BSPut,
        spot=4000,
        strike=3900,
        rate=0,
        sigma=0.2,
        time_years=0,
        dividend_yield=0,
        shocks_pct=(-5, 0, 5),
    )
    assert rows[1].shadow_gamma == 0
    assert rows[0].shadow_gamma > 0
    assert all(math.isfinite(value) for row in rows for value in row)


def test_invalid_or_duplicate_spot_shocks_rejected():
    args = dict(
        model=BSCall,
        spot=4000,
        strike=4000,
        rate=0,
        sigma=0.2,
        time_years=0.1,
        dividend_yield=0,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        calculate_spot_shock_greeks(**args, shocks_pct=(0, 0))
    with pytest.raises(ValueError, match="invalid spot"):
        calculate_spot_shock_greeks(**args, shocks_pct=(-100,))
