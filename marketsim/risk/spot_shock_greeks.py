"""Finite-spot-shock Greeks with volatility, time and carry held fixed.

The shadow gamma is the exact effective curvature of a delta-hedged option
across a *finite* spot move; it is not gamma at the shocked spot.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

SPOT_SHOCK_PCTS: tuple[float, ...] = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)


class SpotShockGreek(NamedTuple):
    shock_pct: float
    shocked_spot: float
    shocked_delta: float
    shocked_gamma: float
    shadow_gamma: float
    price_change: float
    delta_hedged_pnl: float


def calculate_spot_shock_greeks(
    *,
    model: Callable[..., dict],
    spot: float,
    strike: float,
    rate: float,
    sigma: float,
    time_years: float,
    dividend_yield: float,
    shocks_pct: tuple[float, ...] = SPOT_SHOCK_PCTS,
    base_values: dict | None = None,
) -> list[SpotShockGreek]:
    """Return absolute shocked Greek values and finite-move shadow gamma.

    ``price_change`` and ``delta_hedged_pnl`` are per single option unit.
    Multiply by a signed position and the contract multiplier for agent P&L.
    Exactly at zero shock, shadow gamma is defined as ordinary gamma.
    """
    if not math.isfinite(spot) or spot <= 0:
        raise ValueError("Spot must be strictly positive")
    if base_values is None:
        base_values = model(
            S=spot, K=strike, r=rate, volatility=sigma, Time=time_years, d=dividend_yield
        )
    base_price = float(base_values["price"])
    base_delta = float(base_values["delta"])
    base_gamma = float(base_values["gamma"])
    if not all(map(math.isfinite, (base_price, base_delta, base_gamma))):
        raise ValueError("Non-finite base Black-Scholes results")

    results: list[SpotShockGreek] = []
    if len(set(shocks_pct)) != len(shocks_pct):
        raise ValueError("Duplicate spot shocks")
    for shock_pct in shocks_pct:
        fraction = float(shock_pct) / 100.0
        shocked_spot = spot * (1.0 + fraction)
        if not math.isfinite(shocked_spot) or shocked_spot <= 0:
            raise ValueError(f"Spot shock {shock_pct}% gives invalid spot")
        if fraction == 0:
            values = base_values
        else:
            values = model(
                S=shocked_spot,
                K=strike,
                r=rate,
                volatility=sigma,
                Time=time_years,
                d=dividend_yield,
            )
        delta_s = shocked_spot - spot
        price_change = float(values["price"]) - base_price
        delta_hedged_pnl = price_change - base_delta * delta_s
        shadow_gamma = base_gamma if fraction == 0 else 2.0 * delta_hedged_pnl / delta_s**2
        row = SpotShockGreek(
            shock_pct=float(shock_pct),
            shocked_spot=shocked_spot,
            shocked_delta=float(values["delta"]),
            shocked_gamma=float(values["gamma"]),
            shadow_gamma=shadow_gamma,
            price_change=price_change,
            delta_hedged_pnl=delta_hedged_pnl,
        )
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"Non-finite shocked Greek at {shock_pct}%")
        results.append(row)
    return results
