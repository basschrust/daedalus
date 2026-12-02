"""Maturity-adjusted out-of-the-money liquidity controls for listed options.

All metrics are computed from the current underlying mark, not a stale option
trade. A standardized OTM distance of 1 represents a one-sigma move over the
remaining option life. In-the-money and at-the-money options have distance 0.
"""

from __future__ import annotations

import math


def option_otm_distance(market: object) -> float:
    """Return nonnegative Black-Scholes-style standardized OTM log-moneyness.

    Markets without option-contract metadata (e.g. lightweight test doubles)
    retain the old behavior. Valid contracts with bad data fail explicitly.
    Remaining maturity has a five-session floor to limit near-expiry spikes.
    """
    underlying = getattr(market, "underlying", None)
    if underlying is None or not hasattr(market, "strike"):
        return 0.0

    spot = float(underlying.last_traded_price)
    strike = float(market.strike)
    sigma = float(market.volatility)
    remaining = max(5, int(market.expiration) - int(market.current_day))
    if not all(math.isfinite(x) and x > 0 for x in (spot, strike, sigma)):
        raise ValueError(
            "Option OTM liquidity requires positive finite spot, strike and volatility"
        )
    side = str(market.option_side).upper()
    if side == "CALL":
        log_otm = math.log(strike / spot)
    elif side == "PUT":
        log_otm = math.log(spot / strike)
    else:
        raise ValueError(f"Unsupported option side for OTM liquidity: {side!r}")
    return min(6.0, max(0.0, log_otm / (sigma * math.sqrt(remaining / 252))))


def otm_penalty(distance: float, *, threshold: float, strength: float) -> float:
    """Smooth positive penalty; equals 1 at/inside the OTM threshold."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("option OTM threshold must be finite and nonnegative")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("option OTM strength must be finite and nonnegative")
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("option OTM distance must be finite and nonnegative")
    excess = max(0.0, distance - threshold)
    return 1.0 + strength * excess * excess
