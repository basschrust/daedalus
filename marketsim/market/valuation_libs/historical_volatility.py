"""Point-in-time realized volatility for Black--Scholes market marks.

This simple estimator is deliberately independent of options, so a future
implied-volatility/surface provider can replace it without changing BS pricing.
"""

from __future__ import annotations

from math import isfinite, sqrt

import numpy as np
import pandas as pd


def annualized_historical_volatility(
    *,
    closes: pd.Series,
    lookback_sessions: int = 60,
    min_returns: int = 20,
    trading_days: int = 248,
) -> float | None:
    """Sample std of last N daily log returns, annualized; None if not usable.

    Use only the closing prices supplied by the caller (up to its as-of date).
    Invalid observations are not silently dropped across dates: an incomplete
    return window falls back instead of creating spurious multi-day returns.
    """
    if not 2 <= min_returns <= lookback_sessions or trading_days < 1:
        raise ValueError("Invalid historical volatility estimation parameters")
    if closes.empty:
        return None
    ordered = closes.sort_index()
    if ordered.index.has_duplicates:
        raise ValueError("Duplicate session dates in historical volatility input")
    latest = pd.to_numeric(ordered.tail(lookback_sessions + 1), errors="coerce")
    values = latest.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        return None
    if len(values) - 1 < min_returns:
        return None
    returns = np.diff(np.log(values))
    sigma = float(np.std(returns, ddof=1) * sqrt(trading_days))
    return sigma if isfinite(sigma) and sigma > 0 else None
