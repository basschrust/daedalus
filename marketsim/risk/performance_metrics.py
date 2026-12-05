"""Pure, daily-frequency portfolio performance statistics.

Returns are EoD-to-EoD simple returns, not trade-by-trade returns.  APL is
actual equity change; HPL is frozen yesterday's book, divided by yesterday's
actual equity.  Risk-free return is intentionally zero: no treasury curve is
provided.  The WIG20-relative score is an *information ratio*, not Sharpe.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_SHARPE_DAYS = 20


def _finite(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _max_drawdown(values: pd.Series) -> float | None:
    """Return absolute fraction of worst peak-to-trough equity drawdown."""
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if not len(numbers) or not np.isfinite(numbers).all() or np.any(numbers <= 0):
        return None
    peaks = np.maximum.accumulate(numbers)
    return float(np.max(1 - numbers / peaks))


def summarise_returns(
    *,
    agent_id: int,
    day: int,
    basis: str,
    history: pd.DataFrame,
) -> dict:
    """Cumulative metric snapshot with explicit sample quality and nullability."""
    if basis not in {"APL", "HPL"}:
        raise ValueError(f"Unsupported P&L basis: {basis}")
    history = history.sort_values("day")
    name = "apl_return" if basis == "APL" else "hpl_return"
    series = pd.to_numeric(history[name], errors="coerce")
    mask = np.isfinite(series.to_numpy(dtype=float))
    values = series.loc[mask].to_numpy(dtype=float)
    n = len(values)
    paired = history.loc[mask, [name, "benchmark_return"]].copy()
    paired[name] = pd.to_numeric(paired[name], errors="coerce")
    paired["benchmark_return"] = pd.to_numeric(paired["benchmark_return"], errors="coerce")
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
    pairs = len(paired)
    result = dict(
        day=day,
        agent_id=agent_id,
        pnl_basis=basis,
        observations=n,
        benchmark_observations=pairs,
        status="INSUFFICIENT_HISTORY" if n < MIN_SHARPE_DAYS else "OK",
        cumulative_return=None,
        annualized_return=None,
        annualized_volatility=None,
        sharpe=None,
        max_drawdown=None,
        tracking_error=None,
        information_ratio=None,
        beta=None,
        correlation=None,
        alpha_annualized=None,
    )
    if n:
        compounded = float(np.prod(1 + values)) if np.all(values > -1) else None
        result["cumulative_return"] = (compounded - 1) if compounded is not None else None
        # HPL return uses changing actual starting equity, so this is a chained
        # daily diagnostic, not a fully investable self-financing HPL strategy.
        if compounded is not None and compounded > 0 and n >= MIN_SHARPE_DAYS:
            result["annualized_return"] = compounded ** (TRADING_DAYS / n) - 1
    if n >= MIN_SHARPE_DAYS:
        volatility = float(np.std(values, ddof=1))
        result["annualized_volatility"] = volatility * math.sqrt(TRADING_DAYS)
        result["sharpe"] = (
            float(np.mean(values)) / volatility * math.sqrt(TRADING_DAYS)
            if volatility > 0
            else None
        )
    if basis == "APL":
        result["max_drawdown"] = _max_drawdown(history["equity"])
    elif n:
        # HPL is a return series; create a normalized diagnostic wealth path.
        path = np.cumprod(np.concatenate(([1.0], 1 + values)))
        result["max_drawdown"] = _max_drawdown(pd.Series(path))
    if pairs >= MIN_SHARPE_DAYS:
        port = paired[name].to_numpy(dtype=float)
        bench = paired["benchmark_return"].to_numpy(dtype=float)
        active = port - bench
        track = float(np.std(active, ddof=1))
        result["tracking_error"] = track * math.sqrt(TRADING_DAYS)
        result["information_ratio"] = (
            float(np.mean(active)) / track * math.sqrt(TRADING_DAYS) if track > 0 else None
        )
        stdb = float(np.std(bench, ddof=1))
        stdp = float(np.std(port, ddof=1))
        if stdb > 0:
            beta = float(np.cov(port, bench, ddof=1)[0, 1]) / (stdb * stdb)
            result["beta"] = beta
            result["correlation"] = float(np.corrcoef(port, bench)[0, 1]) if stdp > 0 else None
            result["alpha_annualized"] = (
                float(np.mean(port)) - beta * float(np.mean(bench))
            ) * TRADING_DAYS
    return {
        key: _finite(value) if isinstance(value, (float, np.floating)) else value
        for key, value in result.items()
    }
