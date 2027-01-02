"""Report-only point-in-time historical inputs shared by option contracts."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from marketsim.market.valuation_libs.historical_volatility import annualized_historical_volatility


@dataclass(frozen=True, slots=True)
class HistoricalOptionInputs:
    dates: pd.DatetimeIndex
    spots: tuple[float | None, ...]
    sigmas: tuple[float | None, ...]


class OptionHistoryCache:
    """Share underlying histories and sigma paths only for one report invocation.

    Each key includes the underlying's actual historical frame identity, the
    simulation cutoff and the volatility policy. The frame is retained so its
    identity cannot be recycled. Fallback sigma and strike remain contract-local.
    Never used by trading-time option pricing.
    """

    def __init__(self) -> None:
        self._frames: dict[tuple[int, pd.Timestamp], tuple[pd.DataFrame, pd.Series]] = {}
        self._inputs: dict[tuple[int, pd.Timestamp, str, int, int], HistoricalOptionInputs] = {}

    def inputs(
        self,
        *,
        history: pd.DataFrame,
        start_date: pd.Timestamp,
        source: str,
        lookback_sessions: int,
        min_returns: int,
    ) -> HistoricalOptionInputs:
        frame_key = (id(history), start_date)
        key = (*frame_key, source, lookback_sessions, min_returns)
        if key in self._inputs:
            return self._inputs[key]
        if frame_key not in self._frames:
            underlying = history.copy()
            if "date" in underlying.columns:
                underlying = underlying.set_index("date")
            if "close" not in underlying.columns:
                raise ValueError("Underlying historical OHLCV missing close column")
            underlying.index = pd.DatetimeIndex(pd.to_datetime(underlying.index)).normalize()
            underlying = underlying.loc[underlying.index < start_date].sort_index()
            if underlying.index.has_duplicates:
                raise ValueError("Duplicate underlying dates in option theoretical history")
            self._frames[frame_key] = history, underlying["close"]
        _, closes = self._frames[frame_key]
        spots: list[float | None] = []
        sigmas: list[float | None] = []
        for i, dt in enumerate(closes.index):
            spot = pd.to_numeric(closes.at[dt], errors="coerce")
            if pd.isna(spot) or not 0 < float(spot) < float("inf"):
                spots.append(None)
                sigmas.append(None)
                continue
            spots.append(float(spot))
            # Same estimator and exact trailing session prefix as the previous
            # per-option loop. Invalid observations trigger the same fallback.
            sigmas.append(
                annualized_historical_volatility(
                    closes=closes.iloc[: i + 1],
                    lookback_sessions=lookback_sessions,
                    min_returns=min_returns,
                )
                if source == "historical"
                else None
            )
        inputs = HistoricalOptionInputs(
            dates=pd.DatetimeIndex(closes.index), spots=tuple(spots), sigmas=tuple(sigmas)
        )
        self._inputs[key] = inputs
        return inputs
