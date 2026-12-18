"""Daily rolling risk calibration from Ikaros history and simulated EoD closes.

The Ikaros OHLCV snapshot is read once at simulation initialization.
After each simulated EoD, the just-closed prices extend the same return panel.
Each calibration is immutable and stored under a content-derived ID in the
simulation repository, not in the source DAEDALUS.MART schema.
"""

from __future__ import annotations

import math
from datetime import date
from hashlib import sha256

import numpy as np
import pandas as pd

from marketsim.database.risk.fundamental_values import save_eod_fundamental_values
from marketsim.market.fundamental_return_regime import FundamentalReturnRegime
from marketsim.risk.eod_var import write_eod_var
from marketsim.simulator.simulator import Simulator
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.seed import derive_seed


def _symbol(market: object) -> str:
    return str(getattr(market, "symbol", None) or getattr(market, "short_name", "")).strip().upper()


def _positive_price(symbol: str, value: object) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{symbol}: risk-calibration close must be finite and positive")
    return number


class DailyRiskCalibration:
    """Maintain a rolling joint close-price panel and persist EoD risk statistics."""

    def __init__(
        self,
        simulator: Simulator,
        *,
        lookback_sessions: int = 250,
    ) -> None:
        if not isinstance(lookback_sessions, int) or lookback_sessions < 3:
            raise ValueError("risk_var.lookback_sessions must be >= 3")
        if not simulator.simulation_dates:
            raise ValueError("Daily risk calibration requires simulation_dates")

        self.repository = simulator.repository
        self.lookback_sessions = lookback_sessions
        self.next_day = 0

        # Stocks + indices are risk factors. Futures and options are valued
        # against these factors; derivative prices must not inflate the universe.
        self.markets: dict[str, object] = {}
        for market in simulator.markets.values():
            if market.instrument_class not in {"stock", "index"}:
                continue
            symbol = _symbol(market)
            if not symbol or symbol in self.markets:
                raise ValueError(f"Duplicate or missing risk factor: {symbol!r}")
            self.markets[symbol] = market
        if not self.markets:
            raise ValueError("No stock/index risk factors available for calibration")

        self.series: dict[str, dict[date, float]] = {}
        history = {
            str(symbol).upper(): frame
            for symbol, frame in simulator.historical_ohlcv_by_symbol.items()
        }
        for symbol in sorted(self.markets):
            if symbol not in history:
                raise ValueError(f"Missing Ikaros historical OHLCV for {symbol}")
            frame = history[symbol]
            if "close" not in frame:
                raise ValueError(f"{symbol}: historical OHLCV lacks close")
            if frame.index.has_duplicates:
                raise ValueError(f"{symbol}: duplicate historical sessions")
            values: dict[date, float] = {}
            for timestamp, close in frame["close"].items():
                session = pd.Timestamp(timestamp).date()
                if session >= simulator.simulation_dates[0]:
                    raise ValueError(f"{symbol}: historical data overlaps simulation at {session}")
                if session in values:
                    raise ValueError(f"{symbol}: duplicate historical session {session}")
                values[session] = _positive_price(symbol, close)
            if not values:
                raise ValueError(f"{symbol}: empty Ikaros history")
            self.series[symbol] = values

        # A synchronized last historical session is essential; otherwise a
        # simulated return would silently span different dates across assets.
        historical_ends = {max(values) for values in self.series.values()}
        if len(historical_ends) != 1:
            raise ValueError(f"Unaligned Ikaros risk-factor cutoffs: {sorted(historical_ends)}")

        self.repository.ensure_risk_calibration_tables()
        self.latest_calibration_id = self._calibrate(day=-1, source="IKAROS")

    def _calibrate(self, *, day: int, source: str) -> str:
        symbols = sorted(self.series)
        common_sessions = set.intersection(*(set(self.series[symbol]) for symbol in symbols))
        sessions = sorted(common_sessions)[-self.lookback_sessions :]
        # Never mislabel a multi-session jump as a one-day return. Shorter
        # histories are okay, but sessions within the common window must match.
        for symbol in symbols:
            aligned = sorted(
                session
                for session in self.series[symbol]
                if sessions and sessions[0] <= session <= sessions[-1]
            )
            if aligned != sessions:
                raise ValueError(f"Risk-factor trading calendars differ for {symbol}")
        if len(sessions) < 3:
            raise ValueError(f"Too few aligned calibration sessions: {len(sessions)} (need >= 3)")

        # If one risk factor is missing the current EoD, using the intersection
        # would hide that problem. Require a complete synchronized latest close.
        latest = {max(self.series[symbol]) for symbol in symbols}
        if len(latest) != 1 or sessions[-1] != next(iter(latest)):
            raise ValueError("Risk-factor EoD closes are not aligned")

        prices = np.array(
            [[self.series[symbol][session] for symbol in symbols] for session in sessions],
            dtype=np.float64,
        )
        returns = np.diff(np.log(prices), axis=0)
        if not np.isfinite(returns).all():
            raise ValueError("Nonfinite returns during risk calibration")

        mean = returns.mean(axis=0)
        covariance = np.atleast_2d(np.cov(returns, rowvar=False, ddof=1))
        covariance = (covariance + covariance.T) / 2
        if not np.isfinite(covariance).all():
            raise ValueError("Nonfinite covariance during risk calibration")

        # Identical observations and dates give the same calibration ID.
        digest = sha256()
        for session, prices_on_day in zip(sessions, prices):
            digest.update(session.isoformat().encode("ascii"))
            for symbol, price in zip(symbols, prices_on_day):
                digest.update(f"|{symbol}:{price:.17g}".encode("ascii"))
            digest.update(b"\n")
        calibration_id = f"SIM-{sessions[-1]:%Y%m%d}-{digest.hexdigest()[:24]}"

        instrument_rows = [
            (
                calibration_id,
                symbol,
                float(mean[i]),
                float(math.sqrt(max(0.0, covariance[i, i]))),
            )
            for i, symbol in enumerate(symbols)
        ]
        pair_rows = [
            (calibration_id, symbols[i], symbols[j], float(covariance[i, j]))
            for i in range(len(symbols))
            for j in range(i + 1, len(symbols))
        ]

        self.repository.publish_risk_calibration(
            calibration_id,
            instrument_rows,
            pair_rows,
            day=day,
            as_of_date=sessions[-1],
            first_session=sessions[0],
            observations=len(sessions) - 1,
            lookback_sessions=self.lookback_sessions,
            source=source,
        )
        return calibration_id

    def append_eod(self, simulator: Simulator, day: int) -> str:
        """Append exactly one simulated EoD and publish its updated calibration."""
        if day != self.next_day:
            raise ValueError(f"Expected EoD day {self.next_day}, got {day}")
        session = simulator.simulation_dates[day]
        # Validate the complete daily cross-section before mutating any series.
        closes: dict[str, float] = {}
        for symbol, market in self.markets.items():
            if session in self.series[symbol]:
                raise ValueError(f"{symbol}: duplicate EoD session {session}")
            closes[symbol] = _positive_price(symbol, market.last_traded_price)
        for symbol, value in closes.items():
            self.series[symbol][session] = value

        # Avoid leaving a partially advanced in-memory history after a SQL
        # or calibration error.
        try:
            calibration_id = self._calibrate(day=day, source="SIMULATED")
        except Exception:
            for symbol in self.markets:
                del self.series[symbol][session]
            raise
        self.latest_calibration_id = calibration_id
        self.next_day += 1
        return calibration_id


def _fundamental_state(
    simulator: Simulator,
    calibration: DailyRiskCalibration | None,
) -> tuple[FundamentalReturnRegime, dict[str, float], dict[str, object], str] | None:
    """Use one pre-simulation covariance model for all stock agents.

    Never incorporate the simulation's future EOD values into this calibration.
    Existing daily VaR calibration is reused whenever it is available.
    """
    stocks: dict[str, object] = {}
    for market in simulator.markets.values():
        if market.instrument_class != "stock":
            continue
        symbol = _symbol(market)
        if not symbol or symbol in stocks:
            raise ValueError(f"Duplicate or missing fundamental stock symbol: {symbol!r}")
        stocks[symbol] = market
    if not stocks or not simulator.historical_ohlcv_by_symbol or not simulator.simulation_dates:
        return None
    ordered = sorted(stocks)
    if calibration is not None:
        closes = {symbol: calibration.series[symbol] for symbol in ordered}
        calibration_id = calibration.latest_calibration_id
        lookback = calibration.lookback_sessions
    else:
        history = {
            str(key).upper(): value for key, value in simulator.historical_ohlcv_by_symbol.items()
        }
        if missing := set(ordered) - set(history):
            raise ValueError(
                f"Missing historical stock closes for fundamental regime: {sorted(missing)}"
            )
        closes = {}
        for symbol in ordered:
            frame = history[symbol]
            if "close" not in frame or frame.index.has_duplicates:
                raise ValueError(f"Invalid fundamental history for {symbol}")
            series = {}
            for stamp, raw in frame["close"].items():
                session = pd.Timestamp(stamp).date()
                if session >= simulator.simulation_dates[0]:
                    raise ValueError(f"Fundamental history overlaps simulation for {symbol}")
                if session in series:
                    raise ValueError(f"Duplicate fundamental session for {symbol}: {session}")
                series[session] = _positive_price(symbol, raw)
            if not series:
                raise ValueError(f"Missing historical stock closes for {symbol}")
            closes[symbol] = series
        calibration_id = None
        lookback = 250

    # Thinly traded securities may not have a transaction on every market
    # session. Calibrate on observed market dates, carrying the last available
    # close forward as a valuation mark on non-trading days. This does not
    # change the underlying OHLCV history or invent executed trades.
    # Start only after *every* stock has at least one observed close.
    first_common_mark = max(min(closes[symbol]) for symbol in ordered)
    observed_dates = set.union(*(set(closes[symbol]) for symbol in ordered))
    sessions = sorted(day for day in observed_dates if day >= first_common_mark)[-lookback:]
    if len(sessions) < 3:
        raise ValueError(
            "Fundamental regime needs at least three historical valuation sessions "
            "after all stock histories begin"
        )

    # Preserve the previous result exactly when all stocks have aligned dates.
    # On a missing-trade date the latest *past* observation is used, never a
    # later price and never a synthesized price in Ikaros's source data.
    price_columns = []
    for symbol in ordered:
        observations = sorted(closes[symbol].items())
        marks = []
        offset = 0
        last_close = None
        for session in sessions:
            while offset < len(observations) and observations[offset][0] <= session:
                last_close = observations[offset][1]
                offset += 1
            if last_close is None:
                raise ValueError(f"{symbol}: no fundamental close before {session}")
            marks.append(last_close)
        price_columns.append(marks)
    prices = np.asarray(price_columns, dtype=float).T
    returns = np.diff(np.log(prices), axis=0)
    mean = returns.mean(axis=0)
    covariance = np.atleast_2d(np.cov(returns, rowvar=False, ddof=1))
    covariance = (covariance + covariance.T) / 2
    if calibration_id is None:
        digest = sha256()
        for session, values in zip(sessions, prices):
            digest.update(session.isoformat().encode("ascii"))
            for symbol, value in zip(ordered, values):
                digest.update(f"|{symbol}:{value:.17g}".encode("ascii"))
            digest.update(b"\n")
        calibration_id = f"FUND-{sessions[-1]:%Y%m%d}-{digest.hexdigest()[:24]}"
    instruments = [
        (symbol, float(mean[i]), float(np.sqrt(max(0.0, covariance[i, i]))))
        for i, symbol in enumerate(ordered)
    ]
    pairs = [
        (ordered[i], ordered[j], float(covariance[i, j]))
        for i in range(len(ordered))
        for j in range(i + 1, len(ordered))
    ]
    initial = {symbol: float(prices[-1, i]) for i, symbol in enumerate(ordered)}

    # Separate, scenario-derived stream; keep the persisted seed within the
    # existing SQL INTEGER range without changing the repository schema.
    seed = derive_seed(simulator.seed, "fundamental_regime", "shared") % (2**31 - 1)
    regime = FundamentalReturnRegime.from_statistics_rows(
        calibration_id, instruments, pairs, symbols=ordered, seed=seed
    )
    return regime, initial, stocks, calibration_id


class DailyCalibratedSimulator(Simulator):
    """Run risk calibration and all three EoD VaRs with immutable daily IDs."""

    def __init__(self, *, risk_var: dict | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.risk_var = risk_var or {}
        self.daily_risk_calibration: DailyRiskCalibration | None = None
        self.current_risk_calibration_id: str | None = None
        if self.risk_var.get("enabled", False):
            lookback = int(self.risk_var.get("lookback_sessions", 250))
            self.daily_risk_calibration = DailyRiskCalibration(self, lookback_sessions=lookback)
            self.current_risk_calibration_id = self.daily_risk_calibration.latest_calibration_id

        # A single shared, cutoff-only process: agents see the same underlying
        # fundamentals but retain their own inventory-dependent private values.
        fundamental = _fundamental_state(self, self.daily_risk_calibration)
        self.fundamental_return_regime = fundamental[0] if fundamental else None
        self.fundamental_initial_prices = fundamental[1] if fundamental else {}
        self.fundamental_stock_markets = fundamental[2] if fundamental else {}
        self.fundamental_calibration_id = fundamental[3] if fundamental else None
        if fundamental is not None:
            for agent in self.agents.values():
                agent.fundamental_return_regime = self.fundamental_return_regime
                agent.fundamental_initial_prices = self.fundamental_initial_prices
            self.logger.info(
                f"Fundamental regime: {len(self.fundamental_stock_markets)} stocks, "
                f"historical calibration {self.fundamental_calibration_id}"
            )

    def calculate_eod_risk(self, *, day: int) -> None:
        super().calculate_eod_risk(day=day)
        timings = PhaseTimings.for_simulator(self)
        if self.fundamental_return_regime is not None:
            with timings.measure("end_of_day.fundamental_values"):
                rows = []
                for symbol, market in sorted(self.fundamental_stock_markets.items()):
                    fundamental = self.fundamental_return_regime.value(
                        day, symbol, self.fundamental_initial_prices[symbol]
                    )
                    market_close = _positive_price(symbol, market.last_traded_price)
                    rows.append(
                        {
                            "day": day,
                            "asset_id": market.asset_id,
                            "symbol": symbol,
                            "fundamental_price": fundamental,
                            "market_close": market_close,
                            "gap_pct": 100.0 * (market_close / fundamental - 1.0),
                            "calibration_id": self.fundamental_calibration_id,
                            "seed": self.fundamental_return_regime.seed,
                        }
                    )
                save_eod_fundamental_values(repository=self.repository, rows=rows)

        if self.daily_risk_calibration is not None:
            with timings.measure("end_of_day.risk_calibration"):
                self.current_risk_calibration_id = self.daily_risk_calibration.append_eod(self, day)
            with timings.measure("end_of_day.var"):
                write_eod_var(self, day, self.daily_risk_calibration, self.risk_var)
            self.logger.info(
                f"Risk model and all VaRs EoD {day}: {self.current_risk_calibration_id}"
            )

    def end_sim(self) -> None:
        super().end_sim()
        if self.fundamental_return_regime is not None:
            from pathlib import Path

            from marketsim.plot.fundamental_values import plot_fundamental_values

            figures = plot_fundamental_values(
                repository=self.repository,
                output_dir=Path(self.output_dir) / "fundamental_values",
            )
            self.logger.info(f"Fundamental value plots: {len(figures)}")
