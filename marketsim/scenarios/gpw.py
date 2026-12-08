"""Prepare GPW and NewConnect market scenarios using shared Ikaros stock histories."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from marketsim.database.ikaros import ikaros_queries
from marketsim.market.historical_prices import load_simulation_dates
from marketsim.scenarios.gpw_universe import discover_derivatives, discover_stocks
from marketsim.scenarios.scenario_settings import build_scenario_settings
from marketsim.scenarios.wig20 import (
    candidate_dates,
    constituents,
    futures_expiration_day,
    to_price,
)

OHLCV = ("open", "high", "low", "close", "volume")


def load_stock_history(
    conn,
    symbols: list[str],
    cutoff: date,
    sessions: int,
) -> dict[str, pd.DataFrame]:
    """Load all stock histories in one Snowflake query."""
    if not symbols:
        return {}

    frame = ikaros_queries.fetch_gpw_stock_histories(conn, symbols, cutoff, sessions)
    history = {}

    for symbol, group in frame.groupby("symbol"):
        data = group[["date", *OHLCV]].copy()
        data["date"] = pd.to_datetime(data["date"])

        for column in ("open", "high", "low", "close"):
            data[column] = data[column].map(to_price)

        data["volume"] = pd.to_numeric(data["volume"], errors="raise")
        data = data.sort_values("date").reset_index(drop=True)

        if data.date.duplicated().any():
            continue
        if (
            (data["volume"] < 0).any()
            or data[list(OHLCV[:4])].isna().any().any()
            or data["volume"].isna().any()
        ):
            continue
        if (
            (data["high"] < data[["open", "low", "close"]].max(axis=1))
            | (data["low"] > data[["open", "high", "close"]].min(axis=1))
        ).any():
            continue
        history[str(symbol)] = data
    return history


def load_index_history(conn, symbol: str, cutoff: date, sessions: int) -> pd.DataFrame:
    frame = ikaros_queries.fetch_gpw_index_history(conn, symbol, cutoff, sessions)
    if frame.empty:
        raise ValueError(f"No historical index prices for {symbol}")
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column].map(to_price)
    frame["volume"] = 0
    return frame.sort_values("date").reset_index(drop=True)


def build_stock_markets(history: dict) -> dict:
    markets = {}
    for symbol, frame in sorted(history.items()):
        key = symbol.lower()
        markets[key] = {
            "name": symbol,
            "short_name": symbol,
            "symbol": symbol,
            "instrument_class": "stock",
            "market_type": "continuous",
            "reference_price": str(frame.close.iloc[-1]),
            "currency": "PLN",
        }
    return markets


def build_index_market(
    symbol: str,
    members: pd.DataFrame,
    history: dict,
    index_history: pd.DataFrame,
) -> dict:
    components = []
    for row in members.itertuples(index=False):
        if row.symbol not in history:
            continue
        components.append(
            {
                "security": row.symbol.lower(),
                "weight": float(row.weight),
                "base_price": str(history[row.symbol].close.iloc[-1]),
            }
        )
    if len(components) != len(members):
        raise ValueError(f"{symbol}: not all index constituents have eligible historical prices")
    return {
        "symbol": symbol,
        "name": symbol,
        "short_name": symbol,
        "instrument_class": "index",
        "components": components,
        "base_index_level": str(index_history.close.iloc[-1]),
    }


def build_futures(
    derivatives: pd.DataFrame,
    market_keys: set[str],
    simulation_dates: list[date],
    margin_rate: float,
) -> tuple[dict, list[dict]]:
    markets = {}
    rejected = []
    for row in derivatives.itertuples(index=False):
        if str(row.instrument_type).upper() not in {"FUTURE", "FUTURES"}:
            continue
        symbol = str(row.symbol)
        key = symbol.lower()
        underlying = str(row.underlying_symbol).lower()
        reason = None
        if underlying not in market_keys:
            reason = "missing_underlying"
        elif key in market_keys or key in markets:
            reason = "duplicate_symbol"
        elif pd.isna(row.multiplier) or float(row.multiplier) <= 0:
            reason = "invalid_multiplier"
        elif pd.isna(row.expiry_date):
            reason = "missing_expiration"
        if reason:
            rejected.append({"symbol": symbol, "instrument_type": "FUTURE", "reason": reason})
            continue
        markets[key] = {
            "symbol": symbol,
            "name": symbol,
            "short_name": symbol,
            "instrument_class": "future",
            "underlying": underlying,
            "expiration": futures_expiration_day(row.expiry_date, simulation_dates),
            "multiplier": float(row.multiplier),
            "margin_rate": margin_rate,
        }
    return markets, rejected


def build_options(
    conn,
    derivatives: pd.DataFrame,
    market_keys: set[str],
    simulation_dates: list[date],
) -> tuple[dict, list[dict]]:
    markets = {}
    rejected = []
    metadata = pd.DataFrame(columns=sorted(ikaros_queries.fetch_option_metadata_columns(conn)))
    columns = set(metadata.columns)
    strike_column = next((c for c in ("strike_price", "strike") if c in columns), None)
    side_column = next(
        (c for c in ("option_type", "option_side", "call_put") if c in columns), None
    )
    option_rows = derivatives.loc[
        derivatives.instrument_type.astype(str).str.upper().isin(["OPTION", "OPTIONS"])
    ]
    if option_rows.empty:
        return markets, rejected
    if strike_column is None or side_column is None:
        for row in option_rows.itertuples(index=False):
            rejected.append(
                {
                    "symbol": row.symbol,
                    "instrument_type": "OPTION",
                    "reason": "option_metadata_schema_unresolved",
                }
            )
        return markets, rejected
    contract_ids = option_rows.contract_id.tolist()
    details = (
        ikaros_queries.fetch_option_contract_details(conn, contract_ids, strike_column, side_column)
        .drop_duplicates("contract_id")
        .set_index("contract_id")
    )
    for row in option_rows.itertuples(index=False):
        symbol = str(row.symbol)
        key = symbol.lower()
        underlying = str(row.underlying_symbol).lower()
        reason = None
        if underlying not in market_keys:
            reason = "missing_underlying"
        elif key in market_keys or key in markets:
            reason = "duplicate_symbol"
        elif row.contract_id not in details.index:
            reason = "missing_option_metadata"
        elif pd.isna(row.multiplier) or float(row.multiplier) != 1:
            reason = "option_multiplier_not_supported"
        elif pd.isna(row.expiry_date):
            reason = "missing_expiration"
        if reason:
            rejected.append({"symbol": symbol, "instrument_type": "OPTION", "reason": reason})
            continue
        detail = details.loc[row.contract_id]
        side = str(detail["side"]).upper()
        side = {"C": "CALL", "P": "PUT"}.get(side, side)
        if side not in {"CALL", "PUT"}:
            reason = "invalid_option_side"
        elif pd.isna(detail["strike"]):
            reason = "missing_strike"
        elif float(detail["strike"]) <= 0:
            reason = "invalid_strike"
        if reason:
            rejected.append({"symbol": symbol, "instrument_type": "OPTION", "reason": reason})
            continue
        markets[key] = {
            "symbol": symbol,
            "name": symbol,
            "short_name": symbol,
            "instrument_class": "option",
            "market_type": "continuous",
            "derivatives_config": {
                "underlying": underlying,
                "strike": float(detail["strike"]),
                "option_side": side,
                "option_type": "European",
                "expiration": futures_expiration_day(row.expiry_date, simulation_dates),
            },
        }
    return markets, rejected


def load_derivative_history(
    conn,
    derivatives: pd.DataFrame,
    symbols: set[str],
    cutoff: date,
    sessions: int,
) -> list[pd.DataFrame]:
    frames = []
    selected = derivatives.loc[derivatives.symbol.astype(str).str.upper().isin(symbols)]
    for row in selected.itertuples(index=False):
        frame = ikaros_queries.fetch_derivative_history(conn, row.contract_id, cutoff, sessions)
        if frame.empty:
            continue
        frame["date"] = pd.to_datetime(frame["date"])
        for column in ("open", "high", "low", "close"):
            frame[column] = frame[column].map(to_price)
        frame["volume"] = pd.to_numeric(frame["volume"], errors="raise")
        frame["symbol"] = row.symbol
        frames.append(frame.sort_values("date")[["symbol", "date", *OHLCV]])
    return frames


def _prepare_stock_venue(conn, settings: dict, root: Path, *, venue: str, dataset: str):
    """Shared stock-only subset of the GPW preparer (currently NewConnect/NC).

    A missing trade on a day is not imputed. The accepted universe is determined
    by Ikaros reference data; no ticker list is embedded in Daedalus.
    """
    lookback = int(settings.get("lookback_sessions", 252))
    minimum = int(settings.get("minimum_history_sessions", 30))
    if not 4 <= minimum <= lookback:
        raise ValueError("Invalid stock history requirements")

    selected = ikaros_queries.fetch_venue_stock_symbols(conn, venue=venue).symbol.tolist()
    universe = sorted({str(symbol).strip() for symbol in selected if str(symbol).strip()})
    if not universe:
        raise ValueError(f"Ikaros has no active stock symbols for venue {venue}")

    # The latest real close in this venue, rather than a WIG20 index, is our cutoff.
    histories = load_stock_history(conn, universe, date.today() - timedelta(days=1), lookback)
    if not histories:
        raise ValueError(f"No usable OHLCV history for venue {venue}")
    # A newly listed symbol with only a few prices must not define the
    # scenario cutoff: the prepared CSV must itself reach that cutoff.
    candidates = {
        symbol: frame
        for symbol, frame in histories.items()
        if len(frame) >= minimum and (frame[list(OHLCV[:4])] > 0).all().all()
    }
    if not candidates:
        raise ValueError(f"{venue}: no stock with {minimum} valid historical sessions")
    cutoff = max(frame.date.iloc[-1].date() for frame in candidates.values())
    recent_floor = cutoff - timedelta(days=14)
    accepted = {}
    rejected = []
    for symbol in universe:
        frame = histories.get(symbol)
        if frame is None or len(frame) < minimum:
            rejected.append({"symbol": symbol, "reason": "insufficient_history"})
        elif (frame[list(OHLCV[:4])] <= 0).any().any():
            rejected.append({"symbol": symbol, "reason": "nonpositive_prices"})
        elif frame.date.iloc[-1].date() < recent_floor:
            rejected.append({"symbol": symbol, "reason": "stale_last_price"})
        else:
            accepted[symbol] = frame
    if not accepted:
        raise ValueError(f"{venue}: no eligible stocks at {cutoff}; see source OHLCV coverage")

    output = root / "input"
    data_dir = output / "market_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_name = f"{dataset}_auto.ohlcv.csv"
    yaml_name = f"{dataset}_auto.yaml"
    frames = []
    for symbol, frame in sorted(accepted.items()):
        data = frame[["date", *OHLCV]].copy()
        data["symbol"] = symbol
        frames.append(data[["symbol", "date", *OHLCV]])
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    prices.to_csv(data_dir / csv_name, index=False)

    market_data = {
        "markets": build_stock_markets(accepted),
        "start_date": (cutoff + timedelta(days=1)).isoformat(),
        "historical_prices": {
            "enabled": True,
            "path": f"market_data/{csv_name}",
            "lookback_sessions": lookback,
            "cutoff_date": cutoff.isoformat(),
            "allow_short_history": sorted(accepted),
        },
    }
    generated = build_scenario_settings(settings=settings, market_data=market_data)
    with (output / yaml_name).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(generated, stream, sort_keys=False)
    pd.DataFrame(rejected, columns=["symbol", "reason"]).to_csv(
        data_dir / f"{dataset}_excluded.csv", index=False
    )
    print(f"{venue} {cutoff}: {len(accepted)} stocks included, {len(rejected)} excluded")
    return output / yaml_name, cutoff, len(accepted)


def prepare(conn, settings: dict, root: Path, *, dataset: str = "gpw"):
    """Prepare a registered equity dataset without creating a separate runner."""
    if dataset == "newconnect":
        return _prepare_stock_venue(conn, settings, root, venue="NC", dataset=dataset)
    if dataset != "gpw":
        raise ValueError(f"Unsupported GPW scenario dataset: {dataset}")

    lookback = int(settings.get("lookback_sessions", 252))
    min_history = int(settings.get("minimum_history_sessions", 30))
    if lookback < 4 or not 4 <= min_history <= lookback:
        raise ValueError("Invalid history requirements")
    dates = candidate_dates(conn, date.today() - timedelta(days=1))
    if not dates:
        raise ValueError("No GPW stock prices available")
    cutoff = pd.Timestamp(dates[0]).date()
    print(f"GPW historical cutoff: {cutoff}")
    stocks = discover_stocks(conn, cutoff)
    if stocks.empty:
        raise ValueError(f"No GPW stocks found for {cutoff}")
    stock_history = load_stock_history(conn, stocks.symbol.tolist(), cutoff, lookback)
    rejected = []
    for symbol in stocks.symbol:
        frame = stock_history.get(symbol)
        if frame is None or len(frame) < min_history:
            rejected.append(
                {"symbol": symbol, "instrument_type": "STOCK", "reason": "insufficient_history"}
            )
            stock_history.pop(symbol, None)
        elif frame.date.iloc[-1].date() != cutoff:
            rejected.append(
                {"symbol": symbol, "instrument_type": "STOCK", "reason": "stale_last_price"}
            )
            stock_history.pop(symbol, None)
    if not stock_history:
        raise ValueError("No eligible WIG stocks")
    wig20_members = constituents(conn, cutoff)
    wig20_history = load_index_history(conn, "WIG20", cutoff, lookback)
    output = root / "input"
    data_dir = output / "market_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with (output / settings.get("agents_profile", "gpw_50d.yaml")).open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream)
    base["days"] = int(settings.get("days", 50))
    base["sim_time"] = int(settings.get("sim_time", 60))
    base["seed"] = int(settings.get("seed", 67))
    base["start_date"] = (cutoff + timedelta(days=1)).isoformat()
    simulation_dates = load_simulation_dates(base)
    markets = build_stock_markets(stock_history)
    missing = set(wig20_members.symbol) - set(stock_history)
    if missing:
        raise ValueError(f"Cannot construct WIG20. Missing constituents: {sorted(missing)}")
    markets["wig20"] = build_index_market("WIG20", wig20_members, stock_history, wig20_history)
    derivatives = discover_derivatives(conn, cutoff)
    futures, futures_rejected = build_futures(
        derivatives, set(markets), simulation_dates, float(settings.get("margin_rate", 0.10))
    )
    markets.update(futures)
    rejected.extend(futures_rejected)
    options, options_rejected = build_options(conn, derivatives, set(markets), simulation_dates)
    markets.update(options)
    rejected.extend(options_rejected)
    frames = []
    for symbol, frame in stock_history.items():
        data = frame.copy()
        data["symbol"] = symbol
        frames.append(data[["symbol", "date", *OHLCV]])
    index_data = wig20_history.copy()
    index_data["symbol"] = "WIG20"
    frames.append(index_data[["symbol", "date", *OHLCV]])
    derivative_symbols = {
        key.upper()
        for key, market in markets.items()
        if market["instrument_class"] in {"future", "option"}
    }
    if derivative_symbols:
        derivative_history = load_derivative_history(
            conn, derivatives, derivative_symbols, cutoff, lookback
        )
        frames.extend(derivative_history)
    csv_name = "gpw_auto.ohlcv.csv"
    yaml_name = "gpw_auto.yaml"
    all_history = pd.concat(frames, ignore_index=True)
    all_history["date"] = pd.to_datetime(all_history["date"]).dt.strftime("%Y-%m-%d")
    all_history.to_csv(data_dir / csv_name, index=False)
    base["historical_prices"] = {
        "enabled": True,
        "path": f"market_data/{csv_name}",
        "lookback_sessions": lookback,
        "cutoff_date": cutoff.isoformat(),
        "allow_short_history": sorted(set(all_history.symbol)),
    }
    base["markets"] = markets
    with (output / yaml_name).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(base, stream, sort_keys=False)
    pd.DataFrame(rejected, columns=["symbol", "instrument_type", "reason"]).to_csv(
        data_dir / "gpw_excluded.csv", index=False
    )
    return output / yaml_name, cutoff, len(markets)
