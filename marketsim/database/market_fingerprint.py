"""Versioned fingerprint of persisted simulated tick OHLCV, not metadata."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from struct import Struct

# Explicit byte order and fixed field widths; independent of Python's hash(),
# platform, row insertion order, and SQL backend's internal hashing algorithm.
_VERSION = b"daedalus-market-ohlcv-v1\0"
_ROW = Struct(">qqq5d")
_QUERY = """
    SELECT asset_id, day, time_tick, open, high, low, close, volume
    FROM market_prices
    WHERE asset_id IN (
        SELECT DISTINCT asset_id FROM market_prices WHERE volume > 0
    )
    ORDER BY asset_id, day, time_tick
"""


@dataclass(frozen=True)
class MarketFingerprint:
    sha256: str
    traded_markets: int
    ticks: int

    def __str__(self) -> str:
        return (
            f"Market OHLCV SHA-256 (v1): {self.sha256} | "
            f"traded_markets={self.traded_markets} | ticks={self.ticks}"
        )


def fingerprint_market_prices(connection, *, batch_size: int = 8192) -> MarketFingerprint:
    """Hash every recorded tick of markets with any positive simulated volume.

    Only actual OHLCV is included; theoretical values, run IDs and agent/group
    data are excluded. Include zero-volume ticks for markets that traded at
    least once, even on days before/after their first/last trade. Use the same
    numeric identity plan when comparing scenarios. Both storage backends
    persist these five measures as binary64 values.

    The caller owns the connection. Read from a quiescent, committed run;
    never change the database or use any RNG. Duplicate tick keys and invalid
    selected observations fail explicitly instead of producing an ambiguous hash.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    digest = sha256(_VERSION)
    market_count = tick_count = 0
    previous_key = None
    with closing(connection.cursor()) as cursor:
        cursor.execute(_QUERY)
        while rows := cursor.fetchmany(batch_size):
            packed = bytearray(len(rows) * _ROW.size)
            for i, row in enumerate(rows):
                try:
                    key = tuple(int(value) for value in row[:3])
                    if any(value != integer for value, integer in zip(row[:3], key)):
                        raise ValueError("noninteger tick key")
                    values = tuple(float(value) for value in row[3:])
                    if not all(map(isfinite, values)) or values[-1] < 0:
                        raise ValueError("nonfinite price/volume or negative volume")
                    _ROW.pack_into(packed, i * _ROW.size, *key, *values)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid market OHLCV observation: {row!r}") from exc
                if previous_key is not None and key <= previous_key:
                    raise ValueError(f"Duplicate or unordered market OHLCV tick: {key!r}")
                if previous_key is None or key[0] != previous_key[0]:
                    market_count += 1
                previous_key = key
            digest.update(packed)
            tick_count += len(rows)
    return MarketFingerprint(digest.hexdigest(), market_count, tick_count)


def market_price_volume_fingerprint(repository) -> MarketFingerprint:
    """Read the completed run through its repository's existing connection."""
    return fingerprint_market_prices(repository.connection)
