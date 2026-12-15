"""Versioned fingerprints of persisted OHLCV, executions and order lifecycles."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from struct import Struct, error as StructError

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


# The ledger formats have separate domain tags. Each has a fixed column order,
# signed 64-bit integers, binary64 prices, nullable field presence bytes, and
# length-prefixed UTF-8 strings. Database surrogate execution_id is deliberately
# excluded: it can depend on the order in which independent markets save rows.
_EXECUTION_VERSION = b"daedalus-market-executions-v1\0"
_EXECUTION_QUERY = """
    SELECT asset_id, day, event_seq, time_tick, quantity,
           buy_order_id, sell_order_id, buy_agent_id, sell_agent_id, price,
           arrival_seq, aggressor_side, trading_phase
    FROM market_executions
    ORDER BY asset_id, day, event_seq
"""
_ORDER_VERSION = b"daedalus-market-orders-v1\0"
_ORDER_QUERY = """
    SELECT asset_id, day, order_id, time, agent_id, order_type, quantity, price,
           executed_price, executed_mode, parent_id, root_order_id, seq_num,
           matched_with, valid_until, status, cancel_reason, cancel_time,
           executed_quantity
    FROM market_orders
    ORDER BY asset_id, day, order_id
"""
# Schema symbols: q = signed int64, d = IEEE binary64, s = UTF-8 string;
# uppercase means SQL NULL is allowed. All persisted non-surrogate fields
# are included. Nullable fields are not replaced with economic defaults.
_EXECUTION_SCHEMA = "qqqqqqqqqdQss"
_ORDER_SCHEMA = "qqqqqqqdDSQQQQQSSQQ"
_INT64 = Struct(">q")
_FLOAT64 = Struct(">d")
_LENGTH = Struct(">I")


@dataclass(frozen=True)
class LedgerFingerprint:
    kind: str
    sha256: str
    markets: int
    rows: int

    def __str__(self) -> str:
        return (
            f"Market {self.kind} SHA-256 (v1): {self.sha256} | "
            f"markets={self.markets} | {self.kind.lower()}={self.rows}\n"
        )


def _integer(value) -> int:
    integer = int(value)
    if value != integer:
        raise ValueError("noninteger ledger field")
    return integer


def _pack_ledger_row(row, schema: str, packed: bytearray) -> None:
    if len(row) != len(schema):
        raise ValueError("unexpected ledger column count")
    for value, code in zip(row, schema):
        if code.isupper():
            packed.append(0 if value is None else 1)
            if value is None:
                continue
            code = code.lower()
        if code == "q":
            packed.extend(_INT64.pack(_integer(value)))
        elif code == "d":
            number = float(value)
            if not isfinite(number):
                raise ValueError("nonfinite ledger price")
            packed.extend(_FLOAT64.pack(number))
        else:
            if not isinstance(value, str):
                raise ValueError("invalid ledger text field")
            encoded = value.encode("utf-8")
            packed.extend(_LENGTH.pack(len(encoded)))
            packed.extend(encoded)


def _fingerprint_ledger(
    connection, *, kind: str, version: bytes, query: str, schema: str, batch_size: int
) -> LedgerFingerprint:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    digest = sha256(version)
    market_count = row_count = 0
    previous_key = None
    with closing(connection.cursor()) as cursor:
        cursor.execute(query)
        while rows := cursor.fetchmany(batch_size):
            packed = bytearray()
            for row in rows:
                try:
                    key = tuple(_integer(value) for value in row[:3])
                    _pack_ledger_row(row, schema, packed)
                except (TypeError, ValueError, OverflowError, StructError) as exc:
                    raise ValueError(f"Invalid market {kind.lower()} observation: {row!r}") from exc
                if previous_key is not None and key <= previous_key:
                    raise ValueError(f"Duplicate or unordered market {kind.lower()} key: {key!r}")
                if previous_key is None or key[0] != previous_key[0]:
                    market_count += 1
                previous_key = key
            digest.update(packed)
            row_count += len(rows)
    return LedgerFingerprint(kind, digest.hexdigest(), market_count, row_count)


def fingerprint_market_executions(connection, *, batch_size: int = 8192) -> LedgerFingerprint:
    """Hash the complete persisted matching ledger in exchange event order.

    Include all execution fields except the database-generated surrogate ID.
    event_seq is unique per market/day and preserves actual exchange ordering;
    time_tick, arrival_seq, counterparties and execution economics are hashed.
    Physical insertion order and cross-market save order are irrelevant.
    """
    return _fingerprint_ledger(
        connection,
        kind="Executions",
        version=_EXECUTION_VERSION,
        query=_EXECUTION_QUERY,
        schema=_EXECUTION_SCHEMA,
        batch_size=batch_size,
    )


def fingerprint_market_orders(connection, *, batch_size: int = 8192) -> LedgerFingerprint:
    """Hash every persisted order record, including non-trading markets.

    Includes submissions, remainders, queue sequence, lineage, cancellations
    and execution aggregates. The table stores lifecycle summaries, not every
    intermediate mutation. NULL is distinct from zero or an empty string.
    """
    return _fingerprint_ledger(
        connection,
        kind="Orders",
        version=_ORDER_VERSION,
        query=_ORDER_QUERY,
        schema=_ORDER_SCHEMA,
        batch_size=batch_size,
    )


def fingerprint_market_outcomes(
    connection, *, batch_size: int = 8192
) -> tuple[MarketFingerprint, LedgerFingerprint, LedgerFingerprint]:
    """Compute all three independent fingerprints on a committed, quiescent run."""
    return (
        fingerprint_market_prices(connection, batch_size=batch_size),
        fingerprint_market_executions(connection, batch_size=batch_size),
        fingerprint_market_orders(connection, batch_size=batch_size),
    )


def market_outcome_fingerprints(
    repository,
) -> tuple[MarketFingerprint, LedgerFingerprint, LedgerFingerprint]:
    return fingerprint_market_outcomes(repository.connection)
