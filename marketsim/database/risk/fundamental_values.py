"""Persist and retrieve the hidden stock fundamental-value path at EOD.

This module owns SQL; the simulator and plotting layers call these functions
without direct database access. Supports both existing repository backends.
"""

from __future__ import annotations

from math import isclose, isfinite

COLUMNS = (
    "day",
    "asset_id",
    "symbol",
    "fundamental_price",
    "market_close",
    "gap_pct",
    "calibration_id",
    "seed",
)

DDL = """CREATE TABLE IF NOT EXISTS eod_fundamental_values (
    day INTEGER, asset_id INTEGER, symbol VARCHAR,
    fundamental_price DOUBLE, market_close DOUBLE,
    gap_pct DOUBLE, calibration_id VARCHAR, seed INTEGER
)"""


def _rows(repository, sql: str, params: tuple = ()) -> list[tuple]:
    if hasattr(repository, "_execute"):
        with repository.connection.cursor() as cursor:
            cursor.execute(sql, params)
            return list(cursor.fetchall())
    return repository.connection.execute(sql, params).fetchall()


def _execute(repository, sql: str, params: tuple = ()) -> None:
    if hasattr(repository, "_execute"):
        repository._execute(sql, params)
    else:
        repository.connection.execute(sql, params)


def save_eod_fundamental_values(*, repository, rows: list[dict]) -> None:
    """Write one complete, unique stock cross-section for a given EOD.

    A repeated identical EOD (checkpoint/retry) is idempotent. Conflicting
    values fail explicitly rather than duplicating or overwriting history.
    """
    if not rows:
        return
    days = {int(row["day"]) for row in rows}
    ids = [int(row["asset_id"]) for row in rows]
    if len(days) != 1 or len(ids) != len(set(ids)):
        raise ValueError("Fundamental EOD requires a single day and unique stock IDs")
    for row in rows:
        if set(row) != set(COLUMNS):
            raise ValueError("Unexpected columns in fundamental EOD record")
        fundamental = float(row["fundamental_price"])
        traded = float(row["market_close"])
        gap = float(row["gap_pct"])
        if not (isfinite(fundamental) and fundamental > 0 and isfinite(traded) and traded > 0):
            raise ValueError("Fundamental and market prices must be finite and positive")
        if not isfinite(gap) or not isclose(gap, 100 * (traded / fundamental - 1), abs_tol=1e-8):
            raise ValueError("Inconsistent fundamental price gap")

    _execute(repository, DDL)
    day = days.pop()
    placeholder = "%s" if hasattr(repository, "_execute") else "?"
    existing = _rows(
        repository,
        "SELECT " + ", ".join(COLUMNS) + " FROM eod_fundamental_values "
        f"WHERE day={placeholder} ORDER BY asset_id",
        (day,),
    )
    expected = sorted(
        (tuple(row[name] for name in COLUMNS) for row in rows),
        key=lambda record: record[1],
    )
    if existing:
        if len(existing) != len(expected):
            raise ValueError(f"Incomplete or conflicting fundamental EOD at day={day}")
        for left, right in zip(existing, expected):
            if any(
                not isclose(float(actual), float(expected_value), rel_tol=1e-10, abs_tol=1e-8)
                if idx in (3, 4, 5)
                else str(actual) != str(expected_value)
                for idx, (actual, expected_value) in enumerate(zip(left, right))
            ):
                raise ValueError(f"Conflicting fundamental EOD at day={day}")
        return

    insert = (
        "INSERT INTO eod_fundamental_values ("
        + ", ".join(COLUMNS)
        + ") VALUES ("
        + ", ".join([placeholder] * len(COLUMNS))
        + ")"
    )
    # Existing rows are checked before writing so EOD retry cannot silently
    # overwrite prior observations. Partial batches are detected on retry.
    if hasattr(repository, "_execute"):
        for values in expected:
            _execute(repository, insert, values)
    else:
        repository.connection.executemany(insert, expected)


def load_fundamental_values(*, repository) -> list[dict]:
    """Load stored fundamentals for plotting, using the active repository."""
    data = _rows(
        repository,
        "SELECT " + ", ".join(COLUMNS) + " FROM eod_fundamental_values ORDER BY asset_id, day",
    )
    return [dict(zip(COLUMNS, record)) for record in data]
