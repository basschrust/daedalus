"""Price/volume negative-control fingerprint contract."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from math import nextafter
from struct import pack
from types import SimpleNamespace

import pytest

from marketsim.database.market_fingerprint import (
    fingerprint_market_prices,
    market_price_volume_fingerprint,
)

# Three markets, including an expired/earlier traded instrument and a market
# that never traded. All stored ticks of traded markets must contribute.
ROWS = [
    (0, 0, 0, 100.0, 100.0, 100.0, 100.0, 0.0, None),
    (0, 0, 1, 100.0, 101.0, 99.0, 101.0, 5.0, None),
    (0, 1, 0, 101.0, 101.0, 101.0, 101.0, 0.0, None),
    (1, 0, 0, 10.0, 10.0, 10.0, 10.0, 3.0, 10.2),
    (2, 0, 0, 20.0, 20.0, 20.0, 20.0, 0.0, 22.0),
    (2, 1, 0, 20.0, 20.0, 20.0, 20.0, 0.0, 23.0),
]


def _create(connection, rows):
    connection.execute(
        """CREATE TABLE market_prices (
        asset_id INTEGER, day INTEGER, time_tick INTEGER,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume DOUBLE, theoretical DOUBLE)"""
    )
    if rows:
        connection.executemany("INSERT INTO market_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    connection.commit()


def _fingerprint(rows, *, batch_size=8192):
    with closing(sqlite3.connect(":memory:")) as connection:
        _create(connection, rows)
        return fingerprint_market_prices(connection, batch_size=batch_size)


def test_known_binary_format_and_counts():
    result = _fingerprint(ROWS)
    expected = sha256(b"daedalus-market-ohlcv-v1\0")
    for row in ROWS[:4]:
        expected.update(pack(">qqq5d", *row[:8]))
    assert result.sha256 == expected.hexdigest()
    assert result.traded_markets == 2
    assert result.ticks == 4
    assert result.sha256 in str(result)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 100])
def test_insertion_order_and_batch_size_are_irrelevant(batch_size):
    assert _fingerprint(ROWS[::-1], batch_size=batch_size) == _fingerprint(ROWS)


@pytest.mark.parametrize("field", [0, 1, 2, 3, 4, 5, 6, 7])
def test_every_key_and_measure_changes_fingerprint(field):
    modified = list(ROWS)
    row = list(modified[1])
    row[field] = row[field] + 10 if field < 3 else nextafter(row[field], float("inf"))
    modified[1] = tuple(row)
    assert _fingerprint(modified).sha256 != _fingerprint(ROWS).sha256


def test_untraded_markets_and_theoretical_marks_do_not_matter():
    modified = [(*row[:8], 9999.0) for row in ROWS[:4]]
    modified.append((9, 0, 0, 2.0, 2.0, 2.0, 2.0, 0.0, 1.0))
    assert _fingerprint(modified) == _fingerprint(ROWS)


def test_first_trade_in_previously_inactive_market_changes_hash():
    modified = list(ROWS)
    modified[-1] = (*ROWS[-1][:7], 1.0, ROWS[-1][-1])
    result = _fingerprint(modified)
    assert result.sha256 != _fingerprint(ROWS).sha256
    assert result.traded_markets == 3
    assert result.ticks == 6


def test_zero_volume_ticks_of_traded_markets_are_included():
    modified = list(ROWS)
    modified[2] = (*ROWS[2][:6], 100.5, *ROWS[2][7:])
    assert _fingerprint(modified).sha256 != _fingerprint(ROWS).sha256
    assert _fingerprint(ROWS[1:]).sha256 != _fingerprint(ROWS).sha256


def test_no_trades_is_explicit_and_deterministic():
    assert _fingerprint(ROWS[4:]) == _fingerprint([])
    result = _fingerprint([])
    assert result.traded_markets == result.ticks == 0


def test_duplicate_selected_key_fails_across_batches():
    with pytest.raises(ValueError, match="Duplicate"):
        _fingerprint(ROWS + [ROWS[1]], batch_size=1)


@pytest.mark.parametrize("bad", [None, float("inf")])
def test_invalid_selected_observations_fail(bad):
    modified = list(ROWS)
    modified[0] = (*ROWS[0][:3], bad, *ROWS[0][4:])
    with pytest.raises(ValueError, match="Invalid market OHLCV"):
        _fingerprint(modified)


def test_repository_wrapper_is_read_only_and_connection_stays_open():
    with closing(sqlite3.connect(":memory:")) as connection:
        _create(connection, ROWS)
        connection.execute("PRAGMA query_only=ON")
        result = market_price_volume_fingerprint(SimpleNamespace(connection=connection))
        assert result == _fingerprint(ROWS)
        assert connection.execute("SELECT COUNT(*) FROM market_prices").fetchone() == (6,)


def test_duckdb_roundtrip_matches_canonical_format(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "daedalus.duckdb"
    with closing(duckdb.connect(str(path))) as connection:
        _create(connection, ROWS[::-1])
        assert fingerprint_market_prices(connection) == _fingerprint(ROWS)
    with closing(duckdb.connect(str(path), read_only=True)) as connection:
        assert fingerprint_market_prices(connection) == _fingerprint(ROWS)
