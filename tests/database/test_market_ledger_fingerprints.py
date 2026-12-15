"""Canonical order and execution fingerprints, independent of persistence order."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from math import nextafter
from struct import pack
from types import SimpleNamespace

import pytest

from marketsim.database.market_fingerprint import (
    fingerprint_market_executions,
    fingerprint_market_orders,
    fingerprint_market_outcomes,
    fingerprint_market_prices,
    market_outcome_fingerprints,
)

# Execution rows follow the fingerprint query's column order, with the
# database-assigned surrogate ID last. Use IDs beyond float's exact range.
CHILD = (1 << 62) + 77
ROOT = (1 << 40) + 1
EXECUTIONS = [
    (0, 0, 2, 1, 10, ROOT, CHILD, 0, 1, 100.0, 1, "BUY", "continuous", 1),
    (0, 0, 4, 1, 10, ROOT + 1, CHILD + 1, 0, 1, 102.0, 3, "SELL", "continuous", 2),
    (0, 0, 6, 1, 10, ROOT + 2, CHILD + 2, 0, 1, 98.0, 5, "BUY", "continuous", 3),
    (0, 0, 8, 1, 10, ROOT + 3, CHILD + 3, 0, 1, 101.0, 7, "SELL", "continuous", 4),
    (1, 1, 2, 0, 2, ROOT + 4, CHILD + 4, 0, 1, 20.0, None, "BUY", "fixing", 5),
]
ORDERS = [
    (
        0,
        0,
        ROOT,
        1,
        0,
        1,
        10,
        100.0,
        100.0,
        "arrived",
        None,
        ROOT,
        0,
        CHILD,
        5,
        "EXECUTED",
        None,
        None,
        10,
    ),
    (
        0,
        0,
        CHILD,
        1,
        1,
        -1,
        10,
        100.0,
        100.0,
        "waited",
        ROOT + 10,
        ROOT + 10,
        1,
        ROOT,
        5,
        "EXECUTED",
        None,
        None,
        10,
    ),
    # A market with no executions or positive-volume ticks still has orders.
    (
        2,
        0,
        ROOT + 11,
        0,
        0,
        1,
        10,
        5.0,
        None,
        None,
        None,
        ROOT + 11,
        None,
        None,
        1,
        "CANCELLED",
        "EXPIRED",
        2,
        0,
    ),
]
PRICES = [
    (0, 0, 1, 100.0, 102.0, 98.0, 101.0, 40.0),
    (1, 1, 0, 20.0, 20.0, 20.0, 20.0, 2.0),
    (2, 0, 0, 5.0, 5.0, 5.0, 5.0, 0.0),
]


def _create(connection, *, executions=EXECUTIONS, orders=ORDERS, prices=PRICES):
    connection.execute("""
        CREATE TABLE market_executions (
            asset_id INTEGER, day INTEGER, event_seq BIGINT, time_tick INTEGER,
            quantity BIGINT, buy_order_id BIGINT, sell_order_id BIGINT,
            buy_agent_id BIGINT, sell_agent_id BIGINT, price DOUBLE,
            arrival_seq BIGINT, aggressor_side VARCHAR, trading_phase VARCHAR,
            execution_id BIGINT
        )
    """)
    connection.execute("""
        CREATE TABLE market_orders (
            asset_id INTEGER, day INTEGER, order_id BIGINT, time INTEGER,
            agent_id INTEGER, order_type INTEGER, quantity INTEGER, price DOUBLE,
            executed_price DOUBLE, executed_mode VARCHAR, parent_id BIGINT,
            root_order_id BIGINT, seq_num INTEGER, matched_with BIGINT,
            valid_until INTEGER, status VARCHAR, cancel_reason VARCHAR,
            cancel_time INTEGER, executed_quantity INTEGER
        )
    """)
    connection.execute("""
        CREATE TABLE market_prices (
            asset_id INTEGER, day INTEGER, time_tick INTEGER, open DOUBLE,
            high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE
        )
    """)
    for table, records in (
        ("market_executions", executions),
        ("market_orders", orders),
        ("market_prices", prices),
    ):
        if records:
            placeholders = ",".join("?" for _ in records[0])
            connection.executemany(f"INSERT INTO {table} VALUES ({placeholders})", records)
    connection.commit()


def _outcomes(*, batch_size=8192, **kwargs):
    with closing(sqlite3.connect(":memory:")) as connection:
        _create(connection, **kwargs)
        return fingerprint_market_outcomes(connection, batch_size=batch_size)


def _replace(rows, row_index, field_index, value):
    modified = list(rows)
    row = list(modified[row_index])
    row[field_index] = value
    modified[row_index] = tuple(row)
    return modified


def test_counts_and_ohlcv_contract_unchanged():
    price, execution, order = _outcomes()
    assert (price.traded_markets, price.ticks) == (2, 2)
    assert (execution.markets, execution.rows) == (2, 5)
    assert (order.markets, order.rows) == (2, 3)
    assert len({price.sha256, execution.sha256, order.sha256}) == 3
    expected = sha256(b"daedalus-market-ohlcv-v1\0")
    for row in PRICES[:2]:
        expected.update(pack(">qqq5d", *row))
    assert price.sha256 == expected.hexdigest()
    assert "Market Executions SHA-256 (v1):" in str(execution)
    assert "executions=5" in str(execution)
    assert "Market Orders SHA-256 (v1):" in str(order)
    assert "orders=3" in str(order)


def test_known_execution_and_order_binary_formats():
    _, execution, order = _outcomes(executions=EXECUTIONS[:1], orders=ORDERS[:1])
    expected_execution = sha256(b"daedalus-market-executions-v1\0")
    expected_execution.update(pack(">9qd", *EXECUTIONS[0][:10]))
    expected_execution.update(b"\x01" + pack(">q", 1))
    expected_execution.update(pack(">I", 3) + b"BUY")
    expected_execution.update(pack(">I", 10) + b"continuous")
    assert execution.sha256 == expected_execution.hexdigest()

    expected_order = sha256(b"daedalus-market-orders-v1\0")
    expected_order.update(pack(">7qd", *ORDERS[0][:8]))
    expected_order.update(b"\x01" + pack(">d", 100.0))
    expected_order.update(b"\x01" + pack(">I", 7) + b"arrived")
    expected_order.update(b"\x00")  # parent_id
    for value in (ROOT, 0, CHILD, 5):
        expected_order.update(b"\x01" + pack(">q", value))
    expected_order.update(b"\x01" + pack(">I", 8) + b"EXECUTED")
    expected_order.update(b"\x00\x00")  # cancel_reason, cancel_time
    expected_order.update(b"\x01" + pack(">q", 10))
    assert order.sha256 == expected_order.hexdigest()


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8192])
def test_insertion_order_batch_size_and_surrogate_ids_are_irrelevant(batch_size):
    modified = [(*row[:-1], row[-1] + 800) for row in reversed(EXECUTIONS)]
    assert (
        _outcomes(
            executions=modified, orders=ORDERS[::-1], prices=PRICES[::-1], batch_size=batch_size
        )
        == _outcomes()
    )


def test_swapping_two_interior_executions_leaves_ohlcv_but_changes_execution_hash():
    modified = list(EXECUTIONS)
    first, second = modified[1], modified[2]
    # Swap the payloads occupying the same two exchange event positions.
    modified[1] = (*first[:4], *second[4:10], first[10], *second[11:13], first[13])
    modified[2] = (*second[:4], *first[4:10], second[10], *first[11:13], second[13])
    base, swapped = _outcomes(), _outcomes(executions=modified)
    assert base[0] == swapped[0]
    assert base[1].sha256 != swapped[1].sha256
    assert base[2] == swapped[2]


@pytest.mark.parametrize(
    ("field", "new"),
    [
        (0, 9),
        (1, 8),
        (2, 11),
        (3, 9),
        (4, 11),
        (5, ROOT + 99),
        (6, CHILD + 99),
        (7, 4),
        (8, 5),
        (9, nextafter(100.0, float("inf"))),
        (10, 0),
        (11, "SELL"),
        (12, "fixing"),
    ],
)
def test_every_execution_field_except_surrogate_contributes(field, new):
    changed = _outcomes(executions=_replace(EXECUTIONS, 0, field, new))
    assert changed[1].sha256 != _outcomes()[1].sha256


@pytest.mark.parametrize(
    ("field", "new"),
    [
        (0, 9),
        (1, 8),
        (2, ROOT + 99),
        (3, 2),
        (4, 5),
        (5, -1),
        (6, 11),
        (7, nextafter(100.0, float("inf"))),
        (8, nextafter(100.0, float("inf"))),
        (9, "waited"),
        (10, ROOT + 50),
        (11, ROOT + 50),
        (12, 1),
        (13, CHILD + 1),
        (14, 6),
        (15, "PARTIALLY_EXECUTED"),
        (16, "EXPIRED"),
        (17, 5),
        (18, 9),
    ],
)
def test_every_order_field_contributes(field, new):
    changed = _outcomes(orders=_replace(ORDERS, 0, field, new))
    assert changed[2].sha256 != _outcomes()[2].sha256


def test_null_is_not_zero_or_empty_text():
    base = _outcomes()
    assert _outcomes(executions=_replace(EXECUTIONS, 4, 10, 0))[1] != base[1]
    assert _outcomes(orders=_replace(ORDERS, 2, 8, 0.0))[2] != base[2]
    assert _outcomes(orders=_replace(ORDERS, 2, 9, ""))[2] != base[2]
    assert _outcomes(orders=_replace(ORDERS, 2, 12, 0))[2] != base[2]


def test_orders_on_untraded_markets_are_included():
    base, without_unfilled = _outcomes(), _outcomes(orders=ORDERS[:2])
    assert base[:2] == without_unfilled[:2]
    assert base[2].sha256 != without_unfilled[2].sha256


def test_duplicate_keys_fail_even_across_batch_boundaries():
    with pytest.raises(ValueError, match="Duplicate.*executions"):
        _outcomes(executions=EXECUTIONS + [(*EXECUTIONS[0][:-1], 999)], batch_size=1)
    with pytest.raises(ValueError, match="Duplicate.*orders"):
        _outcomes(orders=ORDERS + [ORDERS[0]], batch_size=1)


@pytest.mark.parametrize("bad", [None, float("inf")])
def test_invalid_required_price_fails(bad):
    with pytest.raises(ValueError, match="Invalid market executions"):
        _outcomes(executions=_replace(EXECUTIONS, 0, 9, bad))
    with pytest.raises(ValueError, match="Invalid market orders"):
        _outcomes(orders=_replace(ORDERS, 0, 7, bad))


def test_fractional_integer_and_invalid_text_fail():
    with pytest.raises(ValueError, match="Invalid market executions"):
        _outcomes(executions=_replace(EXECUTIONS, 0, 4, 0.5))
    with pytest.raises(ValueError, match="Invalid market orders"):
        _outcomes(orders=_replace(ORDERS, 0, 16, b"cancel"))


def test_empty_ledgers_are_explicit_and_domain_separated():
    price, execution, order = _outcomes(executions=[], orders=[], prices=[])
    assert price.ticks == execution.rows == order.rows == 0
    assert execution.markets == order.markets == 0
    assert execution.sha256 == sha256(b"daedalus-market-executions-v1\0").hexdigest()
    assert order.sha256 == sha256(b"daedalus-market-orders-v1\0").hexdigest()


def test_repository_wrapper_and_individual_api_read_only():
    with closing(sqlite3.connect(":memory:")) as connection:
        _create(connection)
        connection.execute("PRAGMA query_only=ON")
        result = market_outcome_fingerprints(SimpleNamespace(connection=connection))
        assert result == _outcomes()
        assert result == (
            fingerprint_market_prices(connection),
            fingerprint_market_executions(connection),
            fingerprint_market_orders(connection),
        )
        assert connection.execute("SELECT COUNT(*) FROM market_orders").fetchone() == (3,)


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_fails(batch_size):
    with closing(sqlite3.connect(":memory:")) as connection:
        for fingerprint in (fingerprint_market_executions, fingerprint_market_orders):
            with pytest.raises(ValueError, match="batch_size"):
                fingerprint(connection, batch_size=batch_size)


def test_duckdb_roundtrip_matches_canonical_sqlite_format(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "daedalus.duckdb"
    with closing(duckdb.connect(str(path))) as connection:
        _create(connection, executions=EXECUTIONS[::-1], orders=ORDERS[::-1])
        assert fingerprint_market_outcomes(connection, batch_size=1) == _outcomes()
    with closing(duckdb.connect(str(path), read_only=True)) as connection:
        assert fingerprint_market_outcomes(connection) == _outcomes()
