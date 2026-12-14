"""64-bit child IDs must remain exact through DuckDB and upgrades."""

import pandas as pd
import pytest

from marketsim.utils.distributed_ids import MarketChildIds


def _repository(tmp_path):
    pytest.importorskip("duckdb")
    from marketsim.database.connectors.duckdb_storage import Repository

    return Repository(tmp_path)


def test_fresh_schema_preserves_large_order_references(tmp_path):
    repo = _repository(tmp_path)
    child_ids = MarketChildIds(7)
    first, second = child_ids.next_child(), child_ids.next_child()
    rows = [
        {
            "day": 0,
            "price": 100.0,
            "order_type": 1,
            "quantity": 10,
            "agent_id": 2,
            "time": 1,
            "order_id": 4,
            "asset_id": 7,
            "executed_price": None,
            "executed_mode": None,
            "parent_id": None,
            "root_order_id": 4,
            "seq_num": 1,
            "matched_with": first,
            "valid_until": None,
            "status": "UNMATCHED",
            "cancel_reason": None,
            "cancel_time": None,
            "executed_quantity": 0,
        },
        {
            "day": 0,
            "price": 100.0,
            "order_type": 1,
            "quantity": 6,
            "agent_id": 2,
            "time": 1,
            "order_id": second,
            "asset_id": 7,
            "executed_price": None,
            "executed_mode": None,
            "parent_id": first,
            "root_order_id": 4,
            "seq_num": 1,
            "matched_with": None,
            "valid_until": None,
            "status": "UNMATCHED",
            "cancel_reason": None,
            "cancel_time": None,
            "executed_quantity": 0,
        },
    ]
    frame = pd.DataFrame(rows)
    # The source records must be used: converting an inferred float64 parent
    # column to Int64 *afterwards* would already have lost precision.
    for name in ("order_id", "parent_id", "root_order_id", "matched_with", "seq_num"):
        frame[name] = pd.array([row[name] for row in rows], dtype="Int64")
    repo.save_orders(frame)
    actual = repo.connection.execute(
        "SELECT order_id, parent_id, matched_with FROM market_orders ORDER BY order_id"
    ).fetchall()
    assert actual == [(4, None, first), (second, first, None)]
    repo.connection.close()


def test_existing_32bit_order_tables_are_widened(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "daedalus.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute(
            "CREATE TABLE market_orders (order_id INTEGER, parent_id INTEGER, matched_with INTEGER)"
        )
        connection.execute("CREATE TABLE market_trades (order_id INTEGER, matched_with INTEGER)")
    repo = _repository(tmp_path)
    for table, names in (
        ("market_orders", ("order_id", "parent_id", "matched_with")),
        ("market_trades", ("order_id", "matched_with")),
    ):
        cols = {
            row[1].lower(): row[2].upper()
            for row in repo.connection.execute(f"PRAGMA table_info('{table}')").fetchall()
        }
        assert all(cols[name] == "BIGINT" for name in names)
    cols = {
        row[1].lower()
        for row in repo.connection.execute("PRAGMA table_info('market_orders')").fetchall()
    }
    assert "seq_num" in cols
    repo.connection.close()
