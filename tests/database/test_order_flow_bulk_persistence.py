"""Large EoD reconciliation batches must not use row-by-row INSERTs."""

from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.database.order_flow_check_schema import CHECK_SPECS


def test_large_granular_batch_with_busy_shared_connection(tmp_path):
    repository = Repository(output_dir=tmp_path)
    try:
        day = 2
        rows = [
            {
                "day": day,
                "asset_id": 9,
                "passed": True,
                "order_id": i,
                "root_order_id": i,
                "parent_id": None,
                "order_qty": 10,
                "executed_qty": 0,
                "excess_qty": 0,
                "lineage_ok": True,
            }
            for i in range(150)
        ]
        # Previous EoD failures occurred with a pending SELECT on the shared
        # connection. A fresh cursor must handle the bulk DataFrame safely.
        repository.connection.execute("SELECT i FROM range(1000) r(i)")
        assert repository.connection.fetchone() == (0,)
        repository.save_order_flow_checks({"eod_chk_qty": rows})
        assert repository.connection.execute(
            "SELECT COUNT(*), SUM(order_qty) FROM eod_chk_qty WHERE day = 2"
        ).fetchone() == (150, 1500)
        assert repository.connection.execute(
            "SELECT COUNT(DISTINCT id) FROM eod_chk_qty"
        ).fetchone() == (150,)
    finally:
        repository.connection.close()


def test_small_summary_batch_still_works(tmp_path):
    repository = Repository(output_dir=tmp_path)
    try:
        row = {
            "day": 0,
            "asset_id": 3,
            "passed": True,
            "buy_vol": 12,
            "sell_vol": 12,
            "exec_vol": 12,
            "buy_diff": 0,
            "sell_diff": 0,
            "imbalance": 0,
        }
        assert "eod_chk_vol" in CHECK_SPECS
        repository.save_order_flow_checks({"eod_chk_vol": [row]})
        assert repository.connection.execute("SELECT exec_vol FROM eod_chk_vol").fetchone() == (12,)
    finally:
        repository.connection.close()
