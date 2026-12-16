"""Portable shape and dashboard tests for the EoD reconciliation fact model."""

import sqlite3

import pytest

from marketsim.database.order_flow_check_schema import (
    CHECK_SPECS,
    columns,
    status_view_sql,
    validate_checks,
)


def test_eight_short_fact_names_and_natural_grains():
    assert tuple(CHECK_SPECS) == (
        "eod_chk_legs",
        "eod_chk_vol",
        "eod_chk_ids",
        "eod_chk_qty",
        "eod_chk_balance",
        "eod_chk_vwap",
        "eod_chk_seq",
        "eod_chk_ticks",
    )
    for table, spec in CHECK_SPECS.items():
        assert len(table) <= 16
        assert set(spec["key"]) <= set(columns(table))
        assert columns(table)["passed"] == "BOOLEAN"
    assert CHECK_SPECS["eod_chk_qty"]["key"] == ("day", "asset_id", "order_id")
    assert CHECK_SPECS["eod_chk_balance"]["key"] == ("day", "asset_id", "root_order_id")
    assert CHECK_SPECS["eod_chk_ticks"]["key"] == ("day", "asset_id", "time_tick")


def test_check_rows_reject_unknown_or_missing_columns():
    with pytest.raises(ValueError, match="Unknown reconciliation"):
        validate_checks({"eod_chk_unknown": []})
    with pytest.raises(ValueError, match="columns mismatch"):
        validate_checks({"eod_chk_vol": [{"day": 0, "asset_id": 7, "passed": True}]})


def test_dashboard_view_missing_is_not_success():
    # SQLite smoke test checks SQL standard syntax and status classification;
    # DuckDB-specific identity/unique constraints are tested separately.
    connection = sqlite3.connect(":memory:")
    connection.create_function(
        "GREATEST",
        -1,
        lambda *values: max((v for v in values if v is not None), default=None),
    )
    for table in CHECK_SPECS:
        field_sql = ", ".join(f"{name} {field_type}" for name, field_type in columns(table).items())
        connection.execute(
            f"CREATE TABLE {table} (id INTEGER PRIMARY KEY AUTOINCREMENT, {field_sql})"
        )
    for table in ("eod_chk_legs", "eod_chk_vol", "eod_chk_seq"):
        connection.execute(f"INSERT INTO {table}(day, asset_id, passed) VALUES(0, 7, 1)")
    connection.execute(f"CREATE VIEW v_eod_chk_status AS {status_view_sql()}")
    values = dict(connection.execute("SELECT check_name, status FROM v_eod_chk_status").fetchall())
    assert len(values) == 8
    assert values["ids"] == "MISSING"
    assert values["balance"] == "N/A"
    assert values["legs"] == "PASS"
    connection.close()


def test_duplicate_natural_keys_are_rejected_before_storage():
    sample = dict.fromkeys(columns("eod_chk_legs"), 0)
    sample.update(day=0, asset_id=7, passed=True)
    with pytest.raises(ValueError, match="duplicate natural key"):
        validate_checks({"eod_chk_legs": [sample, dict(sample)]})
