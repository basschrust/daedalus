from datetime import date

import duckdb
import pytest

from marketsim.database.dataset_catalog import (
    add_relation,
    initialize_at,
    initialize_catalog,
    members_on,
    register_memberships,
)


def test_catalog_bootstraps_idempotently():
    with duckdb.connect(":memory:") as con:
        initialize_catalog(con)
        initialize_catalog(con)
        datasets = con.execute("SELECT dataset_id FROM datasets ORDER BY 1").fetchall()
        assert datasets == [("gpw",), ("newconnect",), ("whole_universe",), ("wig20",)]
        assert con.execute("SELECT COUNT(*) FROM dataset_relations").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM scenarios").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM dataset_members").fetchone()[0] == 0


def test_cycles_refused():
    with duckdb.connect(":memory:") as con:
        initialize_catalog(con)
        with pytest.raises(ValueError, match="cycle"):
            add_relation(con, "wig20", "whole_universe")


def test_dated_membership_and_atomic_conflicts():
    with duckdb.connect(":memory:") as con:
        initialize_catalog(con)
        first = dict(
            symbol="ABC",
            instrument_class="stock",
            valid_from="2026-01-01",
            valid_to="2026-06-30",
            source="IKAROS_INDEX_CONSTITUENTS",
        )
        register_memberships(con, "wig20", [first])
        register_memberships(con, "wig20", [first])
        assert members_on(con, "wig20", date(2026, 6, 30)) == ["ABC"]
        assert members_on(con, "wig20", date(2026, 7, 1)) == []
        with pytest.raises(ValueError, match="Overlapping"):
            register_memberships(con, "wig20", [dict(first, valid_from="2026-06-01")])
        assert con.execute("SELECT COUNT(*) FROM dataset_members").fetchone()[0] == 1


def test_initialization_in_existing_cache(tmp_path):
    db_path = initialize_at(tmp_path)
    with duckdb.connect(str(db_path)) as con:
        assert con.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 4
    assert initialize_at(tmp_path) == db_path
