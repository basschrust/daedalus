"""Check that Daedalus' existing compatibility import initializes its catalog."""

from datetime import date

import duckdb

from marketsim.database.dataset_catalog import members_on
from marketsim.scenarios.prepared_cache import PreparedDatasetCache


def test_catalog_created_by_normal_prepared_cache(tmp_path):
    cache = PreparedDatasetCache(root=tmp_path)
    cache.data_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(cache.db_path)) as con:
        cache._init_tables(con)
        assert con.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 4
        assert con.execute("SELECT COUNT(*) FROM scenarios").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM dataset_relations").fetchone()[0] == 3
        assert members_on(con, "wig20", date(2026, 12, 1)) == []
