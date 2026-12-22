"""DuckDB EoD bulk writes preserve legacy replace/append and failure semantics."""

from pathlib import Path
from unittest.mock import Mock

import duckdb
import pytest

from marketsim.database.connectors.duckdb_batch import DuckDBBatch
from marketsim.database.connectors.duckdb_storage import Repository
from marketsim.database.risk.scenario_greeks_queries import (
    ensure_scenario_greek_tables,
    persist_scenario_greek_results,
)


@pytest.mark.parametrize("mode", ["legacy", "optimized"])
def test_greek_replace_is_key_local_and_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", mode)
    repo = Repository(output_dir=tmp_path)
    try:
        repo.ensure_greek_tables()
        option = (0, 3, 1, "BLACK_SCHOLES", 0.1, 0.2, 0.3, 0.4, 0.5, 10.0, "C")
        agent = (0, 2, 3, 1, -2, 0.1, -2.0, 10.0, "C", -4.0, -6.0, -8.0, -10.0)
        other = (0, 4, *option[2:])
        repo.save_eod_greek_results(0, "C", [option, other], [agent])
        revised = (*option[:4], 0.9, *option[5:])
        repo.save_eod_greek_results(0, "C", [revised], [agent])
        assert repo.connection.execute(
            "SELECT asset_id, delta FROM eod_option_greeks ORDER BY asset_id"
        ).fetchall() == [(3, 0.9), (4, 0.1)]
        assert repo.connection.execute(
            "SELECT COUNT(*) FROM eod_agent_option_greeks"
        ).fetchone() == (1,)
        # Preserve the old last-row-wins behavior for duplicate replacement keys.
        repo.save_eod_greek_results(0, "C", [option, revised], [])
        assert repo.connection.execute(
            "SELECT delta FROM eod_option_greeks WHERE asset_id=3"
        ).fetchone() == (0.9,)
    finally:
        repo.connection.close()


@pytest.mark.parametrize("cleanup_uses_sql", [False, True])
def test_bulk_replace_rolls_back_on_insert_error(tmp_path: Path, cleanup_uses_sql: bool) -> None:
    with duckdb.connect(str(tmp_path / "test.duckdb")) as connection:
        connection.execute("CREATE TABLE sample (id BIGINT PRIMARY KEY, amount INTEGER)")
        connection.execute("INSERT INTO sample VALUES (9007199254740993, 7)")
        bulk_connection = connection
        if cleanup_uses_sql:
            # Some DuckDB builds fail unregister() inside an aborted transaction.
            # Exercise that behavior on every platform using an actual DuckDB
            # catalog statement, rather than fabricating a conversion error.
            bulk_connection = Mock(wraps=connection)
            bulk_connection.unregister.side_effect = lambda name: connection.execute(
                f'DROP VIEW "{name}"'
            )
        with pytest.raises(duckdb.ConversionException, match="invalid") as exc:
            with DuckDBBatch.transaction(connection=bulk_connection):
                DuckDBBatch.insert_rows(
                    connection=bulk_connection,
                    table="sample",
                    columns=("id", "amount"),
                    rows=[(9007199254740993, "invalid")],
                    replace_keys=("id",),
                )
        if cleanup_uses_sql:
            assert any("unregister" in note for note in exc.value.__notes__)
        assert connection.execute("SELECT * FROM sample").fetchall() == [(9007199254740993, 7)]
        assert "_eod_bulk_rows" not in {r[0] for r in connection.execute("SHOW TABLES").fetchall()}
        # The rollback must also leave the connection and staging name reusable.
        with DuckDBBatch.transaction(connection=connection):
            DuckDBBatch.insert_rows(
                connection=connection,
                table="sample",
                columns=("id", "amount"),
                rows=[(9007199254740993, 8)],
                replace_keys=("id",),
            )
        assert connection.execute("SELECT * FROM sample").fetchall() == [(9007199254740993, 8)]
        assert "_eod_bulk_rows" not in {r[0] for r in connection.execute("SHOW TABLES").fetchall()}


def test_scenario_replacement_rolls_back_both_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "optimized")
    repo = Repository(output_dir=tmp_path)
    try:
        ensure_scenario_greek_tables(repository=repo)
        option = (
            0,
            3,
            1,
            "C",
            0.0,
            100.0,
            100.0,
            0.2,
            0.1,
            0.1,
            0.1,
            0.1,
            0.1,
            0.0,
            0.0,
            10.0,
            "BLACK_SCHOLES",
        )
        agent = (0, 2, 3, 1, "C", 0.0, 2, 10.0, 2.0, 2.0, 0.0, 0.0)
        persist_scenario_greek_results(
            repository=repo, day=0, calibration_id="C", option_rows=[option], agent_rows=[agent]
        )
        invalid = (*agent[:6], "invalid", *agent[7:])
        with pytest.raises(duckdb.ConversionException):
            persist_scenario_greek_results(
                repository=repo, day=0, calibration_id="C", option_rows=[], agent_rows=[invalid]
            )
        assert repo.connection.execute(
            "SELECT COUNT(*) FROM eod_option_scenario_greeks"
        ).fetchone() == (1,)
        assert repo.connection.execute(
            "SELECT COUNT(*) FROM eod_agent_option_scenario_greeks"
        ).fetchone() == (1,)
    finally:
        repo.connection.close()
