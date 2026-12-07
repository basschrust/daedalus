from pathlib import Path
from typing import Any

from marketsim.database.repositories.interface import RepositoryInterface


def create_repository(
    *,
    driver: str = "duckdb",
    output_dir: Path | str = "tmp",
    **config: Any,
) -> RepositoryInterface:
    if driver == "duckdb":
        from marketsim.database.connectors.duckdb_storage import Repository

        repository = Repository(output_dir=output_dir)
    elif driver == "snowflake":
        from marketsim.database.connectors.snowflake_storage import SnowflakeRepository

        repository = SnowflakeRepository(output_dir=output_dir, **config)
    else:
        raise ValueError(f"Unsupported database driver: {driver}")

    # Shared reference bootstrap, independent of the persistence backend.
    # Existing dated rows are never overwritten by bundled CSVs.
    try:
        from marketsim.database.price_tick_reference import ensure_price_rule_tables

        ensure_price_rule_tables(repository)
    except Exception:
        repository.close()
        raise
    return repository
