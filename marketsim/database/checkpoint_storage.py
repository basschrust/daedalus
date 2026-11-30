"""Local DuckDB durability boundary for planned simulation checkpoints.

This is the only checkpoint module allowed to talk directly to a DB cursor.
"""

from __future__ import annotations


def close_local_repository(*, repository: object, flush: bool = False) -> None:
    """Close local DuckDB, optionally forcing a stable on-disk checkpoint first."""
    connection = getattr(repository, "connection", None)
    if connection is None:
        raise ValueError("EoD resume requires a local DuckDB repository connection")
    if flush:
        connection.execute("CHECKPOINT")
    connection.close()
