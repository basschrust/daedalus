"""DuckDB catalog for Daedalus universes and scenario definitions.

This is metadata, not a second store of Ikaros prices or simulated trades.
Index membership history is accepted only from explicit dated source records.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable, Mapping

import duckdb

DATASETS = (
    ("whole_universe", "All supported venues and instruments", "COMPOSITE", None),
    ("gpw", "GPW Main Market", "VENUE", "GPW"),
    ("newconnect", "NewConnect", "VENUE", "NC"),
    ("wig20", "WIG20 constituent universe", "INDEX", "GPW"),
)

RELATIONS = (
    ("whole_universe", "gpw"),
    ("whole_universe", "newconnect"),
    ("gpw", "wig20"),
)

SCENARIOS = (
    ("wig20", "wig20", "wig20.yaml", "wig20_auto.yaml"),
    ("gpw", "gpw", "gpw.yaml", "gpw_auto.yaml"),
    ("newconnect", "newconnect", "newconnect.yaml", "newconnect_auto.yaml"),
)


def initialize_catalog(connection: duckdb.DuckDBPyConnection) -> None:
    """Idempotently install catalog tables and built-in universe relationships."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id VARCHAR PRIMARY KEY,
            description VARCHAR NOT NULL,
            dataset_kind VARCHAR NOT NULL,
            venue VARCHAR,
            enabled BOOLEAN NOT NULL DEFAULT TRUE
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS dataset_relations (
            parent_dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
            child_dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
            PRIMARY KEY (parent_dataset_id, child_dataset_id),
            CHECK (parent_dataset_id <> child_dataset_id)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS dataset_members (
            dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
            symbol VARCHAR NOT NULL,
            instrument_class VARCHAR NOT NULL,
            valid_from DATE NOT NULL,
            valid_to DATE,
            source VARCHAR NOT NULL,
            PRIMARY KEY (dataset_id, symbol, valid_from),
            CHECK (valid_to IS NULL OR valid_to >= valid_from)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS scenarios (
            scenario_id VARCHAR PRIMARY KEY,
            dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
            settings_yaml VARCHAR NOT NULL,
            generated_yaml VARCHAR,
            enabled BOOLEAN NOT NULL DEFAULT TRUE
        )
    """)
    for item in DATASETS:
        connection.execute(
            """
            INSERT INTO datasets (dataset_id, description, dataset_kind, venue)
            VALUES (?, ?, ?, ?) ON CONFLICT (dataset_id) DO NOTHING
        """,
            item,
        )
    for item in RELATIONS:
        connection.execute(
            """
            INSERT INTO dataset_relations (parent_dataset_id, child_dataset_id)
            VALUES (?, ?) ON CONFLICT DO NOTHING
        """,
            item,
        )
    for item in SCENARIOS:
        connection.execute(
            """
            INSERT INTO scenarios (scenario_id, dataset_id, settings_yaml, generated_yaml)
            VALUES (?, ?, ?, ?) ON CONFLICT (scenario_id) DO NOTHING
        """,
            item,
        )


def add_relation(connection: duckdb.DuckDBPyConnection, parent: str, child: str) -> None:
    """Attach an existing dataset to another, rejecting direct/indirect cycles."""
    if parent == child:
        raise ValueError("A dataset cannot be its own parent")
    for key in (parent, child):
        if (
            connection.execute("SELECT 1 FROM datasets WHERE dataset_id = ?", [key]).fetchone()
            is None
        ):
            raise ValueError(f"Unknown dataset: {key}")
    has_cycle = connection.execute(
        """
        WITH RECURSIVE descendants(id) AS (
            SELECT child_dataset_id FROM dataset_relations WHERE parent_dataset_id = ?
            UNION
            SELECT r.child_dataset_id FROM dataset_relations r
            JOIN descendants d ON r.parent_dataset_id = d.id
        ) SELECT 1 FROM descendants WHERE id = ? LIMIT 1
    """,
        [child, parent],
    ).fetchone()
    if has_cycle:
        raise ValueError(f"Dataset relation {parent} -> {child} creates a cycle")
    connection.execute(
        """
        INSERT INTO dataset_relations VALUES (?, ?) ON CONFLICT DO NOTHING
    """,
        [parent, child],
    )


def register_memberships(
    connection: duckdb.DuckDBPyConnection,
    dataset: str,
    memberships: Iterable[Mapping],
) -> int:
    """Store authoritative effective-dated membership (end dates inclusive).

    This API never guesses a valid_from date from a prepared snapshot cutoff.
    Reimporting identical rows is safe. Overlapping periods for the same symbol
    and dataset are refused to avoid ambiguous historical universes.
    """
    if (
        connection.execute("SELECT 1 FROM datasets WHERE dataset_id = ?", [dataset]).fetchone()
        is None
    ):
        raise ValueError(f"Unknown dataset: {dataset}")
    rows = []
    for entry in memberships:
        symbol = str(entry["symbol"]).strip().upper()
        instrument_class = str(entry["instrument_class"]).strip().lower()
        start = date.fromisoformat(str(entry["valid_from"])[:10])
        end = entry.get("valid_to")
        end = date.fromisoformat(str(end)[:10]) if end is not None else None
        source = str(entry["source"]).strip()
        if not symbol or not instrument_class or not source or (end is not None and end < start):
            raise ValueError("Invalid dataset membership")
        rows.append((dataset, symbol, instrument_class, start, end, source))
    if not rows:
        return 0
    # Do all checks and writes in a single transaction on the same connection.
    connection.execute("BEGIN TRANSACTION")
    try:
        for row in rows:
            existing = connection.execute(
                """
                SELECT instrument_class, valid_from, valid_to, source
                FROM dataset_members WHERE dataset_id = ? AND symbol = ?
            """,
                row[:2],
            ).fetchall()
            for cls, start, end, source in existing:
                if (cls, start, end, source) == (row[2], row[3], row[4], row[5]):
                    break
                if row[3] <= (end or date.max) and start <= (row[4] or date.max):
                    raise ValueError(f"Overlapping membership for {dataset}/{row[1]}")
            else:
                connection.execute("INSERT INTO dataset_members VALUES (?, ?, ?, ?, ?, ?)", row)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    return len(rows)


def members_on(connection: duckdb.DuckDBPyConnection, dataset: str, as_of: date) -> list[str]:
    """Get directly registered members; no invented membership through parents."""
    return [
        row[0]
        for row in connection.execute(
            """
        SELECT symbol FROM dataset_members
        WHERE dataset_id = ? AND valid_from <= ?
          AND (valid_to IS NULL OR valid_to >= ?)
        ORDER BY symbol
    """,
            [dataset, as_of, as_of],
        ).fetchall()
    ]


def catalog_path(root: Path) -> Path:
    return Path(root) / "input" / "market_data" / "market_cache.duckdb"


def initialize_at(root: Path) -> Path:
    """Initialize shared catalog in the existing prepared-data cache."""
    path = catalog_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as connection:
        initialize_catalog(connection)
    return path


def register_snapshot_memberships(
    *,
    db_path: Path,
    dataset: str,
    markets: Mapping[str, Mapping],
    cutoff: date,
) -> None:
    """Store point-in-time market memberships from a prepared scenario.

    This is database-layer persistence: the scenario layer never opens a DB or
    issues SQL. A snapshot provides evidence for its cutoff date only.
    """

    def member(symbol: str, instrument_class: str) -> dict:
        return {
            "symbol": symbol,
            "instrument_class": instrument_class,
            "valid_from": cutoff,
            "valid_to": cutoff,
            "source": "DAEDALUS_PREPARED_SNAPSHOT",
        }

    all_members = []
    for key, market in markets.items():
        if not isinstance(market, Mapping):
            continue
        symbol = market.get("symbol") or market.get("short_name") or key
        instrument_class = market.get("instrument_class")
        if symbol and instrument_class:
            all_members.append(member(str(symbol), str(instrument_class)))

    # Validate dependent index components before any snapshot is persisted.
    index_members = []
    if dataset == "gpw" and isinstance(markets.get("wig20"), Mapping):
        for item in markets["wig20"].get("components") or []:
            security_key = str(item.get("security", ""))
            component = markets.get(security_key, {})
            if not component:
                raise ValueError(f"WIG20 constituent not in GPW snapshot: {security_key}")
            index_members.append(member(str(component.get("symbol") or security_key), "stock"))

    with duckdb.connect(str(db_path)) as connection:
        initialize_catalog(connection)
        if dataset in {"gpw", "newconnect", "wig20"}:
            register_memberships(connection, dataset, all_members)
        if index_members:
            register_memberships(connection, "wig20", index_members)
