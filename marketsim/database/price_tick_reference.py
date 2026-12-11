"""Venue-neutral, effective-dated security tick-rule reference data.

A rule set can apply to any instrument. Its versions and price intervals live in
``price_rule_ranges``; band-specific ticks live in ``price_rule_ticks``.
Bundled CSVs are seed data ONLY for a completely empty catalog. From that point
on, the simulation database is the reference source. This module does not
normalize prices or modify orders.
"""

from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "input" / "reference"


def _decimal(value: Any) -> Decimal:
    try:
        result = Decimal(str(value))
    except (ValueError, ArithmeticError) as exc:
        raise ValueError(f"Invalid price-rule decimal: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Non-finite price-rule decimal: {value!r}")
    return result


def _date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _fetch(connection: Any, sql: str, values: tuple = ()) -> list[tuple]:
    cursor = connection.cursor()
    try:
        cursor.execute(sql, values)
        return cursor.fetchall()
    finally:
        cursor.close()


def _run(connection: Any, sql: str, values: tuple = ()) -> None:
    cursor = connection.cursor()
    try:
        cursor.execute(sql, values)
    finally:
        cursor.close()


def _connection(repository: Any) -> tuple[Any, str]:
    connection = getattr(repository, "connection", None)
    if connection is None:
        raise TypeError("Price rules require a repository database connection")
    return connection, "%s" if hasattr(repository, "schema") else "?"


def _validate_schedule(
    *,
    rule_set: str,
    schedule_id: str,
    ranges: list[tuple[int, Decimal, Decimal | None]],
    ticks: list[tuple[int, str, Decimal]],
) -> None:
    if not rule_set or not schedule_id or not ranges or not ticks:
        raise ValueError("Every price-rule schedule needs a name, ranges and tick entries")
    ordered = sorted(ranges)
    ids = [row[0] for row in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{schedule_id}: duplicate range identifier")
    for i, (_, lower, upper) in enumerate(ordered):
        if upper is not None and upper <= lower:
            raise ValueError(f"{schedule_id}: invalid price interval")
        if i and ordered[i - 1][2] != lower:
            raise ValueError(f"{schedule_id}: gap or overlap between price intervals")
    if ordered[-1][2] is not None:
        raise ValueError(f"{schedule_id}: last price interval must have no upper bound")
    counts: dict[str, set[int]] = {}
    for range_id, band, tick in ticks:
        if not band or range_id not in ids or tick <= 0:
            raise ValueError(f"{schedule_id}: invalid tick entry")
        seen = counts.setdefault(band, set())
        if range_id in seen:
            raise ValueError(f"{schedule_id}: duplicate tick for band {band!r}")
        seen.add(range_id)
    for band, covered in counts.items():
        if covered != set(ids):
            raise ValueError(f"{schedule_id}: incomplete tick coverage for band {band!r}")


def _seed_rows(reference_dir: Path) -> tuple[list[tuple], list[tuple]]:
    with (reference_dir / "price_rule_ranges.csv").open(encoding="utf-8", newline="") as f:
        raw_ranges = list(csv.DictReader(f))
    with (reference_dir / "price_rule_ticks.csv").open(encoding="utf-8", newline="") as f:
        raw_ticks = list(csv.DictReader(f))
    if not raw_ranges or not raw_ticks:
        raise ValueError("Empty price-rule seed catalog")

    range_rows: list[tuple] = []
    tick_rows: list[tuple] = []
    schedules: dict[str, dict] = {}
    for row in raw_ranges:
        rule_set, schedule_id = row["rule_set"].strip(), row["schedule_id"].strip()
        start = _date(row["valid_from"])
        end = _date(row["valid_to"]) if row["valid_to"] else None
        if end is not None and end <= start:
            raise ValueError(f"{schedule_id}: invalid effective-date interval")
        attrs = (rule_set, start, end)
        entry = schedules.setdefault(schedule_id, {"attrs": attrs, "ranges": [], "ticks": []})
        if entry["attrs"] != attrs:
            raise ValueError(f"{schedule_id}: inconsistent schedule identity or dates")
        rid = int(row["range_id"])
        lower = _decimal(row["price_from"])
        upper = _decimal(row["price_to"]) if row["price_to"] else None
        entry["ranges"].append((rid, lower, upper))
        range_rows.append(
            (
                schedule_id,
                rule_set,
                start.isoformat(),
                end.isoformat() if end else None,
                rid,
                str(lower),
                str(upper) if upper is not None else None,
            )
        )

    for row in raw_ticks:
        schedule_id = row["schedule_id"].strip()
        if schedule_id not in schedules:
            raise ValueError(f"Unknown schedule in tick seed: {schedule_id}")
        band = str(row["band"]).strip()
        rid = int(row["range_id"])
        tick = _decimal(row["tick_size"])
        schedules[schedule_id]["ticks"].append((rid, band, tick))
        tick_rows.append((schedule_id, rid, band, str(tick)))

    for schedule_id, entry in schedules.items():
        _validate_schedule(
            rule_set=entry["attrs"][0],
            schedule_id=schedule_id,
            ranges=entry["ranges"],
            ticks=entry["ticks"],
        )
    rule_versions: dict[str, list[tuple[date, date | None]]] = {}
    for item in schedules.values():
        rule_set, start, end = item["attrs"]
        rule_versions.setdefault(rule_set, []).append((start, end))
    for rule_set, versions in rule_versions.items():
        ordered = sorted(versions)
        for previous, current in zip(ordered, ordered[1:]):
            if previous[1] is None or previous[1] > current[0]:
                raise ValueError(f"{rule_set}: overlapping schedule validity")
    return range_rows, tick_rows


def ensure_price_rule_tables(repository: Any, *, reference_dir: Path | None = None) -> None:
    """Create generic tables and bootstrap bundled rules only if both are empty."""
    if getattr(repository, "_price_rule_tables_ready", False):
        return
    connection, marker = _connection(repository)
    _run(
        connection,
        """CREATE TABLE IF NOT EXISTS market_price_rule_ranges (
        schedule_id VARCHAR(100) NOT NULL,
        rule_set VARCHAR(100) NOT NULL,
        valid_from DATE NOT NULL,
        valid_to DATE,
        range_id INTEGER NOT NULL,
        price_from DECIMAL(38,18) NOT NULL,
        price_to DECIMAL(38,18),
        PRIMARY KEY (schedule_id, range_id)
    )""",
    )
    _run(
        connection,
        """CREATE TABLE IF NOT EXISTS market_price_rule_ticks (
        schedule_id VARCHAR(100) NOT NULL,
        range_id INTEGER NOT NULL,
        band VARCHAR(100) NOT NULL,
        tick_size DECIMAL(38,18) NOT NULL,
        PRIMARY KEY (schedule_id, range_id, band)
    )""",
    )
    counts = _fetch(
        connection,
        "SELECT (SELECT COUNT(*) FROM market_price_rule_ranges), (SELECT COUNT(*) FROM market_price_rule_ticks)",
    )[0]
    if tuple(int(x) for x in counts) == (0, 0):
        ranges, ticks = _seed_rows(reference_dir or REFERENCE_DIR)

        insert_ranges = (
            "INSERT INTO market_price_rule_ranges "
            "(schedule_id,rule_set,valid_from,valid_to,range_id,price_from,price_to) "
            f"VALUES ({','.join([marker] * 7)})"
        )
        insert_ticks = (
            "INSERT INTO market_price_rule_ticks "
            "(schedule_id,range_id,band,tick_size) "
            f"VALUES ({','.join([marker] * 4)})"
        )

        cursor = connection.cursor()
        transaction_started = False

        try:
            cursor.execute("BEGIN")
            transaction_started = True

            for row in ranges:
                cursor.execute(insert_ranges, row)

            for row in ticks:
                cursor.execute(insert_ticks, row)

            cursor.execute("COMMIT")
            transaction_started = False

        except Exception:
            if transaction_started:
                try:
                    cursor.execute("ROLLBACK")
                except Exception:
                    pass
            raise

        finally:
            cursor.close()
    elif 0 in counts:
        raise ValueError("Incomplete price-rule catalog: refusing to overwrite database rows")
    repository._price_rule_tables_ready = True


def load_price_rule_schedule_from_db(
    *,
    repository: Any,
    rule_set: str,
    band: str | int,
    as_of: date,
) -> tuple[tuple[Decimal, Decimal | None, Decimal], ...]:
    """Return immutable intervals for a rule set / band / effective date.

    Works for equities, derivatives, FX or synthetic markets. No GPW-specific
    assumptions about interval counts, bands, or minimum prices.
    """
    if not isinstance(rule_set, str) or not rule_set.strip():
        raise ValueError("rule_set must be a nonempty string")
    band_key = str(band).strip()
    if not band_key or not isinstance(as_of, date):
        raise ValueError("band and as_of date must be supplied")
    ensure_price_rule_tables(repository)
    cache = getattr(repository, "_price_rule_schedule_cache", None)
    if cache is None:
        cache = repository._price_rule_schedule_cache = {}
    key = (rule_set, band_key, as_of)
    if key in cache:
        return cache[key]
    conn, marker = _connection(repository)
    versions = _fetch(
        conn,
        "SELECT schedule_id FROM market_price_rule_ranges "
        f"WHERE rule_set={marker} AND valid_from<={marker} "
        f"AND (valid_to IS NULL OR valid_to>{marker}) "
        "GROUP BY schedule_id ORDER BY schedule_id",
        (rule_set, as_of.isoformat(), as_of.isoformat()),
    )
    if len(versions) != 1:
        raise ValueError(
            f"Expected one price-rule schedule for {rule_set!r} on {as_of}; found {len(versions)}"
        )
    schedule_id = versions[0][0]
    all_ranges = _fetch(
        conn,
        "SELECT range_id, price_from, price_to, valid_from, valid_to, rule_set "
        f"FROM market_price_rule_ranges WHERE schedule_id={marker} ORDER BY range_id",
        (schedule_id,),
    )
    all_ticks = _fetch(
        conn,
        "SELECT range_id, band, tick_size FROM market_price_rule_ticks "
        f"WHERE schedule_id={marker} ORDER BY range_id, band",
        (schedule_id,),
    )
    ranges = [
        (int(rid), _decimal(low), _decimal(high) if high is not None else None)
        for rid, low, high, _, _, _ in all_ranges
    ]
    ticks = [(int(rid), str(code), _decimal(value)) for rid, code, value in all_ticks]
    _validate_schedule(rule_set=rule_set, schedule_id=schedule_id, ranges=ranges, ticks=ticks)
    expected_attrs = None
    for _, _, _, start, end, recorded_rule_set in all_ranges:
        attrs = (str(recorded_rule_set), _date(start), _date(end) if end is not None else None)
        if attrs[0] != rule_set or as_of < attrs[1] or (attrs[2] is not None and as_of >= attrs[2]):
            raise ValueError(f"{schedule_id}: inconsistent schedule effective dates")
        if expected_attrs is not None and attrs != expected_attrs:
            raise ValueError(f"{schedule_id}: inconsistent row dates")
        expected_attrs = attrs
    selected = {rid: tick for rid, code, tick in ticks if code == band_key}
    if len(selected) != len(ranges):
        raise ValueError(f"{schedule_id}: no complete band {band_key!r}")
    result = tuple((low, high, selected[rid]) for rid, low, high in sorted(ranges))
    cache[key] = result
    return result
