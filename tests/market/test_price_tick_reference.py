"""Venue-neutral, versioned tick rules: SQLite DB-API compatibility tests."""

import csv
import sqlite3
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from marketsim.database.price_tick_reference import (
    ensure_price_rule_tables,
    load_price_rule_schedule_from_db,
)
from marketsim.market.price import Price, tick_for_price


@pytest.fixture
def repository():
    connection = sqlite3.connect(":memory:")
    repo = SimpleNamespace(connection=connection)
    yield repo
    connection.close()


def load(repo, rule_set="GPW_EQUITY", band="1", as_of=date(2026, 12, 7)):
    return load_price_rule_schedule_from_db(
        repository=repo, rule_set=rule_set, band=band, as_of=as_of
    )


def test_first_run_bootstrap_and_idempotency(repository, tmp_path):
    ensure_price_rule_tables(repository)
    assert (
        repository.connection.execute("SELECT COUNT(*) FROM market_price_rule_ranges").fetchone()[0]
        == 19
    )
    assert (
        repository.connection.execute("SELECT COUNT(*) FROM market_price_rule_ticks").fetchone()[0]
        == 114
    )
    repository._price_rule_tables_ready = False
    ensure_price_rule_tables(repository, reference_dir=tmp_path / "not_present")
    assert (
        repository.connection.execute("SELECT COUNT(*) FROM market_price_rule_ticks").fetchone()[0]
        == 114
    )


@pytest.mark.parametrize(
    "band,price,expected",
    [
        ("1", "0.05", "0.0005"),
        ("1", "49.9999", "0.2"),
        ("1", "50", "0.5"),
        ("2", "50", "0.2"),
        ("3", "50", "0.1"),
        ("4", "50", "0.05"),
        ("5", "50", "0.02"),
        ("6", "50", "0.01"),
        ("6", "0.05", "0.0001"),
    ],
)
def test_unchanged_gpw_seed_values(repository, band, price, expected):
    assert tick_for_price(price=price, schedule=load(repository, band=band)) == Decimal(expected)


def test_rule_version_lookup_is_dated(repository):
    ensure_price_rule_tables(repository)
    db = repository.connection
    db.execute(
        "UPDATE market_price_rule_ranges SET valid_to='2027-01-01' WHERE rule_set='GPW_EQUITY'"
    )
    db.execute(
        "INSERT INTO market_price_rule_ranges SELECT 'GPW_EQUITY_2027', rule_set, "
        "'2027-01-01', NULL, range_id, price_from, price_to "
        "FROM market_price_rule_ranges WHERE schedule_id='GPW_EQUITY_2025_04_01'"
    )
    db.execute(
        "INSERT INTO market_price_rule_ticks SELECT 'GPW_EQUITY_2027', range_id, band, tick_size "
        "FROM market_price_rule_ticks WHERE schedule_id='GPW_EQUITY_2025_04_01'"
    )
    db.execute(
        "UPDATE market_price_rule_ticks SET tick_size='0.25' "
        "WHERE schedule_id='GPW_EQUITY_2027' AND range_id=10 AND band='1'"
    )
    assert tick_for_price(price="50", schedule=load(repository)) == Decimal("0.50")
    assert tick_for_price(price="50", schedule=load(repository, as_of=date(2027, 1, 1))) == Decimal(
        "0.25"
    )


def test_other_instrument_type_is_not_forced_into_gpw_ranges(repository):
    ensure_price_rule_tables(repository)
    db = repository.connection
    db.execute(
        "INSERT INTO market_price_rule_ranges VALUES "
        "('SYNTHETIC_2026', 'SYNTHETIC', '2026-01-01', NULL, 1, '0', NULL)"
    )
    db.execute(
        "INSERT INTO market_price_rule_ticks VALUES ('SYNTHETIC_2026', 1, 'DEFAULT', '0.125')"
    )
    assert load(repository, rule_set="SYNTHETIC", band="DEFAULT") == (
        (Decimal("0"), None, Decimal("0.125")),
    )
    assert tick_for_price(
        price="100.01", schedule=load(repository, "SYNTHETIC", "DEFAULT")
    ) == Decimal("0.125")


def test_unassigned_band_and_unavailable_date_fail(repository):
    with pytest.raises(ValueError, match="complete band"):
        load(repository, band="UNKNOWN")
    with pytest.raises(ValueError, match="Expected one"):
        load(repository, as_of=date(2024, 1, 1))


def test_overlapping_versions_rejected_at_lookup(repository):
    ensure_price_rule_tables(repository)
    db = repository.connection
    db.execute(
        "INSERT INTO market_price_rule_ranges SELECT 'BAD_OVERLAP', rule_set, "
        "'2026-01-01', NULL, range_id, price_from, price_to "
        "FROM market_price_rule_ranges WHERE schedule_id='GPW_EQUITY_2025_04_01'"
    )
    with pytest.raises(ValueError, match="Expected one"):
        load(repository)


def test_missing_part_of_catalog_not_silently_seeded(repository):
    repository.connection.execute("CREATE TABLE market_price_rule_ranges (schedule_id VARCHAR)")
    repository.connection.execute("INSERT INTO market_price_rule_ranges VALUES ('EXISTING')")
    with pytest.raises(ValueError, match="Incomplete price-rule catalog"):
        ensure_price_rule_tables(repository)


def test_reference_only_price_class_still_unmodified():
    assert Price("0.004") == Decimal("0.00")
    assert Price("50.1234") == Decimal("50.12")


def test_bootstrap_can_load_a_new_non_gpw_csv_catalog(repository, tmp_path):
    with (tmp_path / "price_rule_ranges.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "schedule_id",
                "rule_set",
                "valid_from",
                "valid_to",
                "range_id",
                "price_from",
                "price_to",
            ]
        )
        w.writerow(["FX_1", "FX", "2026-01-01", "", 1, "0", "1"])
        w.writerow(["FX_1", "FX", "2026-01-01", "", 2, "1", ""])
    with (tmp_path / "price_rule_ticks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["schedule_id", "range_id", "band", "tick_size"])
        w.writerow(["FX_1", 1, "DEFAULT", "0.00001"])
        w.writerow(["FX_1", 2, "DEFAULT", "0.0001"])
    ensure_price_rule_tables(repository, reference_dir=tmp_path)
    assert tick_for_price(price="1.2", schedule=load(repository, "FX", "DEFAULT")) == Decimal(
        "0.0001"
    )


class _SnowflakeCursor:
    def __init__(self, real):
        self.real = real

    def execute(self, sql, params=()):
        self.real.execute(sql.replace("%s", "?"), params)
        return self

    def fetchall(self):
        return self.real.fetchall()

    def close(self):
        self.real.close()


class _SnowflakeConnection:
    def __init__(self, connection):
        self.connection = connection

    def cursor(self):
        return _SnowflakeCursor(self.connection.cursor())


def test_snowflake_placeholder_path_uses_generic_schema():
    real = sqlite3.connect(":memory:")
    try:
        repo = SimpleNamespace(connection=_SnowflakeConnection(real), schema="SIMULATION_RUN")
        assert tick_for_price(price="50", schedule=load(repo, "GPW_EQUITY", "1")) == Decimal("0.5")
        assert real.execute("SELECT COUNT(*) FROM market_price_rule_ranges").fetchone()[0] == 19
    finally:
        real.close()


def test_generic_schedule_can_store_negative_price_intervals(repository):
    ensure_price_rule_tables(repository)
    db = repository.connection
    db.execute(
        "INSERT INTO market_price_rule_ranges VALUES "
        "('SIGNED_1', 'SIGNED_QUOTE', '2026-01-01', NULL, 1, '-100', '0')"
    )
    db.execute(
        "INSERT INTO market_price_rule_ranges VALUES "
        "('SIGNED_1', 'SIGNED_QUOTE', '2026-01-01', NULL, 2, '0', NULL)"
    )
    db.execute("INSERT INTO market_price_rule_ticks VALUES ('SIGNED_1', 1, 'DEFAULT', '0.01')")
    db.execute("INSERT INTO market_price_rule_ticks VALUES ('SIGNED_1', 2, 'DEFAULT', '0.05')")
    rows = load(repository, "SIGNED_QUOTE", "DEFAULT")
    assert tick_for_price(price="-5", schedule=rows) == Decimal("0.01")
    assert tick_for_price(price="0", schedule=rows) == Decimal("0.05")
