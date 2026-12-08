"""NewConnect uses existing GPW preparation, Ikaros queries and prepared cache."""

from datetime import date

import pandas as pd
import pytest
import yaml

from input.config import load_config
from marketsim.database.ikaros import ikaros_queries
from marketsim.database.ikaros.ikaros_local import translate_cached_query
from marketsim.database.prepared_cache import selection_signature
from marketsim.scenarios import gpw
from run.simulation_main import DATASETS


def _history(*, symbol: str, days: int = 35, end: date = date(2026, 12, 4)):
    dates = pd.bdate_range(end=end, periods=days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": [10] * days,
            "high": [11] * days,
            "low": [9] * days,
            "close": [10] * days,
            "volume": [15] * days,
        }
    )


def test_newconnect_dataset_uses_existing_gpw_preparer():
    assert DATASETS["newconnect"][2] is gpw.prepare
    assert DATASETS["wig20"][2] is not gpw.prepare
    assert DATASETS["gpw"][2] is gpw.prepare


def test_newconnect_config_has_stock_only_agents():
    config = load_config("newconnect.yaml")
    assert config["dataset"] == "newconnect"
    assert "noise_tight" in config["agents"]
    assert "arbitrageurs" not in config["agents"]
    assert "option_market_makers" not in config["agents"]
    assert all(
        group.get("instrument_classes", ["stock"]) == ["stock"]
        for group in config["agents"].values()
    )


def test_newconnect_uses_venue_catalog_and_writes_stock_only_snapshot(tmp_path, monkeypatch):
    calls = []

    def fetch(conn, *, venue):
        calls.append(venue)
        return pd.DataFrame({"symbol": ["NCA", "NCB", "NCC"]})

    monkeypatch.setattr(ikaros_queries, "fetch_venue_stock_symbols", fetch)
    monkeypatch.setattr(
        gpw,
        "load_stock_history",
        lambda conn, symbols, cutoff, sessions: {
            "NCA": _history(symbol="NCA"),
            "NCB": _history(symbol="NCB", days=10),
            "NCC": _history(symbol="NCC", end=date(2026, 11, 10)),
        },
    )
    scenario, cutoff, count = gpw.prepare(
        None,
        {
            "dataset": "newconnect",
            "days": 5,
            "lookback_sessions": 50,
            "minimum_history_sessions": 30,
            "agents": {"noise": {"agent_class": "NoiseAgent", "number": 1}},
        },
        tmp_path,
        dataset="newconnect",
    )
    assert calls == ["NC"]
    assert cutoff == date(2026, 12, 4)
    assert count == 1
    generated = yaml.safe_load(scenario.read_text(encoding="utf-8"))
    assert list(generated["markets"]) == ["nca"]
    assert generated["markets"]["nca"]["instrument_class"] == "stock"
    assert float(generated["markets"]["nca"]["reference_price"]) == pytest.approx(10.0)
    assert generated["historical_prices"]["path"] == "market_data/newconnect_auto.ohlcv.csv"
    assert "dataset" not in generated
    prices = pd.read_csv(tmp_path / "input/market_data/newconnect_auto.ohlcv.csv")
    assert set(prices.symbol) == {"NCA"}
    excluded = pd.read_csv(tmp_path / "input/market_data/newconnect_excluded.csv")
    assert set(excluded.symbol) == {"NCB", "NCC"}


def test_newconnect_local_and_snowflake_use_same_preparer(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gpw,
        "load_stock_history",
        lambda conn, symbols, cutoff, sessions: {"NCA": _history(symbol="NCA")},
    )
    settings = {
        "dataset": "newconnect",
        "days": 5,
        "lookback_sessions": 50,
        "minimum_history_sessions": 30,
    }
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_venue_stock_symbols",
        lambda conn, *, venue: pd.DataFrame({"symbol": ["NCA"]}),
    )
    local, _, _ = gpw.prepare(None, settings, tmp_path / "local", dataset="newconnect")
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_venue_stock_symbols",
        lambda conn, *, venue: pd.DataFrame({"symbol": ["NCA"]}),
    )
    snowflake, _, _ = gpw.prepare(None, settings, tmp_path / "snowflake", dataset="newconnect")
    left = yaml.safe_load(local.read_text(encoding="utf-8"))
    right = yaml.safe_load(snowflake.read_text(encoding="utf-8"))
    assert left == right


def test_venue_symbols_query_is_scoped_and_parameterized():
    class Cursor:
        description = [("SYMBOL",)]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def execute(self, query, params):
            assert '"VENUE"' in query
            assert params == ("NC",)

        def fetchall(self):
            return [("NCA",)]

    class Conn:
        def cursor(self):
            return Cursor()

    assert ikaros_queries.fetch_venue_stock_symbols(Conn(), venue="NC").symbol.tolist() == ["NCA"]
    with pytest.raises(ValueError, match="Unsupported stock venue"):
        ikaros_queries.fetch_venue_stock_symbols(Conn(), venue="unknown")


def test_newconnect_has_its_own_cache_signature():
    settings = {"days": 5, "lookback_sessions": 252, "minimum_history_sessions": 30}
    result = selection_signature("newconnect", settings, settings)
    modified = {**settings, "minimum_history_sessions": 50}
    assert result != selection_signature("newconnect", modified, modified)
    assert result != selection_signature("gpw", settings, settings)


def test_cached_ikaros_venue_query_uses_staged_registry():
    statement = 'SELECT "SYMBOL" FROM SECURITIES WHERE "VENUE"=%s'
    translated = translate_cached_query(statement)
    assert 'FROM "IKAROS_SECURITIES"' in translated
    assert "?" in translated


def test_short_history_on_latest_day_does_not_move_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ikaros_queries,
        "fetch_venue_stock_symbols",
        lambda conn, *, venue: pd.DataFrame({"symbol": ["NCA", "NEW"]}),
    )
    monkeypatch.setattr(
        gpw,
        "load_stock_history",
        lambda conn, symbols, cutoff, sessions: {
            "NCA": _history(symbol="NCA", end=date(2026, 12, 3)),
            "NEW": _history(symbol="NEW", days=2, end=date(2026, 12, 4)),
        },
    )
    path, cutoff, count = gpw.prepare(
        None,
        {
            "dataset": "newconnect",
            "lookback_sessions": 40,
            "minimum_history_sessions": 30,
            "days": 5,
        },
        tmp_path,
        dataset="newconnect",
    )
    assert (cutoff, count) == (date(2026, 12, 3), 1)
    observed = pd.read_csv(tmp_path / "input/market_data/newconnect_auto.ohlcv.csv")
    assert max(observed.date) == "2026-12-03"
    assert yaml.safe_load(path.read_text())["historical_prices"]["cutoff_date"] == "2026-12-03"


def test_local_staging_reuses_same_venue_query_as_snowflake(tmp_path):
    import duckdb

    from marketsim.database.ikaros.ikaros_local import (
        CachedIkarosConnection,
        stage_local_ikaros,
    )

    source = tmp_path / "ikaros.duckdb"
    cache = tmp_path / "market_cache.duckdb"
    with duckdb.connect(str(source)) as conn:
        conn.execute('CREATE TABLE "PRICES" ("SYMBOL" VARCHAR, "DATE" DATE)')
        conn.execute('CREATE TABLE "INDEX_PRICES" ("INDEX_SYMBOL" VARCHAR, "DATE" DATE)')
        conn.execute(
            'CREATE TABLE "SECURITIES" ("SYMBOL" VARCHAR, "VENUE" VARCHAR, "IS_ACTIVE" BOOLEAN)'
        )
        conn.execute(
            "INSERT INTO SECURITIES VALUES ('NCA', 'NC', TRUE), "
            "('NCI', 'NC', FALSE), ('GPWA', 'GPW', TRUE)"
        )
    staged = stage_local_ikaros(source_path=source, cache_path=cache)
    assert staged.table_rows["SECURITIES"] == 3
    assert "SECURITIES" not in staged.missing_tables
    with CachedIkarosConnection(cache_path=cache) as conn:
        selected = ikaros_queries.fetch_venue_stock_symbols(conn, venue="NC")
    assert selected.symbol.tolist() == ["NCA"]


def test_local_promotion_keeps_newconnect_eligibility_report(tmp_path, monkeypatch):
    from run import simulation_main as cli

    prepared = tmp_path / "prepared"
    data = prepared / "input" / "market_data"
    data.mkdir(parents=True)
    (data / "newconnect_auto.ohlcv.csv").write_text(
        "symbol,date,open,high,low,close,volume\nNCA,2026-12-04,1,1,1,1,5\n",
        encoding="utf-8",
    )
    (data / "newconnect_excluded.csv").write_text(
        "symbol,reason\nNCI,insufficient_history\n", encoding="utf-8"
    )
    (prepared / "input" / "newconnect_auto.yaml").write_text("days: 5\n", encoding="utf-8")
    target = tmp_path / "root" / "input"
    monkeypatch.setattr(cli, "INPUT_DIR", target)

    class Cache:
        def record_preparation(self, *, dataset, settings, yaml_name):
            assert dataset == "newconnect"

    cli._promote_prepared_files(
        work_root=prepared,
        generated_file="newconnect_auto.yaml",
        cache=Cache(),
        dataset="newconnect",
        settings={},
    )
    assert (target / "market_data" / "newconnect_excluded.csv").is_file()
    assert "NCI" in (target / "market_data" / "newconnect_excluded.csv").read_text()
