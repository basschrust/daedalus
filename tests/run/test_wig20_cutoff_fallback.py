"""Local WIG20 preparation falls back only to a validated complete cutoff."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from marketsim.database.ikaros.complete_cutoff import CappedIkarosConnection
from run import simulation_main


class FakeConnection:
    def __init__(self, *, cache_path: Path) -> None:
        self.cache_path = cache_path

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def _setup(monkeypatch, tmp_path, *, issues):
    settings = {
        "futures_count": 3,
        "lookback_sessions": 252,
        "non_trading_dates": [],
        "market_realism": {"enabled": True},
    }
    # These tests exercise the local-Ikaros fallback path, not cache reuse.
    # Make the cache miss explicit after cache-first initialization was added.
    cache = SimpleNamespace(
        db_path=tmp_path / "market_cache.duckdb",
        use_if_fresh=lambda **_kwargs: False,
    )
    monkeypatch.setattr(simulation_main, "ROOT", tmp_path)
    monkeypatch.setattr(simulation_main, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(simulation_main, "load_config", lambda name: settings)
    monkeypatch.setattr(
        simulation_main,
        "DATASETS",
        {"wig20": ("wig20.yaml", "wig20_auto.yaml", None)},
    )
    monkeypatch.setattr(simulation_main, "PreparedDatasetCache", lambda *, root: cache)
    monkeypatch.setattr(
        simulation_main,
        "stage_local_ikaros",
        lambda **kw: SimpleNamespace(table_rows={"PRICES": 100}),
    )
    monkeypatch.setattr(
        simulation_main,
        "validate_wig20_snapshot",
        lambda **kw: (date(2026, 11, 27), issues),
    )
    monkeypatch.setattr(simulation_main, "CachedIkarosConnection", FakeConnection)
    monkeypatch.setattr(simulation_main, "_promote_prepared_files", lambda **kw: None)
    monkeypatch.setattr(
        simulation_main,
        "load_simulation_dates",
        lambda conf: [date.fromisoformat(conf["start_date"])],
    )
    return settings


def test_futures_lag_prepares_26_and_warns_27(monkeypatch, tmp_path, capsys):
    _setup(
        monkeypatch,
        tmp_path,
        issues=["FW20Z26: last derivative close 2026-11-26 (target 2026-11-27)"],
    )
    observed = {}

    def prepare(conn, settings, root):
        observed["conn"] = conn
        return None, date(2026, 11, 26), 4000.0

    simulation_main.DATASETS["wig20"] = ("wig20.yaml", "wig20_auto.yaml", prepare)
    monkeypatch.setattr(
        simulation_main,
        "latest_complete_wig20_cutoff",
        lambda **kw: (date(2026, 11, 26), ["27 Nov futures unavailable"]),
    )
    result = simulation_main.prepare_dataset("wig20", source="duckdb")
    assert result == ("wig20_auto.yaml", True)
    assert isinstance(observed["conn"], CappedIkarosConnection)
    assert observed["conn"].cutoff == date(2026, 11, 26)
    output = capsys.readouterr().out
    assert "WARNING:" in output
    assert "cutoff 2026-11-26" in output
    assert "first simulation session 2026-11-27" in output


def test_missing_contract_metadata_is_not_downgraded(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        issues=["DERIVATIVE_CONTRACTS missing columns: ['MULTIPLIER']"],
    )
    monkeypatch.setattr(
        simulation_main,
        "latest_complete_wig20_cutoff",
        lambda **kw: pytest.fail("must not bypass missing metadata"),
    )
    with pytest.raises(RuntimeError, match="DERIVATIVE_CONTRACTS missing columns"):
        simulation_main.prepare_dataset("wig20", source="duckdb")


def test_complete_current_date_keeps_normal_connection(monkeypatch, tmp_path, capsys):
    _setup(monkeypatch, tmp_path, issues=[])

    def prepare(conn, settings, root):
        assert isinstance(conn, FakeConnection)
        return None, date(2026, 11, 27), 4000.0

    simulation_main.DATASETS["wig20"] = ("wig20.yaml", "wig20_auto.yaml", prepare)
    monkeypatch.setattr(
        simulation_main,
        "latest_complete_wig20_cutoff",
        lambda **kw: pytest.fail("must not downgrade complete snapshot"),
    )
    assert simulation_main.prepare_dataset("wig20", source="duckdb") == ("wig20_auto.yaml", True)
    assert "WARNING" not in capsys.readouterr().out
