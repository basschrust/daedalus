"""Cache-first preparation must not open Ikaros when history is current."""

from pathlib import Path

import pytest

from run import simulation_main


def _prepare(monkeypatch, *, fresh: bool, source: str = "duckdb", refresh: bool = False):
    seen = []

    class Cache:
        db_path = Path("unused_market_cache.duckdb")

        def __init__(self, *, root):
            pass

        def use_if_fresh(self, *, dataset, settings, yaml_name):
            seen.append(("cache", dataset, yaml_name))
            return fresh

    monkeypatch.setattr(simulation_main, "PreparedDatasetCache", Cache)
    monkeypatch.setattr(
        simulation_main, "load_config", lambda filename: {"market_realism": {"enabled": True}}
    )

    def stage(**kwargs):
        seen.append(("ikaros", kwargs["source_path"]))
        raise RuntimeError("IKAROS_REACHED")

    def connect():
        seen.append(("snowflake",))
        raise RuntimeError("SNOWFLAKE_REACHED")

    monkeypatch.setattr(simulation_main, "stage_local_ikaros", stage)
    monkeypatch.setattr(simulation_main, "connect", connect)
    if fresh and not refresh:
        assert simulation_main.prepare_dataset("wig20", source=source) == (
            "wig20_auto.yaml",
            True,
        )
        assert seen == [("cache", "wig20", "wig20_auto.yaml")]
    else:
        with pytest.raises(RuntimeError, match="IKAROS_REACHED|SNOWFLAKE_REACHED"):
            simulation_main.prepare_dataset("wig20", source=source, refresh_data=refresh)
        if source == "duckdb":
            assert (
                "ikaros",
                simulation_main.INPUT_DIR / "market_data" / "ikaros.duckdb",
            ) in seen
        else:
            assert ("snowflake",) in seen
    return seen


def test_fresh_duckdb_dataset_skips_ikaros(monkeypatch):
    _prepare(monkeypatch, fresh=True)


def test_fresh_newconnect_dataset_skips_ikaros(monkeypatch):
    seen = []

    class Cache:
        def __init__(self, *, root):
            pass

        def use_if_fresh(self, *, dataset, settings, yaml_name):
            seen.append(dataset)
            return True

    monkeypatch.setattr(simulation_main, "PreparedDatasetCache", Cache)
    monkeypatch.setattr(simulation_main, "load_config", lambda filename: {})
    monkeypatch.setattr(
        simulation_main,
        "stage_local_ikaros",
        lambda **kw: pytest.fail("Ikaros opened for a fresh NewConnect cache"),
    )
    assert simulation_main.prepare_dataset("newconnect") == ("newconnect_auto.yaml", True)
    assert seen == ["newconnect"]


def test_stale_duckdb_dataset_stages_ikaros(monkeypatch):
    _prepare(monkeypatch, fresh=False)


def test_fresh_snowflake_dataset_skips_external_connection(monkeypatch):
    _prepare(monkeypatch, fresh=True, source="snowflake")


def test_explicit_snowflake_refresh_bypasses_cache(monkeypatch):
    seen = _prepare(monkeypatch, fresh=True, source="snowflake", refresh=True)
    assert not any(entry[0] == "cache" for entry in seen)
