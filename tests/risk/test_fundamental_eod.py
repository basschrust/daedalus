"""Fundamental regime is shared, cutoff-only, persisted, and reproducible."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import duckdb
import pandas as pd
import pytest

from marketsim.database.risk.fundamental_values import (
    load_fundamental_values,
    save_eod_fundamental_values,
)
from marketsim.risk.daily_calibration import (
    DailyCalibratedSimulator,
    _fundamental_state,
)
from marketsim.simulator.simulator import Simulator
from marketsim.utils.seed import derive_seed


def _simulator(monkeypatch, tmp_path, *, seed=67):
    dates = pd.date_range("2026-10-19", periods=12, freq="B")
    markets = {
        11: SimpleNamespace(
            asset_id=11,
            instrument_class="stock",
            short_name="PZU.WA",
            last_traded_price=112.0,
        ),
        12: SimpleNamespace(
            asset_id=12,
            instrument_class="stock",
            short_name="KGH.WA",
            last_traded_price=221.0,
        ),
    }
    frames = {
        "PZU.WA": pd.DataFrame(
            {"close": [100, 101, 100, 102, 103, 105, 104, 106, 107, 108, 109, 110]},
            index=dates,
        ),
        "KGH.WA": pd.DataFrame(
            {"close": [200, 201, 202, 200, 201, 204, 207, 205, 209, 211, 210, 213]},
            index=dates,
        ),
    }
    conn = duckdb.connect(":memory:")
    repository = SimpleNamespace(connection=conn)
    agents = {
        1: SimpleNamespace(),
        2: SimpleNamespace(),
    }

    def fake_init(self, **kwargs):
        self.seed = int(kwargs.get("seed", 67))
        self.repository = repository
        self.markets = markets
        self.agents = agents
        self.historical_ohlcv_by_symbol = frames
        self.simulation_dates = [date(2026, 11, 5), date(2026, 11, 6)]
        self.output_dir = tmp_path
        self.logger = MagicMock()

    monkeypatch.setattr(Simulator, "__init__", fake_init)
    simulator = DailyCalibratedSimulator(risk_var={"enabled": False}, seed=seed)
    return simulator, conn


def test_fundamental_regime_is_shared_and_reproducible(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    try:
        a, b = sim.agents.values()
        assert a.fundamental_return_regime is b.fundamental_return_regime
        assert a.fundamental_return_regime is sim.fundamental_return_regime
        assert a.fundamental_initial_prices == {"PZU.WA": 110.0, "KGH.WA": 213.0}
        p = sim.fundamental_return_regime.value(0, "PZU.WA", 110.0)
        assert p == pytest.approx(sim.fundamental_return_regime.value(0, "PZU.WA", 110.0))
    finally:
        conn.close()


def test_fundamental_uses_scenario_derived_seed(monkeypatch, tmp_path):
    first, first_conn = _simulator(monkeypatch, tmp_path, seed=67)
    try:
        expected = derive_seed(67, "fundamental_regime", "shared") % (2**31 - 1)
        assert first.fundamental_return_regime.seed == expected
        assert 0 <= expected < 2**31 - 1
        first_value = first.fundamental_return_regime.value(0, "PZU.WA", 110.0)
    finally:
        first_conn.close()

    repeat, repeat_conn = _simulator(monkeypatch, tmp_path, seed=67)
    try:
        assert repeat.fundamental_return_regime.seed == expected
        assert repeat.fundamental_return_regime.value(0, "PZU.WA", 110.0) == first_value
    finally:
        repeat_conn.close()

    different, different_conn = _simulator(monkeypatch, tmp_path, seed=68)
    try:
        assert different.fundamental_return_regime.seed != expected
        assert different.fundamental_return_regime.value(0, "PZU.WA", 110.0) != first_value
    finally:
        different_conn.close()


def test_eod_writes_hidden_values_without_recalibration(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    monkeypatch.setattr(Simulator, "calculate_eod_risk", lambda self, *, day: None)
    try:
        original = sim.fundamental_calibration_id
        sim.calculate_eod_risk(day=0)
        sim.calculate_eod_risk(day=1)
        assert sim.fundamental_calibration_id == original
        records = load_fundamental_values(repository=sim.repository)
        assert len(records) == 4
        assert {(r["day"], r["symbol"]) for r in records} == {
            (0, "PZU.WA"),
            (0, "KGH.WA"),
            (1, "PZU.WA"),
            (1, "KGH.WA"),
        }
        assert {r["seed"] for r in records} == {sim.fundamental_return_regime.seed}
        pzu = next(r for r in records if r["day"] == 0 and r["symbol"] == "PZU.WA")
        assert pzu["market_close"] == pytest.approx(112.0)
        assert pzu["fundamental_price"] == pytest.approx(
            sim.fundamental_return_regime.value(0, "PZU.WA", 110.0)
        )
        assert pzu["gap_pct"] == pytest.approx(
            100 * (pzu["market_close"] / pzu["fundamental_price"] - 1)
        )
        rows = [r for r in records if r["day"] == 0]
        save_eod_fundamental_values(repository=sim.repository, rows=rows)
        assert len(load_fundamental_values(repository=sim.repository)) == 4
    finally:
        conn.close()


def test_conflicting_eod_value_is_rejected(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    monkeypatch.setattr(Simulator, "calculate_eod_risk", lambda self, *, day: None)
    try:
        sim.calculate_eod_risk(day=0)
        original = [r for r in load_fundamental_values(repository=sim.repository)]
        updated = [dict(row) for row in original]
        updated[0]["market_close"] *= 1.1
        updated[0]["gap_pct"] = 100 * (
            updated[0]["market_close"] / updated[0]["fundamental_price"] - 1
        )
        with pytest.raises(ValueError, match="Conflicting fundamental EOD"):
            save_eod_fundamental_values(repository=sim.repository, rows=updated)
    finally:
        conn.close()


def test_completion_creates_price_discovery_charts(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    monkeypatch.setattr(Simulator, "calculate_eod_risk", lambda self, *, day: None)
    monkeypatch.setattr(Simulator, "end_sim", lambda self: None)
    try:
        sim.calculate_eod_risk(day=0)
        sim.calculate_eod_risk(day=1)
        sim.end_sim()
        paths = list((tmp_path / "fundamental_values").glob("fundamental_*.png"))
        assert len(paths) == 2
        assert all(path.stat().st_size > 1000 for path in paths)
    finally:
        conn.close()


def test_fundamental_uses_existing_risk_calibration_without_database_reads(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    try:
        periods = {
            symbol: {timestamp.date(): float(price) for timestamp, price in frame["close"].items()}
            for symbol, frame in sim.historical_ohlcv_by_symbol.items()
        }
        calibration = SimpleNamespace(
            series=periods,
            lookback_sessions=10,
            latest_calibration_id="SIM-HISTORICAL",
        )
        model, initial, markets, calibration_id = _fundamental_state(sim, calibration)
        assert calibration_id == "SIM-HISTORICAL"
        assert model.symbols == ("KGH.WA", "PZU.WA")
        assert model.seed == sim.fundamental_return_regime.seed
        assert initial == {"KGH.WA": 213.0, "PZU.WA": 110.0}
        assert len(markets) == 2
    finally:
        conn.close()


def test_future_historical_rows_do_not_enter_fundamental_calibration(monkeypatch, tmp_path):
    sim, conn = _simulator(monkeypatch, tmp_path)
    try:
        sim.historical_ohlcv_by_symbol["PZU.WA"].loc[pd.Timestamp("2026-11-06")] = 9999
        with pytest.raises(ValueError, match="overlaps simulation"):
            _fundamental_state(sim, None)
    finally:
        conn.close()
