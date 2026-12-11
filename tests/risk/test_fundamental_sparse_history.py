"""Sparse NC observations must not prevent a shared fundamental calibration."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from marketsim.risk.daily_calibration import _fundamental_state
from marketsim.utils.seed import derive_seed


def _simulator(histories, *, seed: int = 67):
    stocks = {
        index: SimpleNamespace(instrument_class="stock", symbol=symbol)
        for index, symbol in enumerate(histories, start=1)
    }
    frames = {
        symbol: pd.DataFrame({"close": list(values.values())}, index=pd.to_datetime(list(values)))
        for symbol, values in histories.items()
    }
    return SimpleNamespace(
        seed=seed,
        markets=stocks,
        historical_ohlcv_by_symbol=frames,
        simulation_dates=[date(2026, 12, 7)],
    )


def test_sparse_stocks_are_marked_to_last_observed_close():
    sim = _simulator(
        {
            "NCA": {"2026-11-30": 10.0, "2026-12-02": 11.0, "2026-12-04": 12.0},
            "NCB": {"2026-12-01": 20.0, "2026-12-03": 22.0},
            "NCC": {"2026-12-01": 30.0, "2026-12-02": 31.0, "2026-12-04": 33.0},
        }
    )
    regime, initial, markets, calibration_id = _fundamental_state(sim, None)
    assert set(markets) == {"NCA", "NCB", "NCC"}
    assert initial == {"NCA": 12.0, "NCB": 22.0, "NCC": 33.0}
    assert regime.symbols == ("NCA", "NCB", "NCC")
    assert calibration_id.startswith("FUND-20261204-")
    assert np.isfinite(regime.covariance).all()
    assert regime.seed == derive_seed(sim.seed, "fundamental_regime", "shared") % (2**31 - 1)
    # Original observations must remain sparse: no synthetic Ikaros prices.
    assert len(sim.historical_ohlcv_by_symbol["NCB"]) == 2


def test_aligned_stocks_preserve_existing_fundamental_calibration():
    sim = _simulator(
        {
            "AAA": {"2026-12-01": 10.0, "2026-12-02": 11.0, "2026-12-03": 12.0},
            "BBB": {"2026-12-01": 20.0, "2026-12-02": 22.0, "2026-12-03": 21.0},
        }
    )
    regime, initial, _, _ = _fundamental_state(sim, None)
    expected = np.cov(
        np.diff(np.log(np.array([[10.0, 20.0], [11.0, 22.0], [12.0, 21.0]])), axis=0),
        rowvar=False,
        ddof=1,
    )
    np.testing.assert_allclose(regime.covariance, expected, rtol=1e-10, atol=1e-12)
    assert initial == {"AAA": 12.0, "BBB": 21.0}


def test_missing_three_common_valuation_dates_is_still_rejected():
    sim = _simulator(
        {
            "AAA": {"2026-12-01": 10.0, "2026-12-02": 11.0, "2026-12-03": 12.0},
            "BBB": {"2026-12-03": 20.0},
        }
    )
    with pytest.raises(ValueError, match="at least three historical valuation sessions"):
        _fundamental_state(sim, None)


def test_sparse_fundamental_seed_changes_with_scenario_seed():
    history = {
        "AAA": {"2026-12-01": 10.0, "2026-12-02": 11.0, "2026-12-03": 12.0},
        "BBB": {"2026-12-01": 20.0, "2026-12-02": 22.0, "2026-12-03": 21.0},
    }
    first, *_ = _fundamental_state(_simulator(history, seed=67), None)
    same, *_ = _fundamental_state(_simulator(history, seed=67), None)
    different, *_ = _fundamental_state(_simulator(history, seed=68), None)
    assert first.seed == same.seed
    assert first.seed != different.seed
