"""Exact reuse of daily VaR scenarios and bounded cache behavior."""

from unittest.mock import patch

import numpy as np
import pytest

from marketsim.risk.eod_var import ScenarioRevaluationCache
from tests.risk.test_eod_var import agent, engine, market


def test_revaluations_are_shared_without_changing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = market("index", "WIG20", 4200.0)
    stock = market("stock", "AAA", 105.0)
    call = market(
        "option",
        "C",
        110.0,
        underlying=index,
        multiplier=10,
        strike=4200.0,
        expiration=2,
        option_side="CALL",
        option_type="European",
    )
    put = market(
        "option",
        "P",
        80.0,
        underlying=index,
        multiplier=10,
        strike=4250.0,
        expiration=7,
        option_side="PUT",
        option_type="European",
    )
    future = market("future", "F", 4200.0, underlying=index, multiplier=20, expiration=3)
    markets = {1: stock, 2: call, 3: put, 4: future}
    agents = [
        agent(markets, {1: -3, 2: 2, 3: -1}, {4: 2}),
        agent(markets, {3: 4, 2: -4, 1: 5}, {4: -1}),
        agent(),
    ]
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "legacy")
    legacy = engine()
    expected = [legacy.rows_for_agent(a, 0) for a in agents]
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "optimized")
    optimized = engine()
    with patch.object(optimized, "_scenario_change", wraps=optimized._scenario_change) as compute:
        assert optimized.rows_for_agent(agents[0], 0) == expected[0]
        calls = compute.call_count
        assert optimized.rows_for_agent(agents[1], 0) == expected[1]
        assert compute.call_count == calls
        assert optimized.rows_for_agent(agents[2], 0) == expected[2]
    # Reverse portfolio order; neither the cache nor its eviction can change the risk.
    reversed_engine = engine()
    reversed_engine._scenario_cache = ScenarioRevaluationCache(capacity_bytes=128)
    assert [reversed_engine.rows_for_agent(a, 0) for a in reversed(agents)] == expected[::-1]


def test_cache_is_bounded_and_read_only() -> None:
    cache = ScenarioRevaluationCache(capacity_bytes=32)
    a, b, c = np.ones(2), np.ones(2) * 2, np.ones(2) * 3
    cache.put(key=("a",), values=a)
    cache.put(key=("b",), values=b)
    assert cache.get(key=("a",)) is a
    assert not a.flags.writeable
    cache.put(key=("c",), values=c)
    assert cache.bytes == 32
    assert cache.get(key=("b",)) is None
    cache.put(key=("oversize",), values=np.ones(5))
    assert cache.get(key=("oversize",)) is None
    assert cache.bytes == 32


def test_invalid_mode_fails_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAEDALUS_EOD_MODE", "fastest")
    with pytest.raises(ValueError, match="DAEDALUS_EOD_MODE"):
        engine()
