"""WIG20 futures liquidity is supplied by its existing agent groups.

Read the current scenario via the supported loader rather than a retired,
monolithic input/gpw_50d.yaml profile.
"""

from input.config import load_config


def _agents():
    return load_config("wig20.yaml")["agents"]


def test_no_dedicated_futures_liquidity_group():
    assert "futures_liquidity" not in _agents()


def test_existing_noise_groups_participate_in_futures():
    agents = _agents()
    for name in ("noise_tight", "noise_medium", "noise_wide"):
        group = agents[name]
        assert group["agent_class"] == "NoiseAgent"
        assert {"stock", "future"} <= set(group["instrument_classes"])
        assert group["number"] > 0
        assert 0 < group["config"]["volume_fraction"] <= 1


def test_market_makers_provide_futures_liquidity():
    group = _agents()["market_makers"]
    assert group["agent_class"] == "MMZOHAgent"
    assert "future" in group["instrument_classes"]
    assert group["number"] >= 2
    assert 0 < group["config"]["volume_fraction"] <= 1
