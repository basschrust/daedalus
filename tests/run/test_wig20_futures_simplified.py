"""WIG20 futures use built-in conservative defaults, without extra YAML knobs."""

from pathlib import Path

import yaml

PROFILE = Path(__file__).resolve().parents[2] / "input/templates/agents/wig20_agents.yaml"


def test_wig20_futures_noise_uses_shared_volume_fraction():
    agents = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    for group in ("noise_tight", "noise_medium", "noise_wide"):
        config = agents[group]["config"]
        assert "future" in agents[group]["instrument_classes"]
        assert 0 < config["volume_fraction"] <= 1
        assert not any(key.startswith("future_") for key in config)


def test_arbitrageurs_have_executable_basis_entry_configuration():
    agents = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    config = agents["arbitrageurs"]["config"]
    assert agents["arbitrageurs"]["number"] > 0
    assert config["exit_threshold"] < config["entry_threshold"] < 0.001
    assert config["order_quantity"] <= config["max_order_quantity"]
    assert config["validity_period"] >= 2
