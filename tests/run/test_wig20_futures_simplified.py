"""WIG20 futures use built-in conservative defaults, without extra YAML knobs."""

from input.config import load_config


def test_wig20_futures_noise_uses_shared_volume_fraction():
    agents = load_config("wig20.yaml")["agents"]
    for group in ("noise_tight", "noise_medium", "noise_wide"):
        config = agents[group]["config"]
        assert "future" in agents[group]["instrument_classes"]
        assert 0 < config["volume_fraction"] <= 1
        assert not any(key.startswith("future_") for key in config)


def test_arbitrageurs_have_executable_basis_entry_configuration():
    agents = load_config("wig20.yaml")["agents"]
    config = agents["arbitrageurs"]["config"]
    assert agents["arbitrageurs"]["number"] > 0
    assert config["exit_threshold"] < config["entry_threshold"] < 0.001
    assert config["order_quantity"] <= config["max_order_quantity"]
    assert config["validity_period"] >= 2
