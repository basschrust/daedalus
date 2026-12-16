"""Reusable WIG20 agents and optional include overrides preserve resolved settings."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from input import config as scenario_config

AGENT_NAMES = (
    "relative_momentum",
    "arbitrageurs",
    "noise_tight",
    "noise_medium",
    "noise_wide",
    "market_makers",
    "option_market_makers",
    "momentum_fast",
    "momentum_slow",
    "hbl",
    "regime_traders",
)


def test_wig20_loads_one_template_per_group():
    cfg = scenario_config.load_config("wig20.yaml")
    # Experimental groups may be appended, but must not renumber the baseline.
    assert tuple(cfg["agents"])[: len(AGENT_NAMES)] == AGENT_NAMES
    directory = scenario_config.INPUT_DIR / "templates" / "agents"
    for group_name in AGENT_NAMES:
        group = cfg["agents"][group_name]
        assert (directory / f"{group_name}.yaml").is_file()
        assert isinstance(group["agent_class"], str)
    # The reusable template is enabled by default; the agent index disables it.
    template = yaml.safe_load((directory / "regime_traders.yaml").read_text(encoding="utf-8"))
    assert template["number"] == 1
    assert cfg["agents"]["regime_traders"]["number"] == 0
    assert cfg["agents"]["option_market_makers"]["config"]["option_quote_untraded"]


@pytest.mark.parametrize("enabled", [False, True])
def test_append_control_preserves_baseline_groups(tmp_path: Path, monkeypatch, enabled):
    directory = tmp_path / "input"
    templates = directory / "templates" / "agents"
    templates.mkdir(parents=True)
    (templates / "noise.yaml").write_text("agent_class: NoiseAgent\nnumber: 2\n", encoding="utf-8")
    (templates / "makers.yaml").write_text("agent_class: MMZOHAgent\nnumber: 1\n", encoding="utf-8")
    (templates / "wig20_agents.yaml").write_text(
        "noise: !include noise.yaml\nmakers: !include makers.yaml\n", encoding="utf-8"
    )
    control = {"agent_class": "PassiveAgent", "number": 1, "markets": "ALL"}
    (templates / "passive_control.yaml").write_text(yaml.safe_dump(control), encoding="utf-8")
    base = "agents: !include templates/agents/wig20_agents.yaml\n"
    (directory / "baseline.yaml").write_text(base, encoding="utf-8")
    override = "  passive_control: !include templates/agents/passive_control.yaml\n"
    if not enabled:
        override = "  #" + override.lstrip()
    (directory / "experiment.yaml").write_text(
        "agents: !include\n  path: templates/agents/wig20_agents.yaml\n" + override,
        encoding="utf-8",
    )
    monkeypatch.setattr(scenario_config, "INPUT_DIR", directory)
    baseline = scenario_config.load_config("baseline.yaml")["agents"]
    experiment = scenario_config.load_config("experiment.yaml")["agents"]
    assert tuple(baseline) == ("noise", "makers")
    expected = {**baseline, "passive_control": control} if enabled else baseline
    assert tuple(experiment) == tuple(expected)
    assert experiment == expected
    assert scenario_config.load_config("baseline.yaml")["agents"] == baseline


def test_overrides_only_requested_fields(tmp_path: Path, monkeypatch):
    directory = tmp_path / "input"
    directory.mkdir()
    template = directory / "agent.yaml"
    template.write_text(
        "agent_class: NoiseAgent\nnumber: 9\nconfig:\n"
        "  lam: 0.45\n  initial_cash: {PLN: 30000000, EUR: 0}\n",
        encoding="utf-8",
    )
    scenario = directory / "test.yaml"
    scenario.write_text(
        "agents:\n"
        "  noise_tight: !include\n"
        "    path: agent.yaml\n"
        "    number: 12\n"
        "    config:\n"
        "      lam: 0.6\n"
        "      initial_cash: {PLN: 35000000}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(scenario_config, "INPUT_DIR", directory)
    resolved = scenario_config.load_config("test.yaml")["agents"]["noise_tight"]
    assert resolved == {
        "agent_class": "NoiseAgent",
        "number": 12,
        "config": {"lam": 0.6, "initial_cash": {"PLN": 35000000, "EUR": 0}},
    }
    assert yaml.safe_load(template.read_text())["config"]["lam"] == 0.45


def test_scalar_includes_still_work(tmp_path: Path, monkeypatch):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / "agent.yaml").write_text("agent_class: HBLAgent\nnumber: 2\n")
    (directory / "test.yaml").write_text("agents:\n  hbl: !include agent.yaml\n")
    monkeypatch.setattr(scenario_config, "INPUT_DIR", directory)
    assert scenario_config.load_config("test.yaml")["agents"]["hbl"]["number"] == 2


@pytest.mark.parametrize(
    "spec, message",
    [
        ("{path: agent.yaml, overrides: [1, 2]}", "overrides must be a mapping"),
        ("{path: agent.yaml, number: 2, overrides: {number: 3}}", "cannot mix"),
        ("{overrides: {number: 3}}", "path must be"),
        ("{path: ../../outside.yaml}", "must be inside input"),
    ],
)
def test_invalid_overrides_are_rejected(tmp_path: Path, monkeypatch, spec: str, message: str):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / "agent.yaml").write_text("agent_class: HBLAgent\nnumber: 2\n")
    (directory / "test.yaml").write_text(f"agents:\n  hbl: !include {spec}\n")
    monkeypatch.setattr(scenario_config, "INPUT_DIR", directory)
    with pytest.raises(scenario_config.ScenarioConfigurationError, match=message):
        scenario_config.load_config("test.yaml")
