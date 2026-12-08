"""CLI scenario provenance must refer to the selected source file."""

import sys

from run.reporting import _source_scenario_from_command_line


def test_source_yaml(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py", "custom.yaml"])
    assert _source_scenario_from_command_line() == "custom.yaml"


def test_dataset_yaml(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py", "--dataset", "wig20"])
    assert _source_scenario_from_command_line() == "wig20_auto.yaml"


def test_resume_does_not_override_source(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py", "--continue", "run_0001"])
    assert _source_scenario_from_command_line() is None


def test_default_yaml(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run/simulation_main.py"])
    assert _source_scenario_from_command_line() == "market_structure.yaml"
