"""CLI scenario provenance must refer to the selected source file."""

import sys

import pytest

from run.reporting import _source_scenario_from_command_line


@pytest.fixture(params=["run/simulation_main.py", "run/simulation_main/__main__.py", "-m"])
def cli_entry(request, monkeypatch) -> str:
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "run.simulation_main"])
    return request.param


def test_source_yaml(monkeypatch, cli_entry):
    monkeypatch.setattr(sys, "argv", [cli_entry, "custom.yaml"])
    assert _source_scenario_from_command_line() == "custom.yaml"


def test_dataset_yaml(monkeypatch, cli_entry):
    monkeypatch.setattr(sys, "argv", [cli_entry, "--dataset", "wig20"])
    assert _source_scenario_from_command_line() == "wig20_auto.yaml"


def test_resume_does_not_override_source(monkeypatch, cli_entry):
    monkeypatch.setattr(sys, "argv", [cli_entry, "--continue", "run_0001"])
    assert _source_scenario_from_command_line() is None


def test_default_yaml(monkeypatch, cli_entry):
    monkeypatch.setattr(sys, "argv", [cli_entry])
    assert _source_scenario_from_command_line() == "market_structure.yaml"


def test_other_module_is_not_simulation(monkeypatch) -> None:
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "run.benchmark_workers"])
    monkeypatch.setattr(sys, "argv", ["-m", "--dataset", "wig20"])
    assert _source_scenario_from_command_line() is None
