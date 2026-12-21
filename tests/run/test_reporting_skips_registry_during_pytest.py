"""Automated tests must not contaminate the master research experiment registry."""

import sys
from types import ModuleType

from run.reporting import _should_register_simulation, report_after_completion


def test_pytest_context_disables_registry_but_not_reporting(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_test"
    run_dir.mkdir()
    (run_dir / "daedalus.duckdb").touch()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/run/test_example.py::test_case (call)")

    registry = ModuleType("marketsim.database.run_registry")

    def forbidden(*args, **kwargs):
        raise AssertionError("Master registry must not be accessed by pytest simulation")

    registry.observe_stage = forbidden
    registry.repair_scenario_names = forbidden
    monkeypatch.setitem(sys.modules, registry.__name__, registry)

    risk_report = ModuleType("run.risk_report")
    received = []

    def generate_report(*, db_path, output_dir):
        received.append((db_path, output_dir))
        return []

    risk_report.generate_report = generate_report
    monkeypatch.setitem(sys.modules, risk_report.__name__, risk_report)

    assert not _should_register_simulation()
    assert report_after_completion(run_dir=run_dir) == []
    assert received == [(run_dir / "daedalus.duckdb", run_dir / "risk_report")]


def test_registry_enabled_for_normal_command(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert _should_register_simulation()


def test_benchmark_context_disables_registry(monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("DAEDALUS_BENCHMARK_WORKER", "1")
    assert not _should_register_simulation()
