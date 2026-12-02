"""The simulation entry point must not implement an independent Greeks reporter."""

from pathlib import Path
from unittest.mock import Mock

from run import reporting, simulation_main as cli


def test_missing_local_db_does_not_create_generic_report(tmp_path: Path, capsys):
    assert reporting.report_after_completion(run_dir=tmp_path) == []
    assert not (tmp_path / "risk_report").exists()
    assert "no local simulation DuckDB" in capsys.readouterr().out


def test_completed_run_uses_the_same_offline_report_generator(tmp_path: Path, monkeypatch):
    (tmp_path / "daedalus.duckdb").touch()
    observed = {}

    def generate_report(*, db_path, output_dir):
        observed.update(db_path=db_path, output_dir=output_dir)
        return [output_dir / "greeks_wig20.png"]

    monkeypatch.setattr("run.risk_report.generate_report", generate_report)
    results = reporting.report_after_completion(run_dir=tmp_path)
    assert results == [tmp_path / "risk_report" / "greeks_wig20.png"]
    assert observed == {
        "db_path": tmp_path / "daedalus.duckdb",
        "output_dir": tmp_path / "risk_report",
    }


def test_report_failure_does_not_invalidate_finished_simulation(
    tmp_path: Path, monkeypatch, capsys
):
    (tmp_path / "daedalus.duckdb").touch()

    def fails(**_):
        raise ValueError("bad figure")

    monkeypatch.setattr("run.risk_report.generate_report", fails)
    assert reporting.report_after_completion(run_dir=tmp_path) == []
    log = capsys.readouterr().out
    assert "Simulation completed" in log
    assert "bad figure" in log
    assert "python -m run.risk_report --run-dir" in log


def _mock_simulation(monkeypatch, tmp_path: Path, *, completed: bool) -> tuple[Mock, list]:
    settings = {"markets": {"wig20": {"instrument_class": "index"}}, "days": 2, "sim_time": 5}
    monkeypatch.setattr(cli, "load_config", lambda *a: settings)
    monkeypatch.setattr(cli, "ensure_historical_input", lambda **kw: False)
    monkeypatch.setattr(cli, "load_historical_prices", lambda **kw: {})
    monkeypatch.setattr(cli, "load_simulation_dates", lambda *_: None)
    monkeypatch.setattr(cli, "create_run_directory", lambda: tmp_path)
    monkeypatch.setattr(cli, "sync_greeks_calibration", lambda *_: None)
    simulator = Mock()
    simulator.markets = {}
    simulator.repository = Mock()
    monkeypatch.setattr(cli, "DailyCalibratedSimulator", lambda **_: simulator)
    monkeypatch.setattr(cli, "validate_checkpoint_serializable", lambda **_: None)
    monkeypatch.setattr(cli, "prepare_run_inputs", lambda **_: None)
    monkeypatch.setattr(cli, "run_days", lambda **_: completed)
    seen = []

    def after(*, run_dir):
        assert simulator.repository.close.call_count == 1, "Report must follow DB close"
        seen.append(run_dir)
        return []

    monkeypatch.setattr(cli, "report_after_completion", after)
    return simulator, seen


def test_full_simulation_reports_only_after_database_close(tmp_path, monkeypatch):
    simulator, calls = _mock_simulation(monkeypatch, tmp_path, completed=True)
    cli.run_simulation("wig20_auto.yaml")
    simulator.run.assert_called_once()
    assert calls == [tmp_path]


def test_paused_checkpoint_does_not_report(tmp_path, monkeypatch):
    simulator, calls = _mock_simulation(monkeypatch, tmp_path, completed=False)
    cli.run_simulation("wig20_auto.yaml", stop_after_day=1)
    simulator.repository.close.assert_called_once()
    assert calls == []


def test_resume_only_reports_on_completed_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda *args: None)
    events = []
    monkeypatch.setattr(cli, "report_after_completion", lambda *, run_dir: events.append(run_dir))
    monkeypatch.setattr(cli, "resume_run", lambda **kwargs: False)
    cli.main(["--continue", str(tmp_path)])
    assert events == []
    monkeypatch.setattr(cli, "resume_run", lambda **kwargs: True)
    cli.main(["--continue", str(tmp_path)])
    assert events == [tmp_path.resolve()]


def test_old_partial_greeks_plotter_removed():
    assert not hasattr(cli, "plot_wig20_greeks_after_run")
