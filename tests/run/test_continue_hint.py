"""Final-summary command hints for resumable simulations."""

from pathlib import Path
from unittest.mock import Mock

from run import simulation_main as cli


def test_extension_command_includes_resolved_run_directory(tmp_path: Path, capsys):
    cli._print_extension_hint(run_dir=tmp_path / "run with spaces")
    output = capsys.readouterr().out
    assert "another 10 trading sessions" in output
    assert (
        "python -m run.simulation_main --continue "
        f'"{(tmp_path / "run with spaces").resolve()}" --extend-days 10'
    ) in output


def test_completed_extension_prints_next_extension_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    target = tmp_path / "extensions" / "through_day_0050"
    reporter = Mock(return_value=[])
    monkeypatch.setattr(cli, "extend_run", lambda **kw: target)
    monkeypatch.setattr(cli, "report_after_completion", reporter)
    cli.main(["--continue", str(tmp_path), "--extend-days", "10"])
    reporter.assert_called_once_with(run_dir=target)
    assert f'--continue "{target.resolve()}" --extend-days 10' in capsys.readouterr().out


def test_resumed_completion_prints_command_but_pause_does_not(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(cli, "latest_stage_dir", lambda *, run_dir: tmp_path)
    reporter = Mock(return_value=[])
    monkeypatch.setattr(cli, "report_after_completion", reporter)
    monkeypatch.setattr(cli, "resume_run", lambda **kw: False)
    cli.main(["--continue", str(tmp_path)])
    assert "--extend-days" not in capsys.readouterr().out
    reporter.assert_not_called()
    monkeypatch.setattr(cli, "resume_run", lambda **kw: True)
    cli.main(["--continue", str(tmp_path)])
    assert f'--continue "{tmp_path.resolve()}" --extend-days 10' in capsys.readouterr().out
    reporter.assert_called_once_with(run_dir=tmp_path)


def test_report_only_does_not_offer_extension_for_snapshot(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(cli, "report_from_checkpoint", lambda **kw: tmp_path / "report_snapshot")
    monkeypatch.setattr(cli, "report_after_completion", lambda **kw: [])
    cli.main(["--continue", str(tmp_path), "--report-only"])
    assert "--extend-days" not in capsys.readouterr().out
