"""Optional performance reporting must preserve existing risk-report contracts."""

from pathlib import Path

import pytest

from run import risk_report


def test_performance_skips_missing_mock_database(tmp_path, monkeypatch):
    """Existing risk-report tests can replace SQL loaders without making a DB."""

    def unexpected_export(*, db_path: Path, output_dir: Path):
        pytest.fail("Mock-only reports must not open the performance database")

    monkeypatch.setattr(risk_report, "write_performance_report", unexpected_export)
    results = risk_report._performance_report_if_available(
        db_path=tmp_path / "unused.duckdb", output_dir=tmp_path / "risk_report"
    )
    assert results == []
    assert not (tmp_path / "risk_report").exists()


def test_performance_skips_empty_mode_test_database(tmp_path, monkeypatch):
    """Risk-mode unit tests use zero-byte placeholders for their DB paths."""
    db_path = tmp_path / "daedalus.duckdb"
    db_path.touch()

    def unexpected_export(*, db_path: Path, output_dir: Path):
        pytest.fail("Empty test placeholder must not be opened")

    monkeypatch.setattr(risk_report, "write_performance_report", unexpected_export)
    assert (
        risk_report._performance_report_if_available(
            db_path=db_path, output_dir=tmp_path / "risk_report"
        )
        == []
    )


def test_performance_runs_on_nonempty_database(tmp_path, monkeypatch):
    db_path = tmp_path / "daedalus.duckdb"
    db_path.write_bytes(b"mock database contents")
    expected = tmp_path / "risk_report" / "performance_vs_wig20.png"
    seen = []

    def record_export(*, db_path: Path, output_dir: Path):
        seen.append((db_path, output_dir))
        return [expected]

    monkeypatch.setattr(risk_report, "write_performance_report", record_export)
    assert risk_report._performance_report_if_available(
        db_path=db_path, output_dir=expected.parent
    ) == [expected]
    assert seen == [(db_path, expected.parent)]


def test_performance_does_not_hide_real_database_errors(tmp_path, monkeypatch):
    db_path = tmp_path / "daedalus.duckdb"
    db_path.write_bytes(b"mock database contents")

    def failing_export(*, db_path: Path, output_dir: Path):
        raise ValueError("Invalid EOD performance rows")

    monkeypatch.setattr(risk_report, "write_performance_report", failing_export)
    with pytest.raises(ValueError, match="Invalid EOD performance rows"):
        risk_report._performance_report_if_available(
            db_path=db_path, output_dir=tmp_path / "risk_report"
        )
