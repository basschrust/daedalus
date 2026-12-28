"""Profiling must not change test selection or conceal pytest failures."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.profile_tests import TimingReport, main

XML = """<testsuites><testsuite tests="4" failures="1" errors="0" skipped="1" time="10">
<testcase classname="a" name="fast" time="1"/>
<testcase classname="b" name="slow" time="6"><failure/></testcase>
<testcase classname="a" name="skipped" time="0"><skipped/></testcase>
<testcase classname="b" name="middle" time="2"/>
</testsuite></testsuites>"""


def test_analyze_existing_xml_without_running_pytest(tmp_path: Path) -> None:
    xml = tmp_path / "input.xml"
    xml.write_text(XML, encoding="utf-8")
    output = tmp_path / "report"
    with patch("tools.profile_tests.subprocess.run") as runner:
        assert main(["--from-xml", str(xml), "--output-dir", str(output), "--top", "2"]) == 0
    runner.assert_not_called()
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert report["testcase_records"] == 4
    assert report["junit_suite_seconds"] == 10
    assert report["measured_testcase_seconds"] == 9
    assert report["failure"] == 1
    assert report["skipped"] == 1
    assert report["top_pct_of_measured"] == pytest.approx(800 / 9)
    with (output / "module_timings.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(row["module"], float(row["seconds"])) for row in rows] == [("b", 8.0), ("a", 1.0)]
    with (output / "test_timings.csv").open(newline="", encoding="utf-8") as file:
        assert [row["test"] for row in csv.DictReader(file)] == [
            "slow",
            "middle",
            "fast",
            "skipped",
        ]
    assert (output / "pytest_timings.xml").read_text(encoding="utf-8") == XML
    with pytest.raises(FileExistsError):
        main(["--from-xml", str(xml), "--output-dir", str(output)])


def test_full_suite_profile_preserves_exit_code(tmp_path: Path) -> None:
    output = tmp_path / "run"

    def run(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess:
        assert command[1:4] == ["-m", "pytest", "tests"]
        assert "junit_duration_report=total" in command
        assert check is False
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        (output / "pytest_timings.xml").write_text(XML, encoding="utf-8")
        return subprocess.CompletedProcess(command, 1)

    with patch("tools.profile_tests.subprocess.run", side_effect=run):
        assert main(["--output-dir", str(output)]) == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["pytest_exit_code"] == 1
    assert summary["duration_mode"] == "total"
    assert summary["test_workers"] == 1
    assert summary["scheduler"] == "serial"
    assert summary["test_runtime_defaults"]["DAEDALUS_PROFILE_NATIVE"] == "false"
    assert summary["test_runtime_defaults"]["DAEDALUS_AGENT_WORKERS"] == "1"


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_invalid_duration_is_rejected(tmp_path: Path, value: str) -> None:
    xml = tmp_path / "bad.xml"
    xml.write_text(XML.replace('time="6"', f'time="{value}"'), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid test duration"):
        TimingReport.read(path=xml)


def test_no_report_does_not_hide_pytest_error(tmp_path: Path) -> None:
    with patch(
        "tools.profile_tests.subprocess.run",
        return_value=subprocess.CompletedProcess([], 4),
    ):
        assert main(["--output-dir", str(tmp_path / "run")]) == 4


def test_parallel_profile_records_worker_count_and_preserves_exit_code(tmp_path: Path) -> None:
    output = tmp_path / "parallel"

    def run(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess:
        assert command[command.index("-n") + 1] == "4"
        assert command[command.index("--dist") + 1] == "loadfile"
        assert env["OMP_NUM_THREADS"] == "1"
        (output / "pytest_timings.xml").write_text(XML, encoding="utf-8")
        return subprocess.CompletedProcess(command, 1)

    with patch("tools.profile_tests.subprocess.run", side_effect=run):
        assert main(["--workers", "4", "--output-dir", str(output)]) == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_workers"] == 4
    assert summary["scheduler"] == "loadfile"
    assert summary["testcase_records"] == 4
    assert summary["pytest_exit_code"] == 1
