"""Importing Daedalus logging must not silence ordinary Python CLI commands."""

from __future__ import annotations

import subprocess
import sys


def test_import_does_not_replace_stdout() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import marketsim.loggers.basic; "
            "assert sys.stdout is sys.__stdout__; print('STDOUT_OK')",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "STDOUT_OK"


def test_risk_report_help_remains_visible() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "run.risk_report", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--run-dir" in completed.stdout
    assert "--confidence" in completed.stdout
