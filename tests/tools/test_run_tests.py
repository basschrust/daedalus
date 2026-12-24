"""The managed test runner must not modify simulation settings or hide failures."""

import os
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from tools.run_tests import PytestExecution, main


@pytest.mark.parametrize("workers", [1, 2, 4, 7])
def test_command_preserves_file_affinity_and_disables_worker_restarts(workers: int) -> None:
    execution = PytestExecution(workers=workers)
    command = execution.command(extra=("-v",))
    assert command[1:4] == ["-m", "pytest", "tests"]
    assert command[-1] == "-v"
    if workers == 1:
        assert "-n" not in command
    else:
        assert command[command.index("-n") + 1] == str(workers)
        assert command[command.index("--dist") + 1] == "loadfile"
        assert command[command.index("--max-worker-restart") + 1] == "0"


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_worker_counts_are_rejected(workers: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        PytestExecution(workers=workers)


def test_native_thread_limits_apply_only_to_child_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "5")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent")
    environment = PytestExecution(workers=3).environment()
    assert all(environment[key] == "1" for key in PytestExecution.THREAD_LIMITS)
    assert environment["DAEDALUS_AGENT_WORKERS"] == "5"
    assert environment["MPLBACKEND"] == "Agg"
    assert "PYTEST_ADDOPTS" not in environment
    assert os.environ["OPENBLAS_NUM_THREADS"] == "8"
    assert os.environ["PYTEST_ADDOPTS"] == "-k nonexistent"


def test_runner_propagates_exit_status_and_uses_project_root() -> None:
    with patch("tools.run_tests.subprocess.run") as run:
        run.return_value = CompletedProcess([], 3)
        assert main(["--workers", "2", "--verbose"]) == 3
    args, kwargs = run.call_args
    assert args[0][-1] == "-v"
    assert kwargs["cwd"] == Path(__file__).resolve().parents[2]
    assert kwargs["check"] is False
    assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
