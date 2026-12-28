"""Run Daedalus tests with a bounded number of independent pytest workers."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class PytestExecution:
    """Shared test command and child-process environment for the CLI and profiler."""

    workers: int = 2

    THREAD_LIMITS: ClassVar[tuple[str, ...]] = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )

    def __post_init__(self) -> None:
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError("Test workers must be a positive integer")

    @property
    def scheduler(self) -> str:
        # Keep module- and class-scoped fixtures on one worker.
        return "loadfile" if self.workers > 1 else "serial"

    def command(self, *, extra: Sequence[str] = ()) -> list[str]:
        command = [sys.executable, "-m", "pytest", "tests"]
        if self.workers > 1:
            # Explicit plugin loading also works when plugin autoload is disabled.
            command.extend(
                (
                    "-p",
                    "xdist",
                    "-n",
                    str(self.workers),
                    "--dist",
                    self.scheduler,
                    "--max-worker-restart",
                    "0",
                )
            )
        command.extend(extra)
        return command

    def environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        # Native pools are inherited by the test workers and any simulation
        # subprocesses. Apply the same limits to serial and parallel comparisons.
        environment.update({key: "1" for key in self.THREAD_LIMITS})
        environment["MPLBACKEND"] = "Agg"
        # Managed runs always select the complete suite; do not inherit hidden
        # pytest selection or worker-count overrides from an interactive shell.
        environment.pop("PYTEST_ADDOPTS", None)
        return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    try:
        execution = PytestExecution(workers=args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    root = Path(__file__).resolve().parents[1]
    command = execution.command(extra=("-v",) if args.verbose else ())
    print(f"Test execution: {execution.workers} worker(s), {execution.scheduler}", flush=True)
    return subprocess.run(command, cwd=root, env=execution.environment(), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
