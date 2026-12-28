"""Profile the complete pytest suite, or analyze an existing pytest JUnit report.

No application imports. Reports test runtime defaults and execution settings.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from tools.run_tests import PytestExecution


@dataclass(frozen=True, slots=True)
class TestTiming:
    module: str
    name: str
    seconds: float
    status: str


@dataclass(frozen=True, slots=True)
class TimingReport:
    tests: tuple[TestTiming, ...]
    reported_seconds: float

    @staticmethod
    def _seconds(*, value: str) -> float:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid test duration: {value}")
        return seconds

    @classmethod
    def read(cls, *, path: Path) -> TimingReport:
        root = ET.parse(path).getroot()
        if root.tag not in ("testsuite", "testsuites"):
            raise ValueError("Expected a pytest JUnit testsuite or testsuites document")
        suites = (root,) if root.tag == "testsuite" else tuple(root.findall("testsuite"))
        if not suites:
            raise ValueError("JUnit document contains no test suites")
        entries = []
        for case in root.iter("testcase"):
            status = next(
                (kind for kind in ("error", "failure", "skipped") if case.find(kind) is not None),
                "passed",
            )
            entries.append(
                TestTiming(
                    module=case.get("classname", "(unknown)"),
                    name=case.get("name", "(unnamed)"),
                    seconds=cls._seconds(value=case.attrib["time"]),
                    status=status,
                )
            )
        return cls(
            tests=tuple(sorted(entries, key=lambda row: (-row.seconds, row.module, row.name))),
            reported_seconds=sum(cls._seconds(value=suite.attrib["time"]) for suite in suites),
        )

    @property
    def measured_seconds(self) -> float:
        return math.fsum(row.seconds for row in self.tests)

    def summary(self, *, top: int) -> dict[str, int | float]:
        measured = self.measured_seconds
        top_seconds = math.fsum(row.seconds for row in self.tests[:top])
        return {
            "testcase_records": len(self.tests),
            **{
                status: sum(row.status == status for row in self.tests)
                for status in ("passed", "failure", "error", "skipped")
            },
            "junit_suite_seconds": self.reported_seconds,
            "measured_testcase_seconds": measured,
            "median_testcase_seconds": statistics.median(row.seconds for row in self.tests)
            if self.tests
            else 0.0,
            "top_n": min(top, len(self.tests)),
            "top_seconds": top_seconds,
            "top_pct_of_measured": 100 * top_seconds / measured if measured else 0.0,
        }

    def write(self, *, directory: Path, top: int, metadata: dict[str, object]) -> None:
        measured = self.measured_seconds
        with (directory / "test_timings.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("module", "test", "seconds", "status"))
            for row in self.tests:
                writer.writerow((row.module, row.name, row.seconds, row.status))

        modules: dict[str, list[TestTiming]] = defaultdict(list)
        for row in self.tests:
            modules[row.module].append(row)
        totals = [
            (module, len(rows), math.fsum(row.seconds for row in rows))
            for module, rows in modules.items()
        ]
        with (directory / "module_timings.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("module", "testcase_records", "seconds", "pct_of_measured"))
            for module, count, seconds in sorted(totals, key=lambda row: (-row[2], row[0])):
                writer.writerow(
                    (module, count, seconds, 100 * seconds / measured if measured else 0)
                )

        summary = self.summary(top=top)
        (directory / "summary.json").write_text(
            json.dumps({**metadata, **summary}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"JUnit suite time: {self.reported_seconds:.3f}s; measured cases: {measured:.3f}s")
        print(
            f"Slowest {summary['top_n']} cases: {summary['top_seconds']:.3f}s "
            f"({summary['top_pct_of_measured']:.1f}%)"
        )
        for row in self.tests[:top]:
            print(f"{row.seconds:9.3f}s  {row.module}::{row.name} [{row.status}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-xml", type=Path, help="Analyze existing JUnit XML; do not run tests"
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for all profiling artifacts")
    parser.add_argument("--workers", type=int, default=1, help="Pytest workers (1 = serial)")
    parser.add_argument("--top", type=int, default=20, help="Number of slowest cases to print")
    args = parser.parse_args(argv)
    try:
        execution = PytestExecution(workers=args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    if args.from_xml is not None and args.workers != 1:
        parser.error("--workers applies only when running tests")
    if args.top < 1:
        parser.error("--top must be positive")
    if args.from_xml is not None and not args.from_xml.is_file():
        parser.error("--from-xml must point to an existing file")

    root = Path(__file__).resolve().parents[1]
    directory = (
        args.output_dir
        if args.output_dir is not None
        else root
        / "output"
        / "test_profiles"
        / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    # Never overwrite an earlier benchmark.
    directory.mkdir(parents=True, exist_ok=False)
    xml = directory / "pytest_timings.xml"
    exit_code = 0
    metadata: dict[str, object] = {"mode": "existing-xml", "source": str(args.from_xml)}
    if args.from_xml is not None:
        shutil.copyfile(args.from_xml, xml)
    else:
        command = execution.command(
            extra=(
                "-o",
                "junit_duration_report=total",
                f"--junitxml={xml}",
                f"--durations={args.top}",
            )
        )
        environment = execution.environment()
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=root, env=environment, check=False)
        exit_code = completed.returncode
        metadata = {
            "mode": "pytest",
            "elapsed_seconds": time.perf_counter() - started,
            "pytest_exit_code": exit_code,
            "command": command,
            "test_workers": execution.workers,
            "scheduler": execution.scheduler,
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "logical_cpus": os.cpu_count(),
            "duration_mode": "total",
            "test_runtime_defaults": json.loads(
                (root / "tests" / "runtime_environment.json").read_text(encoding="utf-8")
            ),
            "execution_environment": {
                key: environment[key]
                for key in (
                    "DAEDALUS_AGENT_WORKERS",
                    "DAEDALUS_MARKET_WORKERS",
                    "DAEDALUS_AGENT_BACKEND",
                    "DAEDALUS_MARKET_BACKEND",
                    "DAEDALUS_EOD_MODE",
                    "DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT",
                    "DAEDALUS_PROFILE_PHASES",
                    "DAEDALUS_PROFILE_NATIVE",
                    "DAEDALUS_CHECKPOINT_EVERY",
                    "RECONCILE_ACCOUNTING",
                    "RECONCILE_ORDER_FLOW",
                    *execution.THREAD_LIMITS,
                    "MPLBACKEND",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                )
                if key in environment
            },
        }
    try:
        report = TimingReport.read(path=xml)
        report.write(directory=directory, top=args.top, metadata=metadata)
    except (OSError, ET.ParseError, KeyError, ValueError) as exc:
        print(f"Could not analyze pytest timings: {exc}", file=sys.stderr)
        return exit_code or 1
    print(f"Profile saved in {directory}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
