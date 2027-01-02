"""Differential acceptance and isolated Python/Rust matching measurements."""

from __future__ import annotations

import argparse
import cProfile
import csv
import json
import os
import platform
import pstats
import sys
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import get_clock_info

from loguru import logger

from marketsim.analysis.matching_benchmark import (
    MatchingCase,
    MatchingMismatch,
    MatchingReplay,
    MatchingWorkload,
)
from marketsim.market.execution.matching import PythonMatchingBackend
from marketsim.market.execution.native_matching import RustMatchingBackend


class MatchingBenchmark:
    """Keep the acceptance, repeated timings and intrusive profile passes separate."""

    SUMMARY_STAGES = (*MatchingReplay.STAGES, "market_core", "total_with_depth")
    PROFILE_COLUMNS = (
        "case",
        "engine",
        "file",
        "line",
        "function",
        "primitive_calls",
        "calls",
        "self_seconds",
        "cumulative_seconds",
    )
    COLUMNS = (
        "case",
        "repeat",
        "position",
        "engine",
        "stage",
        "wall_ns",
        "cpu_ns",
        "arrivals",
        "executions",
        "transcript_sha256",
    )

    def __init__(
        self,
        *,
        output_dir: Path,
        cases: tuple[MatchingCase, ...],
        repeats: int,
        python_only: bool = False,
        profile: bool = False,
    ) -> None:
        if not cases or len({case.name for case in cases}) != len(cases) or repeats < 1:
            raise ValueError("Require unique cases and at least one measured repetition")
        self.output_dir = output_dir
        self.cases = cases
        self.repeats = repeats
        self.python_only = python_only
        self.profile = profile
        self.rows: list[dict] = []
        self.results: list[dict] = []
        self.profile_rows: list[dict] = []

    def write_json(self, filename: str, payload: dict) -> None:
        path = self.output_dir / filename
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)

    def persist(self, status: str, error: str | None = None) -> None:
        self.write_json("summary.json", {"status": status, "cases": self.results, "error": error})
        path = self.output_dir / "matching_timings.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        temporary.replace(path)

    def record_profile(self, *, case: str, engine: str, profiler: cProfile.Profile) -> None:
        profiler.dump_stats(str(self.output_dir / f"{case}_{engine}.prof"))
        # Preserve Python function and individual PyO3 wrapper timings. These
        # are inclusive/exclusive wall seconds from a separate intrusive run.
        for (filename, line, function), (primitive, calls, elapsed, cumulative, _) in pstats.Stats(
            profiler
        ).stats.items():
            self.profile_rows.append(
                dict(
                    case=case,
                    engine=engine,
                    file=filename,
                    line=line,
                    function=function,
                    primitive_calls=primitive,
                    calls=calls,
                    self_seconds=elapsed,
                    cumulative_seconds=cumulative,
                )
            )
        path = self.output_dir / "matching_profile.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.PROFILE_COLUMNS)
            writer.writeheader()
            writer.writerows(
                sorted(
                    self.profile_rows,
                    key=lambda row: (
                        row["case"],
                        row["engine"],
                        -row["self_seconds"],
                        row["file"],
                        row["line"],
                        row["function"],
                    ),
                )
            )
        temporary.replace(path)

    @staticmethod
    def package_version(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    @staticmethod
    def summarize(rows: list[dict], engines: tuple[str, ...]) -> dict:
        """Median of complete measured repeats, not a sum of independent medians."""
        stages = MatchingBenchmark.SUMMARY_STAGES
        summary = {}
        for stage in stages:
            stage_summary = {}
            for engine in engines:
                selected = [
                    row for row in rows if row["engine"] == engine and row["stage"] == stage
                ]
                stage_summary[engine] = {
                    metric: {"median": median(values), "min": min(values), "max": max(values)}
                    for metric in ("wall_ns", "cpu_ns")
                    if (values := [row[metric] for row in selected])
                }
            if "rust" in stage_summary:
                for metric in ("wall_ns", "cpu_ns"):
                    pairs = {
                        engine: {
                            row["repeat"]: row[metric]
                            for row in rows
                            if row["engine"] == engine and row["stage"] == stage
                        }
                        for engine in engines
                    }
                    ratios = [
                        pairs["python"][repeat] / native
                        for repeat, native in pairs["rust"].items()
                        if native > 0 and pairs["python"][repeat] > 0
                    ]
                    stage_summary[f"paired_{metric}_speedup"] = median(ratios) if ratios else None
            summary[stage] = stage_summary
        return summary

    def run(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "RUNNING",
            "version": 1,
            "workload_version": MatchingWorkload.VERSION,
            "engines": ["python"] if self.python_only else ["python", "rust"],
            "cases": [asdict(case) for case in self.cases],
            "repeats": self.repeats,
            "profile": self.profile,
            "profile_clock": "wall" if self.profile else None,
            "timing_stages": list(self.SUMMARY_STAGES),
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "numpy": self.package_version("numpy"),
            "native_distribution": self.package_version("daedalus-native"),
            "clock_resolution_seconds": {
                name: get_clock_info(name).resolution for name in ("perf_counter", "process_time")
            },
            "decimal_precision": 28,
            "depth_volumes": list(MatchingReplay.DEPTH_VOLUMES),
        }
        self.write_json("benchmark_manifest.json", manifest)
        self.persist("RUNNING")
        active = None
        try:
            engines = {"python": PythonMatchingBackend()}
            if not self.python_only:
                # Explicit native acceptance must fail if missing/stale/broken.
                engines["rust"] = RustMatchingBackend()
            names = tuple(engines)
            for case in self.cases:
                print(f"Matching benchmark: {case.name}", flush=True)
                active = {"case": case.name, "status": "RUNNING", **asdict(case)}
                self.results.append(active)
                workload = MatchingWorkload(case)
                active.update(
                    input_sha256=workload.sha256,
                    input_arrivals=workload.arrivals,
                    input_orders=workload.orders,
                    input_commands=workload.arrivals - workload.orders,
                )
                # The untimed acceptance pair doubles as warm-up. In Python-only
                # mode, warm up the reference but never claim native acceptance.
                if self.python_only:
                    expected, counts, _ = MatchingReplay.run(workload, engines["python"])
                else:
                    expected, counts = MatchingReplay.accept(
                        workload, engines["python"], engines["rust"]
                    )
                active.update(
                    transcript_sha256=expected,
                    counts=counts,
                    acceptance="PYTHON_ONLY" if self.python_only else "MATCH",
                )
                self.persist("RUNNING")
                start = len(self.rows)
                for repeat in range(1, self.repeats + 1):
                    print(f"  Measured pair {repeat}/{self.repeats}", flush=True)
                    # Alternate first runner; never time competing engines concurrently.
                    order = names if repeat % 2 else names[::-1]
                    for position, name in enumerate(order, 1):
                        digest, actual_counts, stages = MatchingReplay.run(
                            workload, engines[name], expected_hash=expected
                        )
                        if counts != actual_counts:
                            raise MatchingMismatch(
                                f"{case.name}: {name} repeat {repeat} count mismatch"
                            )
                        # Depth is a separate synthetic query stress test, not
                        # necessarily part of a production tick's market work.
                        stages["market_core"] = tuple(
                            sum(stages[stage][axis] for stage in ("expiry", "match", "publication"))
                            for axis in (0, 1)
                        )
                        stages["total_with_depth"] = tuple(
                            stages["market_core"][axis] + stages["depth_queries"][axis]
                            for axis in (0, 1)
                        )
                        for stage, (wall, cpu) in stages.items():
                            self.rows.append(
                                {
                                    "case": case.name,
                                    "repeat": repeat,
                                    "position": position,
                                    "engine": name,
                                    "stage": stage,
                                    "wall_ns": wall,
                                    "cpu_ns": cpu,
                                    "arrivals": counts["arrivals"],
                                    "executions": counts["executions"],
                                    "transcript_sha256": digest,
                                }
                            )
                    self.persist("RUNNING")
                if self.profile:
                    print("  Function profiling (separate pass)", flush=True)
                    for name, engine in engines.items():
                        profiler = cProfile.Profile()
                        MatchingReplay.run(
                            workload, engine, expected_hash=expected, profiler=profiler
                        )
                        self.record_profile(case=case.name, engine=name, profiler=profiler)
                if workload.fingerprint() != workload.sha256:
                    raise MatchingMismatch(f"{case.name}: frozen workload changed")
                active["timings"] = self.summarize(self.rows[start:], names)
                active["status"] = "PYTHON_ONLY" if self.python_only else "PASS"
                self.persist("RUNNING")
                ratio = active["timings"]["match"].get("paired_wall_ns_speedup")
                print(
                    (
                        f"  {active['status']} | executions={counts['executions']} | match speedup={ratio:.3f}x"
                        if ratio is not None
                        else f"  {active['status']} | executions={counts['executions']}"
                    ),
                    flush=True,
                )
                active = None
            manifest["status"] = "PYTHON_ONLY" if self.python_only else "PASS"
            self.persist(manifest["status"])
        except BaseException as exc:
            if active is not None:
                active.update(status="FAIL", error=str(exc))
            manifest.update(status="FAIL", error=str(exc))
            self.persist("FAIL", str(exc))
            raise
        finally:
            self.write_json("benchmark_manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[100, 101])
    parser.add_argument("--ticks", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[67])
    parser.add_argument(
        "--workloads", nargs="+", choices=MatchingCase.WORKLOADS, default=MatchingCase.WORKLOADS
    )
    parser.add_argument(
        "--modes", nargs="+", choices=MatchingCase.MODES, default=MatchingCase.MODES
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--python-only", action="store_true", help="Reference-only diagnostic; no native acceptance"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Additional separate cProfile pass for each case and engine",
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for all results")
    args = parser.parse_args(argv)
    output = (
        args.output_dir or Path("output") / f"matching_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    try:
        cases = tuple(
            MatchingCase(workload, mode, agents, args.ticks, seed)
            for workload in args.workloads
            for mode in args.modes
            for agents in args.agents
            for seed in args.seeds
        )
        benchmark = MatchingBenchmark(
            output_dir=output,
            cases=cases,
            repeats=args.repeats,
            python_only=args.python_only,
            profile=args.profile,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        benchmark.run()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Matching benchmark FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"Results: {output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    # The reference depth queries warn for lazy-deleted heap entries. The
    # actual CLI is an isolated interpreter: avoid terminal I/O distorting
    # the depth stress test, without changing simulation logging or matching.
    logger.disable("marketsim.market.fourheap.fourheap")
    raise SystemExit(main())
