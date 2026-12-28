"""Read-only report of candidate native execution costs from a completed run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from marketsim.utils.native_component_profile import NativeComponentProfile
from marketsim.utils.phase_timings import PhaseTimings


class NativeProfileReport:
    """Summarize measured work without treating concurrent CPU as elapsed time."""

    WALL_PHASES = (
        "start_of_day",
        "tick.total",
        "preparation",
        "decision",
        "execution",
        "settlement",
        "valuation",
        "end_of_day.total",
    )
    MATCHING_PHASES = (
        "execution.market_worker.ordering",
        "execution.market_worker.matching",
        "execution.market_step.sealed_batch",
        "execution.market_step.matching",
        "execution.market_step.command",
        "execution.market_step.insert_and_clear",
        "execution.market_step.final_clear",
        "execution.market_step.midprice",
        "execution.market_worker.book_delta",
        "execution.market_worker.audit_delta",
        "execution.market_worker.response_decode",
        "execution.publish_marks",
    )
    CANDIDATE_PREFIXES = (
        "decision.strategy.",
        "decision.observations.",
        "decision.worker_send.",
        "decision.worker_decode_",
        "execution.market_step.",
        "execution.market_worker.",
        "execution.publish",
        "preparation.public_observations",
        "eod.",
    )

    @staticmethod
    def _number(*, value: str) -> float:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid measured duration: {value}")
        return seconds

    @staticmethod
    def _read_coverage(*, path: Path, days: set[int]) -> dict[str, dict[int, dict]]:
        coverage: dict[str, dict[int, dict]] = defaultdict(dict)
        if not path.exists():
            return coverage  # Legacy profile, or profiling was disabled.
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != NativeComponentProfile.COVERAGE_COLUMNS:
                raise ValueError(f"Unsupported native coverage schema: {path}")
            for row in reader:
                day, scope = int(row["day"]), row["scope"]
                total, sampled = int(row["total_invocations"]), int(row["sampled_invocations"])
                every, selected = int(row["sample_every"]), int(row["selected"])
                if (
                    day not in days
                    or day in coverage[scope]
                    or total < 1
                    or not 0 <= sampled <= total
                    or every < 1
                    or selected not in (0, 1)
                    or (not selected and sampled != 0)
                    or (selected and every == 1 and sampled != total)
                ):
                    raise ValueError(f"Invalid or duplicate native coverage: {day}, {scope}")
                coverage[scope][day] = {
                    "day": day,
                    "total_invocations": total,
                    "sampled_invocations": sampled,
                    "sample_every": every,
                    "selected": bool(selected),
                }
        return coverage

    @classmethod
    def build(cls, *, source: Path, limit: int = 20) -> dict:
        if limit < 1:
            raise ValueError("Limit must be positive")
        phase_path = source if source.is_file() else source / PhaseTimings.FILENAME
        function_path = phase_path.parent / NativeComponentProfile.FILENAME
        phase_totals: dict[str, dict] = {}
        days: set[int] = set()
        seen: set[tuple[int, str]] = set()
        with phase_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) not in (
                PhaseTimings.COLUMNS,
                PhaseTimings.LEGACY_COLUMNS,
            ):
                raise ValueError(f"Unsupported phase timing schema: {phase_path}")
            for row in reader:
                day, stage = int(row["day"]), row["stage"]
                if day == -1:  # final report generation is outside the trading session
                    continue
                if (day, stage) in seen:
                    raise ValueError(f"Duplicate phase measurement: {(day, stage)}")
                seen.add((day, stage))
                days.add(day)
                has_cpu = "cpu_inclusive_seconds" in row and bool(row["cpu_inclusive_seconds"])
                total = phase_totals.setdefault(
                    stage,
                    {"calls": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "cpu_days": 0, "days": 0},
                )
                total["calls"] += int(row["calls"])
                total["days"] += 1
                total["wall_seconds"] += cls._number(value=row["inclusive_seconds"])
                if has_cpu:
                    total["cpu_seconds"] += cls._number(value=row["cpu_inclusive_seconds"])
                    total["cpu_days"] += 1
        # A partial CPU series must not look like a complete zero/low CPU result.
        for total in phase_totals.values():
            if total.pop("cpu_days") != total["days"]:
                total["cpu_seconds"] = None
        functions: dict[tuple[str, str, str, int], dict] = {}
        scope_days: dict[str, set[int]] = defaultdict(set)
        if function_path.exists():
            seen_functions = set()
            with function_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) != NativeComponentProfile.COLUMNS:
                    raise ValueError(f"Unsupported native profile schema: {function_path}")
                for row in reader:
                    day = int(row["day"])
                    key = (row["scope"], row["module"], row["function"], int(row["line"]))
                    if day not in days or (day, key) in seen_functions:
                        raise ValueError(
                            f"Unexpected or duplicate function measurement: {day}, {key}"
                        )
                    seen_functions.add((day, key))
                    scope_days[key[0]].add(day)
                    total = functions.setdefault(
                        key,
                        {
                            "module": key[1],
                            "function": key[2],
                            "line": key[3],
                            "calls": 0,
                            "self_cpu_seconds": 0.0,
                        },
                    )
                    total["calls"] += int(row["calls"])
                    total["self_cpu_seconds"] += cls._number(value=row["self_cpu_seconds"])
        coverage = cls._read_coverage(
            path=phase_path.parent / NativeComponentProfile.COVERAGE_FILENAME, days=days
        )
        # Both files are replaced by day. Detect an incomplete/inconsistent
        # write rather than presenting sampled data as a full measurement.
        for scope, records in coverage.items():
            for day, record in records.items():
                if bool(record["sampled_invocations"]) != (day in scope_days.get(scope, set())):
                    raise ValueError(f"Native function data and coverage disagree: {day}, {scope}")
        function_coverage = {}
        for scope in sorted(set(coverage) | set(scope_days)):
            records = coverage.get(scope, {})
            function_coverage[scope] = {
                "total_invocations": (
                    sum(row["total_invocations"] for row in records.values()) if records else None
                ),
                "sampled_invocations": (
                    sum(row["sampled_invocations"] for row in records.values()) if records else None
                ),
                "days": [records[day] for day in sorted(records)],
                "function_days_without_coverage": sorted(
                    scope_days.get(scope, set()) - records.keys()
                ),
            }
        scopes = {}
        for scope, covered_days in sorted(scope_days.items()):
            ranked = sorted(
                (value for key, value in functions.items() if key[0] == scope),
                key=lambda value: (
                    -value["self_cpu_seconds"],
                    value["module"],
                    value["function"],
                    value["line"],
                ),
            )
            modules: dict[str, float] = defaultdict(float)
            for entry in ranked:
                modules[entry["module"]] += entry["self_cpu_seconds"]
            scopes[scope] = {
                "days": sorted(covered_days),
                "self_cpu_seconds": sum(modules.values()),
                "top_modules": sorted(
                    ({"module": name, "self_cpu_seconds": cpu} for name, cpu in modules.items()),
                    key=lambda entry: (-entry["self_cpu_seconds"], entry["module"]),
                )[:limit],
                "top_functions": ranked[:limit],
            }
        return {
            "days": sorted(days),
            "wall_phases": {
                stage: phase_totals[stage] for stage in cls.WALL_PHASES if stage in phase_totals
            },
            "matching_boundary": {
                stage: phase_totals[stage] for stage in cls.MATCHING_PHASES if stage in phase_totals
            },
            "cpu_candidates": {
                stage: total
                for stage, total in sorted(
                    phase_totals.items(),
                    key=lambda item: (-(item[1]["cpu_seconds"] or 0.0), item[0]),
                )
                if stage.startswith(cls.CANDIDATE_PREFIXES)
            },
            "function_scopes": scopes,
            "function_coverage": function_coverage,
        }

    @staticmethod
    def print_summary(*, report: dict, limit: int) -> None:
        print(f"Trading days: {report['days']}")
        print("\nCoordinator phases (nested phases must not be added):")
        for stage, row in report["wall_phases"].items():
            print(f"  {stage:34} {row['wall_seconds']:10.3f} s wall")
        print("\nMatching boundary CPU (inclusive, potentially overlapping):")
        for stage, row in report["matching_boundary"].items():
            cpu = row["cpu_seconds"]
            value = "unavailable" if cpu is None else f"{cpu:.3f} s"
            print(f"  {stage:65} {value:>12}")
        print("\nCandidate phase CPU (inclusive, potentially overlapping):")
        for stage, row in list(report["cpu_candidates"].items())[:limit]:
            cpu = row["cpu_seconds"]
            value = "unavailable" if cpu is None else f"{cpu:.3f} s"
            print(f"  {stage:65} {value:>12}")
        if report["function_coverage"]:
            print("\nFunction profiling coverage (worker invocations count each shard request):")
            for scope, data in report["function_coverage"].items():
                if data["days"]:
                    print(
                        f"  {scope}: captured {data['sampled_invocations']}/"
                        f"{data['total_invocations']} invocations across recorded coverage days"
                    )
                    for row in data["days"]:
                        mode = f"every {row['sample_every']}" if row["selected"] else "excluded"
                        print(
                            f"    day {row['day']}: {row['sampled_invocations']}/"
                            f"{row['total_invocations']} ({mode})"
                        )
                if data["function_days_without_coverage"]:
                    print(
                        f"  {scope}: coverage unknown on days {data['function_days_without_coverage']}"
                    )
        if not report["function_scopes"]:
            print("\nNo captured functions. Check native profiling enablement and selected scopes.")
        for scope, data in report["function_scopes"].items():
            print(
                f"\n{scope} | captured days={data['days']} | sampled self CPU={data['self_cpu_seconds']:.3f} s"
            )
            print("  Highest exclusive function CPU:")
            for entry in data["top_functions"]:
                print(
                    f"    {entry['self_cpu_seconds']:10.3f} s  {entry['calls']:10d}  {entry['module']}:{entry['line']} {entry['function']}"
                )
        print(
            "\nWorker CPU is aggregate work, not coordinator latency. Function CPU and calls describe captured invocations only; no extrapolation. Profiling is intrusive; do not use it as a speed benchmark."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Run directory or phase_timings.csv")
    parser.add_argument("--limit", type=int, default=20, help="Top entries per profile scope")
    parser.add_argument("--output", type=Path, help="Optional new JSON report to share")
    args = parser.parse_args()
    try:
        report = NativeProfileReport.build(source=args.source, limit=args.limit)
        NativeProfileReport.print_summary(report=report, limit=args.limit)
        if args.output is not None:
            # Never write over existing files or the source run's measurements.
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Native profile report: {exc}\n")


if __name__ == "__main__":
    main()
