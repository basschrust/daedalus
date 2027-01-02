"""Frozen-population scalability benchmark with strict economic replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median

from marketsim.database.registry_metadata import write_timing
from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.simulator.checkpoint import prepare_run_inputs
from marketsim.utils.distributed_ids import StableIdPlan, agent_actor_key
from run.benchmark_diagnostics import SessionDiagnostics
from run.benchmark_workers import ROOT, WorkerBenchmark, WorkerCounts


class PopulationScale:
    """Append whole global strategy-group replicas, never renumber original actors."""

    @staticmethod
    def replica_name(group: str, replica: int) -> str:
        return f"{group}__scale_{replica}"

    @classmethod
    def config(cls, *, original: dict, multiplier: int) -> dict:
        if type(multiplier) is not int or multiplier < 1:
            raise ValueError("Population multiplier must be a positive integer")
        groups = original.get("agents")
        if not isinstance(groups, dict) or not groups:
            raise ValueError("Scalability requires global agent groups")
        # Market-local actors are installed before global actors. Blindly
        # expanding them would shift later actor IDs and possibly wash pools.
        if any(market.get("agent_groups") for market in original["markets"].values()):
            raise ValueError("Scalability currently requires exclusively global agent groups")
        for group, definition in groups.items():
            if (
                not isinstance(group, str)
                or not isinstance(definition, dict)
                or type(definition.get("number")) is not int
                or definition["number"] < 0
            ):
                raise ValueError(f"Invalid global agent group: {group!r}")
        config = deepcopy(original)
        for replica in range(2, multiplier + 1):
            for name, definition in groups.items():
                target = cls.replica_name(name, replica)
                if target in config["agents"]:
                    raise ValueError(f"Population replica name collision: {target}")
                config["agents"][target] = deepcopy(definition)
        return config

    @classmethod
    def validate(cls, *, reference: StableIdPlan, candidate: StableIdPlan, multiplier: int) -> None:
        # Use the actual registered roster, not YAML counts: ineligible groups
        # may be skipped. All replicas must register the same eligible groups.
        expected = list(reference.agents)
        for replica in range(2, multiplier + 1):
            for key in reference.agents:
                kind, source, group, index = json.loads(key)
                if kind != "agent" or source != "global":
                    raise ValueError("Population reference contains a market-local actor")
                expected.append(agent_actor_key(cls.replica_name(group, replica), index))
        if candidate.markets != reference.markets or candidate.agents != tuple(expected):
            raise ValueError("Scaled actor roster does not preserve the original identity prefix")


class ScalabilityBenchmark:
    """Run independent worker matrices, one economic reference per population."""

    def __init__(
        self,
        *,
        root: Path,
        source_run: Path,
        output_dir: Path,
        multipliers: tuple[int, ...],
        pairs: tuple[WorkerCounts, ...],
        engines: tuple[str, ...],
        repetitions: int = 1,
        sample_memory: bool = True,
    ) -> None:
        if (
            not multipliers
            or multipliers[0] != 1
            or any(type(n) is not int or n < 1 for n in multipliers)
            or tuple(sorted(set(multipliers))) != multipliers
        ):
            raise ValueError("Use increasing unique positive multipliers starting with 1")
        self.root = root.resolve()
        self.source_run = source_run.resolve()
        self.output_dir = output_dir.resolve()
        self.multipliers = multipliers
        self.pairs = pairs
        self.engines = engines
        self.repetitions = repetitions
        self.sample_memory = sample_memory
        self.rows: list[dict] = []
        self.sessions: list[dict] = []
        # The same freeze/verification machinery is used for the entire suite.
        self.snapshot = self._worker(
            source=self.source_run, target=self.output_dir / "frozen_source"
        )

    def _worker(self, *, source: Path, target: Path) -> WorkerBenchmark:
        return WorkerBenchmark(
            root=self.root,
            source_run=source,
            output_dir=target,
            pairs=self.pairs,
            checkpoint_replay=False,
            matching_engines=self.engines,
            repetitions=self.repetitions,
            sample_memory=self.sample_memory,
        )

    @staticmethod
    def _write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        columns = list(dict.fromkeys(key for row in rows for key in row))
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)

    def _persist(self) -> None:
        self._write_csv(self.output_dir / "scalability_matrix.csv", self.rows)
        self._write_csv(self.output_dir / "session_diagnostics.csv", self.sessions)

    @staticmethod
    def _provenance(directory: Path, *, days: int) -> dict:
        path = directory / "checkpoints" / f"day_{days:04d}" / "manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {key: payload[key] for key in ("source_sha256", "python", "packages")}

    @staticmethod
    def _input_digests(directory: Path) -> dict[str, str]:
        names = ["market_structure.yaml"]
        if (directory / "inputs/historical_ohlcv.csv").is_file():
            names.append("inputs/historical_ohlcv.csv")
        result = {}
        for name in names:
            with (directory / name).open("rb") as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return result

    def _population_rows(
        self,
        *,
        matrix: WorkerBenchmark,
        multiplier: int,
        days: int,
        ticks: int,
    ) -> tuple[list[dict], list[dict]]:
        reference = matrix.rows[0]
        if reference["status"] != "REFERENCE":
            raise ValueError("Missing economic reference")
        rows, sessions = [], []
        for original in matrix.rows:
            directory = matrix.output_dir / original["case"]
            agents = original["agent_count"]
            workers = list(map(int, original["agent_workers_by_day"].split("/")))
            day_rows, finalization = SessionDiagnostics.read(
                directory=directory, days=days, ticks=ticks, agents=agents, agent_workers=workers
            )
            for day in day_rows:
                sessions.append(
                    dict(population_multiplier=multiplier, case=original["case"], **day)
                )
            memory_path = directory / "console_memory.json"
            memory = (
                json.loads(memory_path.read_text(encoding="utf-8"))
                if memory_path.is_file()
                else {"status": "UNAVAILABLE" if self.sample_memory else "DISABLED"}
            )
            decision_speedup = (
                reference["decision_seconds"] / original["decision_seconds"]
                if original["decision_seconds"]
                else None
            )
            row = {
                "population_multiplier": multiplier,
                **original,
                "run_dir": str(directory.relative_to(self.output_dir)),
                "tick_ms": original["tick_seconds"] * 1000 / (days * ticks),
                "tick_ms_per_agent": original["tick_seconds"] * 1000 / (days * ticks * agents),
                "agent_decisions_per_second": (
                    agents * days * ticks / original["decision_seconds"]
                    if original["decision_seconds"]
                    else None
                ),
                "decision_speedup": decision_speedup,
                # Not overall process efficiency: the decision phase also
                # contains serial observation preparation and command routing.
                "decision_parallel_efficiency": (
                    decision_speedup / workers[0]
                    if decision_speedup is not None and len(set(workers)) == 1
                    else None
                ),
                "wall_speedup": reference["wall_seconds"] / original["wall_seconds"],
                "finalization_seconds": finalization,
                "memory_status": memory["status"],
                "memory_samples": memory.get("samples"),
                "memory_missed_samples": memory.get("missed_samples"),
                "max_sampled_processes": memory.get("max_sampled_processes"),
                "peak_tree_rss_bytes": memory.get("peak_tree_rss_bytes"),
            }
            strategy_columns = sorted(
                {
                    key
                    for day in day_rows
                    for key in day
                    if key.startswith(("strategy_cpu_seconds.", "strategy_calls."))
                }
            )
            for key in (
                "strategy_cpu_seconds",
                *strategy_columns,
                "agent_request_bytes",
                "agent_response_bytes",
                "shared_public_payload_bytes",
                "market_request_bytes",
                "market_response_bytes",
                *SessionDiagnostics.WORKER_COSTS.values(),
                *dict.fromkeys(SessionDiagnostics.SERIALIZATION_PHASES.values()),
            ):
                row[key] = sum(day.get(key, 0) for day in day_rows)
            for key in ("worker_compute_balance", "worker_barrier_cpu_utilization"):
                values = [day[key] for day in day_rows if day[key] is not None]
                row[f"mean_{key}"] = sum(values) / len(values) if values else None
            rows.append(row)
        self._flag_performance(rows=rows, sessions=sessions, days=days)
        return rows, sessions

    @staticmethod
    def _flag_performance(*, rows: list[dict], sessions: list[dict], days: int) -> None:
        # Compare strategy CPU work across execution settings on the same day.
        # This catches a uniformly slow case that within-case medians miss.
        for day in range(days):
            day_rows = [item for item in sessions if item["day"] == day]
            values = [item["strategy_cpu_seconds"] for item in day_rows]
            positive = [value for value in values if value >= 0.1]
            if len(positive) < 2:
                continue
            fastest = min(positive)
            for item in day_rows:
                if item["strategy_cpu_seconds"] > SessionDiagnostics.ANOMALY_RATIO * fastest:
                    item["anomaly"] = ";".join(filter(None, (item["anomaly"], "STRATEGY_CPU_SLOW")))
        finals = sorted(
            row["finalization_seconds"]
            for row in rows
            if row["finalization_seconds"] is not None and row["finalization_seconds"] > 0
        )
        final_ref = median(finals[: max(1, len(finals) // 2)]) if len(finals) >= 2 else None
        for row in rows:
            count = sum(bool(item["anomaly"]) for item in sessions if item["case"] == row["case"])
            slow_reports = (
                final_ref is not None
                and row["finalization_seconds"] is not None
                and row["finalization_seconds"] > SessionDiagnostics.ANOMALY_RATIO * final_ref
            )
            row["flagged_sessions"] = count
            row["finalization_flag"] = "SLOW" if slow_reports else ""
            row["performance_status"] = (
                "FLAGGED"
                if count or slow_reports
                else "INSUFFICIENT_SESSIONS"
                if days < SessionDiagnostics.MIN_SESSIONS
                else "OK"
            )
        # Raw speedups always remain visible. A flagged reference or candidate
        # must not yield an apparently trustworthy performance verdict.
        reference = rows[0]
        for row in rows:
            row["comparable_tick_speedup"] = (
                row["tick_speedup"]
                if reference["performance_status"] == row["performance_status"] == "OK"
                else None
            )

    def run(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = self.output_dir / "scalability_manifest.json"
        manifest = {
            "status": "RUNNING",
            "economic_status": "PENDING",
            "performance_status": "PENDING",
            "source_run": str(self.source_run),
            "multipliers": list(self.multipliers),
            "worker_pairs": [str(pair) for pair in self.pairs],
            "matching_engines": list(self.engines),
            "repetitions": self.repetitions,
            "sample_memory": self.sample_memory,
            "anomaly_ratio": SessionDiagnostics.ANOMALY_RATIO,
            "min_sessions_for_within_run_check": SessionDiagnostics.MIN_SESSIONS,
            "populations": [],
        }
        write_timing(manifest_path, manifest)
        reference_plan = None
        source_provenance = None
        try:
            config, digests = self.snapshot.freeze_inputs()
            manifest["input_sha256"] = digests
            days, ticks = config.get("days", 1), config["sim_time"]
            manifest.update(days=days, ticks_per_day=ticks)
            # Validate every population before launching an expensive matrix.
            for multiplier in self.multipliers:
                PopulationScale.config(original=config, multiplier=multiplier)
            for multiplier in self.multipliers:
                self.snapshot.verify_inputs(digests=digests)
                population = self.output_dir / f"population_{multiplier:04d}x"
                source = population / "source"
                source.mkdir(parents=True)
                settings = PopulationScale.config(original=config, multiplier=multiplier)
                prepare_run_inputs(
                    config=settings, input_dir=self.snapshot.output_dir, run_dir=source
                )
                population_digests = self._input_digests(source)
                matrix = self._worker(source=source, target=population / "matrix")
                if matrix.environment != self.snapshot.environment:
                    raise ValueError("Execution settings changed during scalability benchmark")
                info = {"multiplier": multiplier, "status": "RUNNING", "economic_status": "PENDING"}
                info["input_sha256"] = population_digests
                manifest["populations"].append(info)
                write_timing(manifest_path, manifest)
                print(f"Population {multiplier}x", flush=True)
                matrix.run()
                self.snapshot.verify_inputs(digests=digests)
                if (
                    self._input_digests(source) != population_digests
                    or self._input_digests(matrix.output_dir) != population_digests
                ):
                    raise ValueError("Generated population inputs changed during benchmark")
                if not matrix.rows or matrix.rows[0]["status"] != "REFERENCE":
                    raise ValueError("Missing economic reference")
                baseline = matrix.output_dir / matrix.rows[0]["case"]
                if reference_plan is None:
                    reference_plan = StableIdPlan.read(baseline / "actor_id_plan.json")
                    source_provenance = self._provenance(baseline, days=days)
                    manifest["source_provenance"] = source_provenance
                if self._provenance(baseline, days=days) != source_provenance:
                    raise ValueError(
                        "Application or package provenance changed between populations"
                    )
                # Check the economic roster before collecting optional diagnostics.
                for row in matrix.rows:
                    plan = StableIdPlan.read(matrix.output_dir / row["case"] / "actor_id_plan.json")
                    PopulationScale.validate(
                        reference=reference_plan, candidate=plan, multiplier=multiplier
                    )
                    if (
                        not plan.agents
                        or row["agent_count"] != len(plan.agents)
                        or row["status"] not in ("REFERENCE", "PASS")
                    ):
                        raise ValueError("Registered population disagrees with actor plan")
                info.update(economic_status="PASS", agents=len(reference_plan.agents) * multiplier)
                rows, sessions = self._population_rows(
                    matrix=matrix,
                    multiplier=multiplier,
                    days=days,
                    ticks=ticks,
                )
                self.rows.extend(rows)
                self.sessions.extend(sessions)
                statuses = {row["performance_status"] for row in rows}
                info.update(status="PASS", performance_status=self._performance_status(statuses))
                self._persist()
                write_timing(manifest_path, manifest)
            manifest.update(
                status="PASS",
                economic_status="PASS",
                performance_status=self._performance_status(
                    {row["performance_status"] for row in self.rows}
                ),
            )
        except BaseException as exc:
            populations = manifest["populations"]
            if populations and populations[-1]["status"] == "RUNNING":
                populations[-1].update(status="FAIL", error=str(exc))
            # A diagnostic failure cannot erase an already validated economic
            # population, nor certify unexecuted populations.
            economics_pass = len(populations) == len(self.multipliers) and all(
                item["economic_status"] == "PASS" for item in populations
            )
            manifest.update(
                status="FAIL",
                economic_status="PASS" if economics_pass else "NOT_ACCEPTED",
                performance_status="INCOMPLETE",
                error=str(exc),
            )
            raise
        finally:
            write_timing(manifest_path, manifest)

    @staticmethod
    def _performance_status(statuses: set[str]) -> str:
        if "FLAGGED" in statuses:
            return "FLAGGED"
        if "INSUFFICIENT_SESSIONS" in statuses:
            return "INSUFFICIENT_SESSIONS"
        return "OK"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run", type=Path, help="Existing frozen scenario, not a checkpoint")
    parser.add_argument("--multipliers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument(
        "--pairs",
        nargs="+",
        type=WorkerCounts.parse,
        default=[WorkerCounts(1, 1), WorkerCounts(4, 4)],
    )
    parser.add_argument("--engines", nargs="+", choices=("python", "rust"), default=["python"])
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--no-memory", action="store_true", help="Disable optional RSS sampling")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir or ROOT / "output" / datetime.now().strftime(
        "scalability_benchmark_%Y%m%d_%H%M%S_%f"
    )
    try:
        # Validate explicit engines even with no native wheel; Rust selection
        # remains strict in the existing worker owner, never a fallback.
        for engine in args.engines:
            MatchingBackendSpec(engine)
        benchmark = ScalabilityBenchmark(
            root=ROOT,
            source_run=args.source_run,
            output_dir=output,
            multipliers=tuple(args.multipliers),
            pairs=tuple(args.pairs),
            engines=tuple(args.engines),
            repetitions=args.repetitions,
            sample_memory=not args.no_memory,
        )
        benchmark.run()
    except Exception as exc:
        print(f"Scalability benchmark FAILED: {exc}", file=sys.stderr)
        return 2
    print(f"Scalability benchmark complete: {output.resolve() / 'scalability_matrix.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
