"""Sequential frozen-input worker and optional cross-engine checkpoint matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml
from dotenv import dotenv_values

from marketsim.analysis.counterfactual import compare_runs, fingerprint_run_risk
from marketsim.database.counterfactual_queries import open_run_database, recorded_worker_rosters
from marketsim.database.market_fingerprint import fingerprint_market_outcomes
from marketsim.database.registry_metadata import write_timing
from marketsim.database.risk_replay import RiskReplayError
from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.settlement.reconciliation import AccountingReports
from marketsim.simulator.checkpoint import prepare_run_inputs
from marketsim.utils.phase_timings import PhaseTimings
from run.benchmark_diagnostics import ProcessTreeMemory

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "tick.total": "tick_seconds",
    "preparation": "preparation_seconds",
    "decision": "decision_seconds",
    "seal": "seal_seconds",
    "execution": "execution_seconds",
    "valuation": "valuation_seconds",
    "start_of_day": "sod_seconds",
    "end_of_day.total": "eod_seconds",
}
HASH_COLUMNS = ("ohlcv_sha256", "executions_sha256", "orders_sha256")
DEFAULT_PAIRS = ("1/1", "4/1", "4/4", "4/8", "8/4", "8/8")


@dataclass(frozen=True, slots=True)
class WorkerCounts:
    agents: int
    markets: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.agents, self.markets)):
            raise ValueError("Worker counts must be positive integers")

    @classmethod
    def parse(cls, value: str) -> WorkerCounts:
        try:
            agents, markets = map(int, value.split("/"))
            return cls(agents, markets)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Use positive AGENT/MARKET counts, e.g. 4/8") from exc

    def __str__(self) -> str:
        return f"{self.agents}/{self.markets}"


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    opening: WorkerCounts
    resumed: WorkerCounts | None = None
    opening_matching: str = "python"
    resumed_matching: str | None = None
    label: str | None = None

    @property
    def name(self) -> str:
        if self.label is not None:
            return self.label
        return (
            f"agents_{self.opening.agents}_markets_{self.opening.markets}"
            if self.resumed is None
            else "checkpoint_replay"
        )

    def matching_history(self, *, days: int) -> list[str]:
        if self.resumed is None:
            return [self.opening_matching] * days
        pause = days // 2
        resumed = self.resumed_matching or self.opening_matching
        return [self.opening_matching] * pause + [resumed] * (days - pause)


class WorkerBenchmark:
    """Only orchestrate existing simulation commands; never execute economic logic."""

    def __init__(
        self,
        *,
        root: Path,
        source_run: Path,
        output_dir: Path,
        pairs: tuple[WorkerCounts, ...],
        checkpoint_replay: bool = True,
        cross_engine_replay: bool = False,
        matching_engines: tuple[str, ...] | None = None,
        repetitions: int = 1,
        sample_memory: bool = False,
    ) -> None:
        if len(pairs) < 2 or pairs[0] != WorkerCounts(1, 1) or len(set(pairs)) != len(pairs):
            raise ValueError("Use at least two unique worker pairs, starting with 1/1")
        self.root = root.resolve()
        self.source_run = source_run.resolve()
        self.output_dir = output_dir.resolve()
        if cross_engine_replay and not checkpoint_replay:
            raise ValueError("--cross-engine-replay requires checkpoint replay")
        self.cross_engine_replay = cross_engine_replay
        self.sample_memory = sample_memory
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError("Repetitions must be positive")
        if matching_engines is not None:
            if (
                not matching_engines
                or matching_engines[0] != "python"
                or len(set(matching_engines)) != len(matching_engines)
                or checkpoint_replay
                or cross_engine_replay
            ):
                raise ValueError(
                    "Use unique engines starting with python and disable checkpoint replay"
                )
            for engine in matching_engines:
                MatchingBackendSpec(engine)
        elif repetitions != 1:
            raise ValueError("Repeated cases require an explicit engine matrix")
        self.rows: list[dict] = []
        # Read .env once, not once per case. The real process environment
        # retains precedence, just as in simulation_main.
        env_file = self.root / ".env"
        self._dotenv_digest = self._digest(env_file) if env_file.is_file() else None
        self.environment = {
            **{k: v for k, v in dotenv_values(env_file).items() if v is not None},
            **os.environ,
            "DAEDALUS_BENCHMARK_WORKER": "1",
            "DAEDALUS_PROFILE_PHASES": "true",
            "RECONCILE_ACCOUNTING": "true",
            "DAEDALUS_CHECKPOINT_EVERY": "0",
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "MPLBACKEND": "Agg",
        }
        self.environment.pop("DAEDALUS_ENSEMBLE_WORKER", None)
        # Keep the existing worker-only matrix unchanged by default. An
        # explicit cross-engine matrix always uses Python 1/1 as its reference.
        if matching_engines is not None:
            # Performance experiments use one Python reference per population.
            # Sampled native profiling would bias timings and is not required for replay.
            self.environment["DAEDALUS_PROFILE_NATIVE"] = "false"
            grid = [(engine, pair) for engine in matching_engines for pair in pairs]
            # Reverse alternate repetitions to reduce fixed-order thermal bias.
            self.cases = [
                BenchmarkCase(
                    pair,
                    opening_matching=engine,
                    label=f"{engine}_agents_{pair.agents}_markets_{pair.markets}_r{repeat:02d}",
                )
                for repeat in range(1, repetitions + 1)
                for engine, pair in (grid if repeat % 2 else reversed(grid))
            ]
            return
        matching = MatchingBackendSpec(
            self.environment.get(MatchingBackendSpec.ENV, "python").strip().lower()
        ).name
        if cross_engine_replay:
            matching = "python"
        self.cases = [BenchmarkCase(pair, opening_matching=matching) for pair in pairs]
        if checkpoint_replay:
            self.cases.append(
                BenchmarkCase(
                    opening=pairs[-1],
                    resumed=pairs[0],
                    opening_matching=matching,
                    resumed_matching=matching,
                )
            )
        if cross_engine_replay:
            self.cases.extend(
                (
                    BenchmarkCase(pairs[-1], opening_matching="rust", label="rust_uninterrupted"),
                    BenchmarkCase(
                        opening=pairs[0],
                        resumed=pairs[-1],
                        opening_matching="python",
                        resumed_matching="rust",
                        label="checkpoint_python_to_rust",
                    ),
                    BenchmarkCase(
                        opening=pairs[-1],
                        resumed=pairs[0],
                        opening_matching="rust",
                        resumed_matching="python",
                        label="checkpoint_rust_to_python",
                    ),
                )
            )

    @staticmethod
    def _digest(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def freeze_inputs(self) -> tuple[dict, dict[str, str]]:
        config = yaml.safe_load(
            (self.source_run / "market_structure.yaml").read_text(encoding="utf-8")
        )
        if not isinstance(config, dict) or not config.get("markets"):
            raise ValueError("Use a resolved run directory containing a nonempty scenario")
        if (config.get("database") or {}).get("driver", "duckdb") != "duckdb":
            raise ValueError("The benchmark requires independent local DuckDB repositories")
        days, ticks = config.get("days", 1), config.get("sim_time")
        if type(days) is not int or days < 1 or type(ticks) is not int or ticks < 1:
            raise ValueError("The scenario must have positive integer days and sim_time")
        if days < 2 and any(case.resumed is not None for case in self.cases):
            raise ValueError(
                "Checkpoint replay needs at least two sessions; use --no-checkpoint-replay"
            )
        history = config.get("historical_prices") or {}
        if history.get("enabled", False):
            if Path(history["path"]) != Path("inputs/historical_ohlcv.csv"):
                raise ValueError("Source run must contain its frozen run-local history")
            original = self.source_run / history["path"]
            if not original.is_file() or not original.stat().st_size:
                raise ValueError("Source run's frozen historical input is missing or empty")
        # No Ikaros preparation, nor remote Greeks fallback, during a matrix.
        greeks = config.get("risk_greeks") or {}
        if greeks.get("enabled", False):
            if str(greeks.get("source", "auto")).lower() == "snowflake":
                raise ValueError(
                    "Use locally reproducible Greeks calibration for a worker benchmark"
                )
            greeks["source"] = "local"
        self.output_dir.mkdir(parents=True, exist_ok=False)
        prepare_run_inputs(config=config, input_dir=self.source_run, run_dir=self.output_dir)
        frozen = self.output_dir / "market_structure.yaml"
        manifest = {str(frozen): self._digest(frozen)}
        history_path = self.output_dir / "inputs" / "historical_ohlcv.csv"
        if history_path.is_file():
            manifest[str(history_path)] = self._digest(history_path)
            config["historical_prices"]["path"] = str(history_path)
        # Reference data are read by the normal repository bootstrap. Detect
        # changes while the matrix is running without mutating the source tree.
        manifest.update(self._reference_digests())
        return config, manifest

    def _reference_digests(self) -> dict[str, str]:
        return {
            str(path): self._digest(path)
            for path in sorted((self.root / "input" / "reference").rglob("*.csv"))
        }

    def verify_inputs(self, *, digests: dict[str, str]) -> None:
        env_file = self.root / ".env"
        if (self._digest(env_file) if env_file.is_file() else None) != self._dotenv_digest:
            raise ValueError(".env changed during worker benchmark")
        actual = {name: self._digest(Path(name)) for name in digests}
        actual.update(self._reference_digests())
        if actual != digests:
            raise ValueError(
                "Frozen scenario, history or reference inputs changed during benchmark"
            )

    def _launch(
        self,
        *,
        args: list[str],
        workers: WorkerCounts,
        matching: str,
        directory: Path,
        log_name: str,
    ) -> float:
        environment = {
            **self.environment,
            "DAEDALUS_AGENT_BACKEND": "auto",
            "DAEDALUS_AGENT_WORKERS": str(workers.agents),
            "DAEDALUS_MARKET_BACKEND": "auto",
            "DAEDALUS_MARKET_WORKERS": str(workers.markets),
            MatchingBackendSpec.ENV: matching,
        }
        command = [sys.executable, "-m", "run.simulation_main", *args]
        started = perf_counter()
        log = directory / log_name
        with log.open("w", encoding="utf-8") as stream:
            if self.sample_memory:
                returncode, memory = ProcessTreeMemory.run(
                    command=command, cwd=self.root, environment=environment, stream=stream
                )
                write_timing(directory / f"{log.stem}_memory.json", memory)
            else:
                result = subprocess.run(
                    command,
                    cwd=self.root,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                returncode = result.returncode
        if returncode:
            raise RuntimeError(f"Simulation exited with {returncode}; see {log}")
        return perf_counter() - started

    @staticmethod
    def _phase_totals(*, directory: Path, days: int, ticks: int) -> dict[str, float]:
        totals = dict.fromkeys(PHASES.values(), 0.0)
        seen: set[tuple[int, str]] = set()
        with (directory / PhaseTimings.FILENAME).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                day, stage = int(row["day"]), row["stage"]
                if day == -1 or stage not in PHASES:
                    continue
                key = (day, stage)
                calls = 1 if stage in ("start_of_day", "end_of_day.total") else ticks
                seconds = float(row["inclusive_seconds"])
                if (
                    key in seen
                    or int(row["calls"]) != calls
                    or not math.isfinite(seconds)
                    or seconds < 0
                ):
                    raise ValueError(f"Invalid phase timing: {directory}, {key}")
                seen.add(key)
                totals[PHASES[stage]] += seconds
        if seen != {(day, phase) for day in range(days) for phase in PHASES}:
            raise ValueError(f"Incomplete phase timing coverage: {directory}")
        if totals["tick_seconds"] <= 0:
            raise ValueError(f"Invalid zero trading duration: {directory}")
        return totals

    @staticmethod
    def _worker_counts(*, directory: Path, days: int, ticks: int) -> tuple[list[int], list[int]]:
        # Count actual spawned workers from diagnostics, not the environment
        # request. Serial execution is represented by 1 effective worker.
        agents, markets = [1] * days, [1] * days
        path = directory / PhaseTimings.WORKER_TICK_FILENAME
        if path.is_file():
            observed: dict[tuple[int, int], set[int]] = {}
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    key = (int(row["day"]), int(row["tick"]))
                    identity = int(row["worker_id"])
                    if (
                        not 0 <= key[0] < days
                        or not 0 <= key[1] < ticks
                        or identity in observed.setdefault(key, set())
                    ):
                        raise ValueError(f"Invalid agent worker timing identity: {path}")
                    observed[key].add(identity)
            for day in {key[0] for key in observed}:
                counts = [len(observed.get((day, tick), ())) for tick in range(ticks)]
                if len(set(counts)) != 1 or counts[0] < 2:
                    raise ValueError(f"Incomplete agent worker timing coverage: {path}, day={day}")
                agents[day] = counts[0]
        path = directory / PhaseTimings.MARKET_IPC_FILENAME
        if path.is_file():
            observed_market: dict[int, dict[str, int]] = {}
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    day, stage = int(row["day"]), row["stage"]
                    requests, remainder = divmod(int(row["requests"]), ticks)
                    if (
                        not 0 <= day < days
                        or stage not in {"preparation", "execution"}
                        or int(row["barriers"]) != ticks
                        or remainder
                        or requests < 2
                        or row["responses"] != row["requests"]
                        or stage in observed_market.setdefault(day, {})
                    ):
                        raise ValueError(f"Invalid market worker timing coverage: {path}")
                    observed_market[day][stage] = requests
            for day, stages in observed_market.items():
                if set(stages) != {"preparation", "execution"} or len(set(stages.values())) != 1:
                    raise ValueError(f"Incomplete market worker timing coverage: {path}, day={day}")
                markets[day] = stages["preparation"]
        return agents, markets

    def _write_rows(self) -> None:
        path = self.output_dir / "worker_matrix.csv"
        tmp = path.with_suffix(".csv.tmp")
        columns = (
            "case",
            "opening_workers",
            "resumed_workers",
            "opening_matching_backend",
            "resumed_matching_backend",
            "matching_backend_by_day",
            "status",
            "wall_seconds",
            *PHASES.values(),
            "tick_speedup",
            "agent_count",
            "agent_workers_by_day",
            "market_workers_by_day",
            *HASH_COLUMNS,
            "accounting_sha256",
            "risk_sha256",
            "risk_rows",
            "risk_status",
            "error",
        )
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        tmp.replace(path)

    def _run_case(
        self,
        *,
        case: BenchmarkCase,
        row: dict,
        directory: Path,
        baseline: Path,
        scenario: Path,
        days: int,
        ticks: int,
        digests: dict[str, str],
    ) -> None:
        args = [str(scenario), "--run-dir", str(directory)]
        pause = days // 2
        if case.resumed is not None:
            args += ["--stop-after-day", str(pause)]
        history = case.matching_history(days=days)
        elapsed = self._launch(
            args=args,
            workers=case.opening,
            matching=case.opening_matching,
            directory=directory,
            log_name="console.log",
        )
        if case.resumed is not None:
            # Prove the opening segment selected the expected engine before
            # launching a fresh interpreter with different deployment settings.
            self._validate_matching_history(directory=directory, expected=history[:pause])
            self.verify_inputs(digests=digests)
            elapsed += self._launch(
                args=["--continue", str(directory)],
                workers=case.resumed,
                matching=case.resumed_matching or case.opening_matching,
                directory=directory,
                log_name="resume_console.log",
            )
        row["matching_backend_by_day"] = "/".join(
            self._validate_matching_history(directory=directory, expected=history)
        )
        self.verify_inputs(digests=digests)
        actual_config = yaml.safe_load(
            (directory / "market_structure.yaml").read_text(encoding="utf-8")
        )
        expected_config = yaml.safe_load(
            (self.output_dir / "market_structure.yaml").read_text(encoding="utf-8")
        )
        if actual_config != expected_config:
            raise ValueError("Resolved run settings differ from the frozen source")
        row["wall_seconds"] = elapsed
        row.update(self._phase_totals(directory=directory, days=days, ticks=ticks))
        agents, markets = self._worker_counts(directory=directory, days=days, ticks=ticks)
        row["agent_workers_by_day"] = "/".join(map(str, agents))
        row["market_workers_by_day"] = "/".join(map(str, markets))
        database = directory / "checkpoints" / f"day_{days:04d}" / "daedalus.duckdb"
        with closing(open_run_database(database)) as connection:
            agent_total, market_rosters = recorded_worker_rosters(connection, days=days)
            row["agent_count"] = agent_total
            if directory == baseline:
                for column, fingerprint in zip(
                    HASH_COLUMNS, fingerprint_market_outcomes(connection), strict=True
                ):
                    row[column] = fingerprint.sha256
        self._validate_worker_counts(
            case=case,
            agents=agents,
            markets=markets,
            agent_total=agent_total,
            market_rosters=market_rosters,
        )
        row["tick_speedup"] = self.rows[0]["tick_seconds"] / row["tick_seconds"]
        self._validate_replay(row=row, directory=directory, baseline=baseline, days=days)

    @staticmethod
    def _validate_matching_history(*, directory: Path, expected: list[str]) -> list[str]:
        manifest_path = directory / "checkpoints" / f"day_{len(expected):04d}" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = manifest.get("matching_backend_by_day")
        if manifest.get("next_day") != len(expected) or actual != expected:
            raise ValueError(
                f"Matching-engine selection disagrees with checkpoint: {manifest_path}"
            )
        return actual

    @staticmethod
    def _validate_worker_counts(
        *,
        case: BenchmarkCase,
        agents: list[int],
        markets: list[int],
        agent_total: int,
        market_rosters: list[int],
    ) -> None:
        expected_market_workers = 1
        pause = len(market_rosters) // 2
        for day, active_venues in enumerate(market_rosters):
            requested = case.resumed if case.resumed is not None and day >= pause else case.opening
            # Market processes persist across sessions even if a derivative
            # expires; recreate on resume or after the roster becomes empty.
            if day == 0 or (case.resumed is not None and day == pause) or not active_venues:
                expected_market_workers = 1
            if expected_market_workers == 1 and active_venues:
                expected_market_workers = min(requested.markets, active_venues)
            if (
                agents[day] != max(1, min(requested.agents, agent_total))
                or markets[day] != expected_market_workers
            ):
                raise ValueError(f"Worker coverage disagrees with active roster on day {day}")

    def _validate_replay(self, *, row: dict, directory: Path, baseline: Path, days: int) -> None:
        if directory == baseline:
            audit = directory / AccountingReports.FILENAME
            row["accounting_sha256"] = AccountingReports.verify_replay(
                baseline=audit, candidate=audit, expected_days=days
            )
            try:
                risk = fingerprint_run_risk(directory)
            except RiskReplayError as exc:
                row["risk_status"] = "INVALID"
                (directory / "risk_validation.txt").write_text(str(exc) + "\n", encoding="utf-8")
                raise
            row["risk_sha256"] = risk.sha256
            row["risk_rows"] = risk.rows
            row["risk_status"] = "REFERENCE"
            (directory / "risk_validation.txt").write_text(str(risk) + "\n", encoding="utf-8")
            row["status"] = "REFERENCE"
            return
        report = directory / "replay_validation.txt"
        try:
            comparison = compare_runs(baseline, directory, mode="replay", require_full_replay=True)
        except RiskReplayError as exc:
            row["risk_status"] = "INVALID"
            report.write_text(str(exc) + "\n", encoding="utf-8")
            raise
        report.write_text(str(comparison) + "\n", encoding="utf-8")
        for column, left, right in zip(
            HASH_COLUMNS,
            comparison.baseline_hashes,
            comparison.candidate_hashes,
            strict=True,
        ):
            self.rows[0][column], row[column] = left.sha256, right.sha256
        if comparison.risk is None:
            raise ValueError("Strict replay did not validate risk")
        row["risk_sha256"] = comparison.risk.candidate.sha256
        row["risk_rows"] = comparison.risk.candidate.rows
        row["risk_status"] = "MATCH" if comparison.risk.matches else "DIFFERENT"
        row["accounting_sha256"] = comparison.accounting_sha256
        if not comparison.passed or comparison.accounting_sha256 is None:
            raise ValueError(f"Economic or risk replay differs: {report}")
        row["status"] = "PASS"

    def run(self) -> None:
        config, digests = self.freeze_inputs()
        days, ticks = config.get("days", 1), config["sim_time"]
        manifest = {
            "status": "RUNNING",
            "source_run": str(self.source_run),
            "input_sha256": digests,
            "cases": [
                {
                    "case": case.name,
                    "opening": str(case.opening),
                    "resumed": str(case.resumed) if case.resumed else None,
                    "opening_matching_backend": case.opening_matching,
                    "resumed_matching_backend": case.resumed_matching,
                }
                for case in self.cases
            ],
            "checkpoint_after_day": days // 2 if self.cases[-1].resumed else None,
            "profile": True,
            "native_profile": self.environment.get("DAEDALUS_PROFILE_NATIVE", "false"),
            "sample_memory": self.sample_memory,
            "public_observation_transport": self.environment.get(
                "DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT", "auto"
            )
            .strip()
            .lower(),
            "matching_backend": self.cases[0].opening_matching,
            "cross_engine_replay": self.cross_engine_replay,
            "eod_mode": self.environment.get("DAEDALUS_EOD_MODE", "optimized").strip().lower(),
            "reconcile_accounting": True,
        }
        manifest_path = self.output_dir / "benchmark_manifest.json"
        write_timing(manifest_path, manifest)
        self.rows = [
            {
                "case": case.name,
                "opening_workers": str(case.opening),
                "resumed_workers": str(case.resumed) if case.resumed else "",
                "opening_matching_backend": case.opening_matching,
                "resumed_matching_backend": case.resumed_matching or "",
                "status": "PENDING",
            }
            for case in self.cases
        ]
        self._write_rows()
        baseline = self.output_dir / self.cases[0].name
        try:
            # The normal CLI accepts only input/ scenarios. Keep the temporary
            # resolved YAML there, with an absolute path to the frozen history.
            with TemporaryDirectory(prefix="worker_benchmark_", dir=self.root / "input") as temp:
                scenario = Path(temp) / "scenario.yaml"
                scenario.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
                scenario_digest = self._digest(scenario)
                for case, row in zip(self.cases, self.rows, strict=True):
                    row["status"] = "RUNNING"
                    self._write_rows()
                    directory = self.output_dir / case.name
                    directory.mkdir()
                    print(
                        f"Worker benchmark: {case.name} ({case.opening}, {case.opening_matching})",
                        flush=True,
                    )
                    self.verify_inputs(digests=digests)
                    if self._digest(scenario) != scenario_digest:
                        raise ValueError("Resolved benchmark scenario changed")
                    self._run_case(
                        case=case,
                        row=row,
                        directory=directory,
                        baseline=baseline,
                        scenario=scenario,
                        days=days,
                        ticks=ticks,
                        digests=digests,
                    )
                    self._write_rows()
            manifest["status"] = "PASS"
        except BaseException as exc:
            for row in self.rows:
                if row["status"] == "RUNNING":
                    row.update(status="FAIL", error=str(exc))
            self._write_rows()
            manifest.update(status="FAIL", error=str(exc))
            raise
        finally:
            write_timing(manifest_path, manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_run", type=Path, help="Existing run with resolved YAML and frozen inputs"
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for all matrix runs")
    parser.add_argument(
        "--pairs",
        nargs="+",
        type=WorkerCounts.parse,
        default=[WorkerCounts.parse(value) for value in DEFAULT_PAIRS],
    )
    parser.add_argument(
        "--no-checkpoint-replay", action="store_true", help="Skip the EoD pause/resume case"
    )
    parser.add_argument(
        "--cross-engine-replay",
        action="store_true",
        help="Add Rust control and Python-to-Rust / Rust-to-Python EoD replays "
        "(always use a Python reference)",
    )
    args = parser.parse_args(argv)
    output = args.output_dir or ROOT / "output" / datetime.now().strftime(
        "worker_benchmark_%Y%m%d_%H%M%S_%f"
    )
    try:
        benchmark = WorkerBenchmark(
            root=ROOT,
            source_run=args.source_run,
            output_dir=output,
            pairs=tuple(args.pairs),
            checkpoint_replay=not args.no_checkpoint_replay,
            cross_engine_replay=args.cross_engine_replay,
        )
        benchmark.run()
    except Exception as exc:
        print(f"Worker benchmark FAILED: {exc}", file=sys.stderr)
        return 2
    print(f"Worker benchmark PASS: {output.resolve() / 'worker_matrix.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
