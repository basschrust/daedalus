"""Non-economic benchmark measurements; no simulation state is modified."""

from __future__ import annotations

import csv
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import IO

from marketsim.utils.phase_timings import PhaseTimings

try:
    import psutil
except ImportError:  # Optional for the benchmark, never a simulation dependency.
    psutil = None


class ProcessTreeMemory:
    """Best-effort sampled aggregate RSS (shared pages may be counted twice)."""

    @staticmethod
    def run(
        *, command: list[str], cwd: Path, environment: dict[str, str], stream: IO[str]
    ) -> tuple[int, dict]:
        kwargs = dict(cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if psutil is None:
            result = subprocess.run(command, **kwargs, check=False)
            return result.returncode, {"status": "UNAVAILABLE", "samples": 0}
        peak = samples = missed = max_processes = 0
        with subprocess.Popen(command, **kwargs) as process:
            try:
                owner = psutil.Process(process.pid)
            except psutil.Error:
                owner = None
                missed += 1
            while process.poll() is None:
                if owner is not None:
                    try:
                        tree = [owner, *owner.children(recursive=True)]
                        rss = sum(member.memory_info().rss for member in tree)
                        peak = max(peak, rss)
                        max_processes = max(max_processes, len(tree))
                        samples += 1
                    except psutil.Error:
                        # Exiting/restarting workers can race a sample; do not
                        # publish a partial tree as a complete measurement.
                        missed += 1
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    continue
        return process.returncode, {
            "status": "PARTIAL" if samples and missed else "OK" if samples else "UNAVAILABLE",
            "samples": samples,
            "missed_samples": missed,
            "sample_interval_seconds": 1.0,
            "peak_tree_rss_bytes": peak if samples else None,
            "max_sampled_processes": max_processes if samples else None,
        }


class SessionDiagnostics:
    """Report all samples; flag outliers without filtering economic comparisons."""

    PHASES = {
        "tick.total": "tick_seconds",
        "decision": "decision_seconds",
        "execution": "execution_seconds",
        "preparation": "preparation_seconds",
        "valuation": "valuation_seconds",
        "start_of_day": "sod_seconds",
        "end_of_day.total": "eod_seconds",
    }
    # Per-worker sums overlap in time; coordinator scopes are reported separately.
    WORKER_COSTS = {
        "private_delta_ms": "agent_private_delta_worker_seconds",
        "request_encode_ms": "agent_request_encode_worker_seconds",
        "request_decode_ms": "agent_request_decode_worker_seconds",
        "response_encode_ms": "agent_response_encode_worker_seconds",
        "response_decode_ms": "agent_response_decode_worker_seconds",
    }
    SERIALIZATION_PHASES = {
        "decision.worker_send.public_encode": "public_encode_seconds",
        "execution.market_worker.request_encode": "market_request_encode_seconds",
        "preparation.market_worker.request_encode": "market_request_encode_seconds",
        "execution.market_worker.response_decode": "market_response_decode_seconds",
        "preparation.market_worker.response_decode": "market_response_decode_seconds",
    }
    # The median of the faster half is robust to a minority of slow sessions.
    # This is a conservative within-run heuristic, not a diagnosis of throttling.
    MIN_SESSIONS = 4
    ANOMALY_RATIO = 2.0

    @staticmethod
    def _number(value: str) -> float:
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid timing/traffic value: {value}")
        return number

    @staticmethod
    def _rows(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    @classmethod
    def read(
        cls, *, directory: Path, days: int, ticks: int, agents: int, agent_workers: list[int]
    ) -> tuple[list[dict], float | None]:
        if min(days, ticks, agents) < 1 or len(agent_workers) != days or min(agent_workers) < 1:
            raise ValueError("Invalid session dimensions")
        result = [
            {
                "day": day,
                "ticks": ticks,
                "agents": agents,
                "strategy_cpu_seconds": 0.0,
                **dict.fromkeys(cls.WORKER_COSTS.values(), 0.0),
                **dict.fromkeys(cls.SERIALIZATION_PHASES.values(), 0.0),
            }
            for day in range(days)
        ]
        finalization = None
        for row in cls._rows(directory / PhaseTimings.FILENAME):
            day, stage = int(row["day"]), row["stage"]
            if day == -1 and stage == "finalization.base":
                finalization = cls._number(row["inclusive_seconds"])
            if stage == "decision.strategy" and 0 <= day < days:
                result[day]["strategy_cpu_seconds"] = cls._number(row["cpu_inclusive_seconds"])
            if stage.startswith("decision.strategy.") and 0 <= day < days:
                strategy = stage.removeprefix("decision.strategy.")
                result[day][f"strategy_cpu_seconds.{strategy}"] = cls._number(
                    row["cpu_inclusive_seconds"]
                )
                result[day][f"strategy_calls.{strategy}"] = int(row["calls"])
            if stage in cls.SERIALIZATION_PHASES and 0 <= day < days:
                result[day][cls.SERIALIZATION_PHASES[stage]] += cls._number(
                    row["inclusive_seconds"]
                )
            if stage in cls.PHASES and 0 <= day < days:
                key = cls.PHASES[stage]
                if key in result[day]:
                    raise ValueError("Duplicate phase timing")
                result[day][key] = cls._number(row["inclusive_seconds"])
                result[day][key.replace("_seconds", "_cpu_seconds")] = cls._number(
                    row["cpu_inclusive_seconds"]
                )
        for day in result:
            if not all(key in day for key in cls.PHASES.values()) or day["tick_seconds"] <= 0:
                raise ValueError("Incomplete session diagnostics")
            day.update(
                tick_ms=day["tick_seconds"] * 1000 / ticks,
                agent_decisions_per_second=agents * ticks / day["decision_seconds"]
                if day["decision_seconds"]
                else None,
                tick_ms_per_agent=day["tick_seconds"] * 1000 / (ticks * agents),
                agent_request_bytes=0,
                agent_response_bytes=0,
                shared_public_payload_bytes=0,
                market_request_bytes=0,
                market_response_bytes=0,
                worker_compute_balance=None,
                worker_barrier_cpu_utilization=None,
                worker_barrier_seconds=None,
                anomaly="",
            )
        worker_ticks: dict[int, dict[int, list[dict[str, str]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in cls._rows(directory / PhaseTimings.WORKER_TICK_FILENAME):
            day, tick = int(row["day"]), int(row["tick"])
            if not 0 <= day < days or not 0 <= tick < ticks:
                raise ValueError("Worker timing outside simulated session")
            worker_ticks[day][tick].append(row)
        for day, expected in enumerate(agent_workers):
            shard_ticks = worker_ticks.get(day, {})
            if expected == 1:
                if shard_ticks:
                    raise ValueError("Unexpected parallel timing on serial session")
                continue
            if len(shard_ticks) != ticks:
                raise ValueError("Missing worker tick measurements")
            compute_sum = critical_sum = cpu_sum = barrier_sum = 0.0
            for shards in shard_ticks.values():
                if (
                    len(shards) != expected
                    or len({row["worker_id"] for row in shards}) != expected
                    or sum(int(row["agent_count"]) for row in shards) != agents
                ):
                    raise ValueError("Worker roster disagrees with participant count")
                compute = [cls._number(row["worker_compute_ms"]) for row in shards]
                compute_sum += sum(compute)
                critical_sum += max(compute)
                cpu_sum += sum(cls._number(row["worker_compute_cpu_ms"]) for row in shards)
                barrier_sum += max(cls._number(row["barrier_end_ms"]) for row in shards)
                for row in shards:
                    result[day]["agent_request_bytes"] += int(row["request_bytes"])
                    result[day]["agent_response_bytes"] += int(row["response_bytes"])
                    for field, column in cls.WORKER_COSTS.items():
                        result[day][column] += cls._number(row[field]) / 1000
            result[day]["worker_compute_balance"] = (
                compute_sum / (expected * critical_sum) if critical_sum else None
            )
            result[day]["worker_barrier_cpu_utilization"] = (
                cpu_sum / (expected * barrier_sum) if barrier_sum else None
            )
            result[day]["worker_barrier_seconds"] = barrier_sum / 1000
        traffic: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
        for row in cls._rows(directory / PhaseTimings.DECISION_IPC_FILENAME):
            day = int(row["day"])
            if not 0 <= day < days:
                raise ValueError("Decision traffic outside simulated session")
            result[day]["shared_public_payload_bytes"] += int(row["shared_public_payload_bytes"])
            for index, key in enumerate(("barriers", "requests", "request_bytes")):
                traffic[day][index] += int(row[key])
        for day, expected in enumerate(agent_workers):
            observed = traffic.get(day, [0, 0, 0])
            required = (
                [ticks, ticks * expected, result[day]["agent_request_bytes"]]
                if expected > 1
                else [0, 0, 0]
            )
            if observed != required:
                raise ValueError("Incomplete or inconsistent decision IPC diagnostics")
        for row in cls._rows(directory / PhaseTimings.MARKET_IPC_FILENAME):
            day = int(row["day"])
            if not 0 <= day < days:
                raise ValueError("Market traffic outside simulated session")
            result[day]["market_request_bytes"] += int(row["request_bytes"])
            result[day]["market_response_bytes"] += int(row["response_bytes"])
        cls.flag_anomalies(result)
        return result, finalization

    @classmethod
    def flag_anomalies(cls, rows: list[dict]) -> None:
        if len(rows) < cls.MIN_SESSIONS:
            return
        # CPU and elapsed times remain raw. Flag only high tick/EoD times; SoD
        # and the first tick can legitimately include initialization costs.
        for key in ("tick_seconds", "eod_seconds"):
            values = sorted(row[key] for row in rows)
            reference = median(values[: max(2, len(values) // 2)])
            if reference <= 0:
                continue
            for row in rows:
                if row[key] > cls.ANOMALY_RATIO * reference:
                    label = "TICK_SLOW" if key == "tick_seconds" else "EOD_SLOW"
                    row["anomaly"] = ";".join(filter(None, (row["anomaly"], label)))
