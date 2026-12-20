"""Optional, run-local wall-clock and process CPU diagnostics, independent of simulation state.

Timings are inclusive and exclusive (directly timed children subtracted).
They are never used as logical time, RNG input, or strategy observations.
"""

from __future__ import annotations

import csv
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns, process_time_ns


@dataclass(slots=True)
class _TimingStats:
    calls: int = 0
    elapsed_ns: int = 0
    exclusive_ns: int = 0
    max_ns: int = 0
    cpu_ns: int = 0
    cpu_exclusive_ns: int = 0
    cpu_max_ns: int = 0

    def add(self, *, elapsed_ns: int, child_ns: int, cpu_ns: int, child_cpu_ns: int) -> None:
        self.calls += 1
        self.elapsed_ns += elapsed_ns
        self.exclusive_ns += max(0, elapsed_ns - child_ns)
        self.max_ns = max(self.max_ns, elapsed_ns)
        self.cpu_ns += cpu_ns
        self.cpu_exclusive_ns += max(0, cpu_ns - child_cpu_ns)
        self.cpu_max_ns = max(self.cpu_max_ns, cpu_ns)


class PhaseTimings:
    """A single sequential simulator's bounded timing accumulator.

    No file handles, locks, live agents or markets are retained. The accumulator
    is checkpoint-serializable. Each completed day is persisted independently
    of the simulation database, with one row per named timed operation.
    """

    ENV_VAR = "DAEDALUS_PROFILE_PHASES"
    FILENAME = "phase_timings.csv"
    LEGACY_COLUMNS = (
        "day",
        "stage",
        "calls",
        "inclusive_seconds",
        "exclusive_seconds",
        "mean_ms",
        "max_ms",
    )
    COLUMNS = LEGACY_COLUMNS + (
        "cpu_inclusive_seconds",
        "cpu_exclusive_seconds",
        "cpu_mean_ms",
        "cpu_max_ms",
    )

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self.day: int | None = None
        self._stats: dict[str, _TimingStats] = {}
        self._children: list[tuple[int, int]] = []

    @classmethod
    def for_simulator(cls, simulator, *, refresh: bool = False) -> PhaseTimings:
        timings = getattr(simulator, "_phase_timings", None)
        if refresh or not isinstance(timings, cls):
            raw = os.environ.get(cls.ENV_VAR, "false").strip().lower()
            if raw not in {"1", "true", "yes", "on", "0", "false", "no", "off", ""}:
                raise ValueError(f"{cls.ENV_VAR} must be a boolean")
            timings = cls(enabled=raw in {"1", "true", "yes", "on"})
            simulator._phase_timings = timings
        return timings

    def begin_day(self, day: int) -> None:
        if self._children:
            raise RuntimeError("Cannot reset timings inside a measured operation")
        self.day = day
        self._stats.clear()

    def measure(self, stage: str):
        return self._measure(stage) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, stage: str):
        self._children.append((0, 0))
        start = perf_counter_ns()
        cpu_start = process_time_ns()
        try:
            yield
        finally:
            cpu = process_time_ns() - cpu_start
            elapsed = perf_counter_ns() - start
            children, child_cpu = self._children.pop()
            if self._children:
                parent_wall, parent_cpu = self._children[-1]
                self._children[-1] = (parent_wall + elapsed, parent_cpu + cpu)
            stats = self._stats.get(stage)
            if stats is None:
                stats = self._stats[stage] = _TimingStats()
            stats.add(
                elapsed_ns=elapsed,
                child_ns=children,
                cpu_ns=cpu,
                child_cpu_ns=child_cpu,
            )

    def merge_worker(self, *, worker: PhaseTimings) -> None:
        """Aggregate worker timings without adding overlapping time to the parent phase."""
        if not self.enabled or not worker.enabled:
            return
        if self.day != worker.day or worker._children:
            raise ValueError("Worker timings must belong to the current completed tick")
        for stage, source in worker._stats.items():
            target = self._stats.setdefault(stage, _TimingStats())
            target.calls += source.calls
            target.elapsed_ns += source.elapsed_ns
            target.exclusive_ns += source.exclusive_ns
            target.max_ns = max(target.max_ns, source.max_ns)
            target.cpu_ns += source.cpu_ns
            target.cpu_exclusive_ns += source.cpu_exclusive_ns
            target.cpu_max_ns = max(target.cpu_max_ns, source.cpu_max_ns)

    def rows(self) -> list[dict]:
        return [
            {
                "day": self.day,
                "stage": stage,
                "calls": stats.calls,
                "inclusive_seconds": f"{stats.elapsed_ns / 1e9:.9f}",
                "exclusive_seconds": f"{stats.exclusive_ns / 1e9:.9f}",
                "mean_ms": f"{stats.elapsed_ns / stats.calls / 1e6:.6f}",
                "max_ms": f"{stats.max_ns / 1e6:.6f}",
                "cpu_inclusive_seconds": f"{stats.cpu_ns / 1e9:.9f}",
                "cpu_exclusive_seconds": f"{stats.cpu_exclusive_ns / 1e9:.9f}",
                "cpu_mean_ms": f"{stats.cpu_ns / stats.calls / 1e6:.6f}",
                "cpu_max_ms": f"{stats.cpu_max_ns / 1e6:.6f}",
            }
            for stage, stats in sorted(self._stats.items())
        ]

    def persist(self, simulator) -> None:
        """Diagnostics must not stop trading if a report is locked or unwritable."""
        if not self.enabled:
            return
        try:
            self.flush(simulator.output_dir)
        except (OSError, ValueError) as exc:
            simulator.logger.warning(f"Could not write phase timings: {exc}")

    def flush(self, output_dir: Path | str) -> None:
        """Replace this day's diagnostics atomically; preserve earlier days.

        Day -1 denotes finalization. A retried/replayed day replaces its own
        previous rows instead of appending duplicate measurements.
        """
        if not self.enabled or not self._stats:
            return
        if self.day is None or self._children:
            raise RuntimeError("Timing flush requires a completed measurement boundary")
        path = Path(output_dir) / self.FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) not in (self.COLUMNS, self.LEGACY_COLUMNS):
                    raise ValueError(f"Incompatible timing CSV schema: {path}")
                previous = [row for row in reader if int(row["day"]) != self.day]
        rows = previous + self.rows()
        rows.sort(key=lambda row: (int(row["day"]) == -1, int(row["day"]), row["stage"]))
        temp = path.with_suffix(".csv.tmp")
        try:
            with temp.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp, path)
        finally:
            # Do not let cleanup hide the original write/replace error.
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
