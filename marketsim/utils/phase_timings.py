"""Optional, run-local wall-clock diagnostics, independent of simulation state.

Timings are inclusive and exclusive (directly timed children subtracted).
They are never used as logical time, RNG input, or strategy observations.
"""

from __future__ import annotations

import csv
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns


@dataclass(slots=True)
class _TimingStats:
    calls: int = 0
    elapsed_ns: int = 0
    exclusive_ns: int = 0
    max_ns: int = 0

    def add(self, elapsed_ns: int, child_ns: int) -> None:
        self.calls += 1
        self.elapsed_ns += elapsed_ns
        self.exclusive_ns += max(0, elapsed_ns - child_ns)
        self.max_ns = max(self.max_ns, elapsed_ns)


class PhaseTimings:
    """A single sequential simulator's bounded timing accumulator.

    No file handles, locks, live agents or markets are retained. The accumulator
    is checkpoint-serializable. Each completed day is persisted independently
    of the simulation database, with one row per named timed operation.
    """

    ENV_VAR = "DAEDALUS_PROFILE_PHASES"
    FILENAME = "phase_timings.csv"
    COLUMNS = (
        "day",
        "stage",
        "calls",
        "inclusive_seconds",
        "exclusive_seconds",
        "mean_ms",
        "max_ms",
    )

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self.day: int | None = None
        self._stats: dict[str, _TimingStats] = {}
        self._children: list[int] = []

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
        self._children.append(0)
        start = perf_counter_ns()
        try:
            yield
        finally:
            elapsed = perf_counter_ns() - start
            children = self._children.pop()
            if self._children:
                self._children[-1] += elapsed
            stats = self._stats.get(stage)
            if stats is None:
                stats = self._stats[stage] = _TimingStats()
            stats.add(elapsed, children)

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
                if tuple(reader.fieldnames or ()) != self.COLUMNS:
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
