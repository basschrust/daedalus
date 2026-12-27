"""Optional, run-local wall-clock and process CPU diagnostics, independent of simulation state.

Timings are inclusive and exclusive (directly timed children subtracted).
They are never used as logical time, RNG input, or strategy observations.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from marketsim.utils.native_component_profile import NativeComponentProfile, NativeProfileSettings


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

    MARKET_IPC_FILENAME = "market_ipc_timings.csv"
    MARKET_IPC_COLUMNS = (
        "day",
        "stage",
        "barriers",
        "requests",
        "request_bytes",
        "responses",
        "response_bytes",
        "market_replies",
        "full_order_records",
        "upsert_records",
        "removed_ids",
        "unchanged_replies",
    )
    DECISION_IPC_FILENAME = "decision_ipc_timings.csv"
    DECISION_IPC_COLUMNS = (
        "day",
        "transport",
        "barriers",
        "requests",
        "public_payload_bytes",
        "pipe_public_payload_bytes",
        "shared_public_payload_bytes",
        "avoided_pipe_public_payload_bytes",
        "request_bytes",
        "shared_capacity_peak_bytes",
    )
    WORKER_FILENAME = "worker_timings.csv"
    WORKER_TICK_FILENAME = "worker_tick_timings.csv"
    WORKER_COLUMNS = (
        "day",
        "worker_id",
        "pid",
        "agent_count",
        "agent_classes",
        "agent_ids",
    ) + COLUMNS[1:]
    WORKER_TICK_COLUMNS = (
        "day",
        "tick",
        "worker_id",
        "pid",
        "agent_count",
        "request_bytes",
        "response_bytes",
        "dispatch_start_ms",
        "request_send_start_ms",
        "request_send_end_ms",
        "request_received_ms",
        "worker_compute_start_ms",
        "worker_compute_end_ms",
        "response_encoded_ms",
        "response_sent_ms",
        "receive_start_ms",
        "response_received_ms",
        "response_decoded_ms",
        "diagnostics_received_ms",
        "barrier_end_ms",
        "private_delta_ms",
        "request_encode_ms",
        "request_decode_ms",
        "worker_compute_ms",
        "worker_compute_cpu_ms",
        "strategy_ms",
        "strategy_cpu_ms",
        "response_encode_ms",
        "response_send_ms",
        "response_recv_ms",
        "response_decode_ms",
        "completion_gap_ms",
    )
    # Only active inside a coordinator report call. Keep report APIs unchanged,
    # including subclass overrides and standalone report generation.
    _report_context: ContextVar[tuple[PhaseTimings, str] | None] = ContextVar(
        "phase_timing_report_context", default=None
    )

    def __init__(
        self, *, enabled: bool = False, native_settings: NativeProfileSettings | None = None
    ) -> None:
        self.enabled = enabled
        self.day: int | None = None
        self._native = (
            NativeComponentProfile(settings=native_settings)
            if enabled and native_settings is not None
            else None
        )
        self._stats: dict[str, _TimingStats] = {}
        self._children: list[tuple[int, int]] = []
        self._worker_stats: dict[int, tuple[int, tuple[tuple[int, str], ...], PhaseTimings]] = {}
        self._worker_ticks: list[dict[str, int | float]] = []
        self._market_traffic: dict[str, dict[str, int]] = {}
        self._decision_traffic: dict[str, dict[str, int]] = {}

    def __getstate__(self) -> dict:
        state = vars(self).copy()
        # Persisted CSVs are the durable diagnostics; do not copy worker rows
        # into checkpoint snapshots or response packets.
        state["_worker_stats"] = {}
        state["_worker_ticks"] = []
        state["_market_traffic"] = {}
        state["_decision_traffic"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Checkpoints from before 4.f.5b lack these diagnostic-only fields.
        self.__dict__.setdefault("_worker_stats", {})
        self.__dict__.setdefault("_worker_ticks", [])
        self.__dict__.setdefault("_market_traffic", {})
        self.__dict__.setdefault("_decision_traffic", {})
        self.__dict__.setdefault("_native", None)

    @classmethod
    def for_simulator(cls, simulator, *, refresh: bool = False) -> PhaseTimings:
        timings = getattr(simulator, "_phase_timings", None)
        if refresh or not isinstance(timings, cls):
            raw = os.environ.get(cls.ENV_VAR, "false").strip().lower()
            if raw not in {"1", "true", "yes", "on", "0", "false", "no", "off", ""}:
                raise ValueError(f"{cls.ENV_VAR} must be a boolean")
            enabled = raw in {"1", "true", "yes", "on"}
            native_requested = NativeComponentProfile.requested()
            if not enabled and native_requested:
                raise ValueError(f"{NativeComponentProfile.ENV_VAR} requires {cls.ENV_VAR}=true")
            timings = cls(
                enabled=enabled,
                native_settings=(
                    NativeComponentProfile.settings_from_environment() if native_requested else None
                ),
            )
            simulator._phase_timings = timings
        return timings

    def begin_day(self, day: int) -> None:
        if self._children:
            raise RuntimeError("Cannot reset timings inside a measured operation")
        self.day = day
        self._stats.clear()
        if self._native is not None:
            self._native.clear()
        self._worker_stats = {}
        self._worker_ticks = []
        self._market_traffic = {}
        self._decision_traffic = {}

    @contextmanager
    def reporting(self, prefix: str) -> Iterator[None]:
        """Scope report internals to this accumulator without retaining actor references."""
        token = self._report_context.set((self, prefix) if self.enabled else None)
        try:
            yield
        finally:
            self._report_context.reset(token)

    @classmethod
    def report_measure(cls, stage: str) -> AbstractContextManager[None]:
        report = cls._report_context.get()
        return report[0].measure(f"{report[1]}.{stage}") if report else nullcontext()

    @property
    def native_settings(self) -> NativeProfileSettings | None:
        """Send the coordinator's session settings, not the worker's environment."""
        return self._native.settings if self._native is not None else None

    def profile_native(
        self, *, scope: str, tick: int | None = None
    ) -> AbstractContextManager[None]:
        """Capture a selected disjoint scope on its logical sampling clock."""
        return (
            self._native.capture(scope=scope, tick=tick)
            if self._native is not None
            else nullcontext()
        )

    def measure(self, stage: str) -> AbstractContextManager[None]:
        return self._measure(stage) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, stage: str) -> Iterator[None]:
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

    def add_sample(self, *, stage: str, elapsed_ns: int, cpu_ns: int) -> None:
        """Record a completed operation measured outside a nested timing scope."""
        if self.enabled:
            self._stats.setdefault(stage, _TimingStats()).add(
                elapsed_ns=elapsed_ns, child_ns=0, cpu_ns=cpu_ns, child_cpu_ns=0
            )

    def duration(self, stage: str) -> tuple[int, int]:
        stats = self._stats.get(stage)
        return (stats.elapsed_ns, stats.cpu_ns) if stats else (0, 0)

    def record_worker(
        self,
        *,
        worker_id: int,
        pid: int,
        members: tuple[tuple[int, str], ...],
        worker: PhaseTimings,
        tick_row: dict[str, int | float],
    ) -> None:
        """Keep per-shard aggregates and a small scalar record per completed tick."""
        if not self.enabled or not worker.enabled:
            return
        if self.day is None or self.day != worker.day or worker._children:
            raise ValueError("Worker timings must belong to the current completed tick")
        if worker_id not in self._worker_stats:
            aggregate = PhaseTimings(enabled=True)
            aggregate.begin_day(self.day)
            self._worker_stats[worker_id] = (pid, members, aggregate)
        recorded_pid, recorded_members, aggregate = self._worker_stats[worker_id]
        if (recorded_pid, recorded_members) != (pid, members):
            raise ValueError("Worker timing membership changed within a session")
        aggregate.merge_worker(worker=worker)
        self._worker_ticks.append(tick_row)

    def record_market_traffic(
        self,
        *,
        stage: str,
        requests: int,
        request_bytes: int,
        responses: int,
        response_bytes: int,
        market_replies: int,
        full_order_records: int,
        upsert_records: int,
        removed_ids: int,
        unchanged_replies: int,
    ) -> None:
        """Daily scalar counters; no order payloads or per-tick logs retained."""
        if not self.enabled:
            return
        if self.day is None:
            raise RuntimeError("Market traffic requires a current day")
        counts = self._market_traffic.setdefault(
            stage, dict.fromkeys(self.MARKET_IPC_COLUMNS[2:], 0)
        )
        for name, value in (
            ("barriers", 1),
            ("requests", requests),
            ("request_bytes", request_bytes),
            ("responses", responses),
            ("response_bytes", response_bytes),
            ("market_replies", market_replies),
            ("full_order_records", full_order_records),
            ("upsert_records", upsert_records),
            ("removed_ids", removed_ids),
            ("unchanged_replies", unchanged_replies),
        ):
            counts[name] += value

    def record_decision_traffic(
        self,
        *,
        transport: str,
        requests: int,
        public_payload_bytes: int,
        request_bytes: int,
        shared_capacity_bytes: int,
    ) -> None:
        """Count actual pipe request bytes separately from public payload copies."""
        if not self.enabled:
            return
        if self.day is None:
            raise RuntimeError("Decision traffic requires a current day")
        if transport not in ("pipe", "shared"):
            raise ValueError("Unknown decision observation transport")
        counts = self._decision_traffic.setdefault(
            transport, dict.fromkeys(self.DECISION_IPC_COLUMNS[2:], 0)
        )
        repeated = public_payload_bytes * requests
        shared = transport == "shared"
        for name, value in (
            ("barriers", 1),
            ("requests", requests),
            ("public_payload_bytes", public_payload_bytes),
            ("pipe_public_payload_bytes", 0 if shared else repeated),
            ("shared_public_payload_bytes", public_payload_bytes if shared else 0),
            ("avoided_pipe_public_payload_bytes", repeated if shared else 0),
            ("request_bytes", request_bytes),
        ):
            counts[name] += value
        counts["shared_capacity_peak_bytes"] = max(
            counts["shared_capacity_peak_bytes"], shared_capacity_bytes
        )

    def decision_traffic_rows(self) -> list[dict]:
        return [
            {"day": self.day, "transport": transport} | counts
            for transport, counts in sorted(self._decision_traffic.items())
        ]

    def market_traffic_rows(self) -> list[dict]:
        return [
            {"day": self.day, "stage": stage} | counts
            for stage, counts in sorted(self._market_traffic.items())
        ]

    def worker_rows(self) -> list[dict]:
        rows = []
        for worker_id, (pid, members, aggregate) in sorted(self._worker_stats.items()):
            classes: dict[str, int] = {}
            for _, name in members:
                classes[name] = classes.get(name, 0) + 1
            metadata = {
                "worker_id": worker_id,
                "pid": pid,
                "agent_count": len(members),
                "agent_classes": json.dumps(classes, sort_keys=True),
                "agent_ids": json.dumps(dict(members)),
            }
            rows.extend(row | metadata for row in aggregate.rows())
        return rows

    def merge_worker(self, *, worker: PhaseTimings) -> None:
        """Aggregate worker timings without adding overlapping time to the parent phase."""
        if not self.enabled or not worker.enabled:
            return
        if self.day != worker.day or worker._children:
            raise ValueError("Worker timings must belong to the current completed tick")
        if self._native is not None and worker._native is not None:
            self._native.merge(worker=worker._native)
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
        output_dir = Path(output_dir)
        files = [(self.FILENAME, self.rows(), self.COLUMNS, ("stage",), self.LEGACY_COLUMNS)]
        if self.day != -1:
            files.append(
                (
                    NativeComponentProfile.FILENAME,
                    self._native.rows(day=self.day) if self._native is not None else [],
                    NativeComponentProfile.COLUMNS,
                    NativeComponentProfile.SORT_FIELDS,
                    None,
                )
            )
            files.extend(
                (
                    (
                        NativeComponentProfile.COVERAGE_FILENAME,
                        (
                            self._native.coverage_rows(day=self.day)
                            if self._native is not None
                            else []
                        ),
                        NativeComponentProfile.COVERAGE_COLUMNS,
                        ("scope",),
                        None,
                    ),
                    (
                        self.DECISION_IPC_FILENAME,
                        self.decision_traffic_rows(),
                        self.DECISION_IPC_COLUMNS,
                        ("transport",),
                        None,
                    ),
                    (
                        self.MARKET_IPC_FILENAME,
                        self.market_traffic_rows(),
                        self.MARKET_IPC_COLUMNS,
                        ("stage",),
                        None,
                    ),
                    (
                        self.WORKER_FILENAME,
                        self.worker_rows(),
                        self.WORKER_COLUMNS,
                        ("worker_id", "stage"),
                        None,
                    ),
                    (
                        self.WORKER_TICK_FILENAME,
                        self._worker_ticks,
                        self.WORKER_TICK_COLUMNS,
                        ("tick", "worker_id"),
                        None,
                    ),
                )
            )
        errors = []
        for name, rows, columns, sort_fields, legacy in files:
            try:
                self._flush_rows(
                    path=output_dir / name,
                    rows=rows,
                    columns=columns,
                    sort_fields=sort_fields,
                    legacy_columns=legacy,
                )
            except (OSError, ValueError) as exc:
                errors.append(exc)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise OSError("; ".join(str(error) for error in errors))

    def _flush_rows(
        self,
        *,
        path: Path,
        rows: list[dict],
        columns: tuple[str, ...],
        sort_fields: tuple[str, ...],
        legacy_columns: tuple[str, ...] | None = None,
    ) -> None:
        if not rows and not path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) not in (columns, legacy_columns):
                    raise ValueError(f"Incompatible timing CSV schema: {path}")
                previous = [row for row in reader if int(row["day"]) != self.day]
        rows = previous + rows
        rows.sort(
            key=lambda row: (
                int(row["day"]) == -1,
                int(row["day"]),
                *(
                    (
                        str(row[field])
                        if field in ("stage", "transport", "scope", "module", "function")
                        else int(row[field])
                    )
                    for field in sort_fields
                ),
            )
        )
        temp = path.with_suffix(".csv.tmp")
        try:
            with temp.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp, path)
        finally:
            # Do not let cleanup hide the original write/replace error.
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
