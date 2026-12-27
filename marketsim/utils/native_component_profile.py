"""Opt-in function-level CPU diagnostics; never used as simulation inputs."""

from __future__ import annotations

import cProfile
import os
import sysconfig
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import process_time
from types import CodeType


@dataclass(frozen=True, slots=True)
class NativeProfileSettings:
    """Immutable session configuration shared with all spawned workers."""

    every: int
    scopes: frozenset[str]


@dataclass(slots=True)
class _ScopeCoverage:
    total_invocations: int = 0
    sampled_invocations: int = 0


@dataclass(slots=True)
class _FunctionStats:
    calls: int = 0
    self_cpu_seconds: float = 0.0


class NativeComponentProfile:
    """Aggregate exclusive process CPU by execution scope and Python function.

    Retain scalar data only: cProfile objects and code objects must never
    cross a worker boundary or enter a checkpoint. External Python functions
    are grouped, so dependency internals cannot inflate every worker reply.
    """

    ENV_VAR = "DAEDALUS_PROFILE_NATIVE"
    EVERY_ENV_VAR = "DAEDALUS_PROFILE_NATIVE_EVERY"
    SCOPES_ENV_VAR = "DAEDALUS_PROFILE_NATIVE_SCOPES"
    SCOPES = frozenset(
        {
            "coordinator.sod",
            "coordinator.tick",
            "coordinator.eod",
            "agent_worker.decision",
            "market_worker.prepare",
            "market_worker.match",
        }
    )
    SESSION_SCOPES = frozenset({"coordinator.sod", "coordinator.eod"})
    FILENAME = "native_component_timings.csv"
    COVERAGE_FILENAME = "native_component_coverage.csv"
    COVERAGE_COLUMNS = (
        "day",
        "scope",
        "total_invocations",
        "sampled_invocations",
        "sample_every",
        "selected",
    )
    COLUMNS = ("day", "scope", "module", "function", "line", "calls", "self_cpu_seconds")
    SORT_FIELDS = ("scope", "module", "function", "line")
    _ROOT = Path(__file__).resolve().parents[2]
    _STDLIB = Path(sysconfig.get_path("stdlib"))

    def __init__(self, *, settings: NativeProfileSettings) -> None:
        self.settings = settings
        self._coverage: dict[str, _ScopeCoverage] = {}
        self._stats: dict[tuple[str, str, str, int], _FunctionStats] = {}

    @classmethod
    def requested(cls) -> bool:
        raw = os.environ.get(cls.ENV_VAR, "false").strip().lower()
        if raw not in {"1", "true", "yes", "on", "0", "false", "no", "off", ""}:
            raise ValueError(f"{cls.ENV_VAR} must be a boolean")
        return raw in {"1", "true", "yes", "on"}

    @classmethod
    def settings_from_environment(cls) -> NativeProfileSettings:
        """Read settings only when native profiling is requested."""
        raw_every = os.environ.get(cls.EVERY_ENV_VAR, "1")
        try:
            every = int(raw_every)
        except ValueError as exc:
            raise ValueError(f"{cls.EVERY_ENV_VAR} must be a positive integer") from exc
        if every < 1:
            raise ValueError(f"{cls.EVERY_ENV_VAR} must be a positive integer")
        raw_scopes = os.environ.get(cls.SCOPES_ENV_VAR, "all").strip()
        scopes = (
            cls.SCOPES
            if raw_scopes == "all"
            else frozenset(scope.strip() for scope in raw_scopes.split(","))
        )
        if not scopes or not scopes.issubset(cls.SCOPES):
            raise ValueError(
                f"{cls.SCOPES_ENV_VAR} must be 'all' or comma-separated scopes: "
                + ", ".join(sorted(cls.SCOPES))
            )
        return NativeProfileSettings(every=every, scopes=scopes)

    @classmethod
    def _identity(cls, *, code: CodeType | str) -> tuple[str, str, int]:
        if isinstance(code, str):
            # In particular, retain individual C builtins (heapq, pickle, etc.).
            return ("<builtin>", code, 0)
        absolute = Path(os.path.abspath(code.co_filename))
        try:
            path = absolute.relative_to(cls._ROOT)
        except ValueError:
            pass
        else:
            if path.parts and path.parts[0] in ("marketsim", "run"):
                return (path.as_posix(), code.co_qualname, code.co_firstlineno)
        # Bound external detail by package rather than by individual function;
        # e.g. distinguish SciPy optimization from pandas or DuckDB work.
        for marker in ("site-packages", "dist-packages"):
            if marker in absolute.parts:
                index = absolute.parts.index(marker) + 1
                if index < len(absolute.parts):
                    return (f"<external:{absolute.parts[index]}>", "<Python functions>", 0)
        try:
            stdlib = absolute.relative_to(cls._STDLIB)
        except ValueError:
            return ("<external>", "<Python functions>", 0)
        return (f"<stdlib:{stdlib.parts[0]}>", "<Python functions>", 0)

    def capture(self, *, scope: str, tick: int | None = None) -> AbstractContextManager[None]:
        """Sample logical ticks, not process-local request counters.

        Session scopes are sampled every day when selected. Worker accumulators
        are recreated per request, so the tick must come from the request.
        """
        if scope not in self.SCOPES:
            raise ValueError(f"Unknown native profiling scope: {scope}")
        session_scope = scope in self.SESSION_SCOPES
        if (session_scope and tick is not None) or (
            not session_scope and (tick is None or tick < 0)
        ):
            raise ValueError(f"Invalid native profiling tick for {scope}: {tick}")
        coverage = self._coverage.setdefault(scope, _ScopeCoverage())
        coverage.total_invocations += 1
        if scope not in self.settings.scopes or (
            tick is not None and tick % self.settings.every != 0
        ):
            return nullcontext()
        coverage.sampled_invocations += 1
        return self._capture(scope=scope)

    @contextmanager
    def _capture(self, *, scope: str) -> Iterator[None]:
        # Scopes must be disjoint within each process. Child worker scopes run
        # in their own processes, not nested in the coordinator's profiler.
        profiler = cProfile.Profile(timer=process_time)
        profiler.enable()
        try:
            yield
        finally:
            profiler.disable()
            for entry in profiler.getstats():
                key = (scope, *self._identity(code=entry.code))
                stats = self._stats.setdefault(key, _FunctionStats())
                stats.calls += entry.callcount
                stats.self_cpu_seconds += max(0.0, entry.inlinetime)

    def clear(self) -> None:
        self._stats.clear()
        self._coverage.clear()

    def merge(self, *, worker: NativeComponentProfile) -> None:
        if self.settings != worker.settings:
            raise ValueError("Worker native profiling settings disagree")
        for scope, source_coverage in worker._coverage.items():
            coverage = self._coverage.setdefault(scope, _ScopeCoverage())
            coverage.total_invocations += source_coverage.total_invocations
            coverage.sampled_invocations += source_coverage.sampled_invocations
        for key, source in worker._stats.items():
            target = self._stats.setdefault(key, _FunctionStats())
            target.calls += source.calls
            target.self_cpu_seconds += source.self_cpu_seconds

    def coverage_rows(self, *, day: int) -> list[dict]:
        return [
            {
                "day": day,
                "scope": scope,
                "total_invocations": coverage.total_invocations,
                "sampled_invocations": coverage.sampled_invocations,
                "sample_every": 1 if scope in self.SESSION_SCOPES else self.settings.every,
                "selected": int(scope in self.settings.scopes),
            }
            for scope, coverage in sorted(self._coverage.items())
        ]

    def rows(self, *, day: int) -> list[dict]:
        return [
            {
                "day": day,
                "scope": scope,
                "module": module,
                "function": function,
                "line": line,
                "calls": stats.calls,
                "self_cpu_seconds": f"{stats.self_cpu_seconds:.9f}",
            }
            for (scope, module, function, line), stats in sorted(self._stats.items())
        ]
