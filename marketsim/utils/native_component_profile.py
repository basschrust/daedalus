"""Opt-in function-level CPU diagnostics; never used as simulation inputs."""

from __future__ import annotations

import cProfile
import os
import sysconfig
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import process_time
from types import CodeType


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
    FILENAME = "native_component_timings.csv"
    COLUMNS = ("day", "scope", "module", "function", "line", "calls", "self_cpu_seconds")
    SORT_FIELDS = ("scope", "module", "function", "line")
    _ROOT = Path(__file__).resolve().parents[2]
    _STDLIB = Path(sysconfig.get_path("stdlib"))

    def __init__(self) -> None:
        self._stats: dict[tuple[str, str, str, int], _FunctionStats] = {}

    @classmethod
    def requested(cls) -> bool:
        raw = os.environ.get(cls.ENV_VAR, "false").strip().lower()
        if raw not in {"1", "true", "yes", "on", "0", "false", "no", "off", ""}:
            raise ValueError(f"{cls.ENV_VAR} must be a boolean")
        return raw in {"1", "true", "yes", "on"}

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

    @contextmanager
    def capture(self, *, scope: str) -> Iterator[None]:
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

    def merge(self, *, worker: NativeComponentProfile) -> None:
        for key, source in worker._stats.items():
            target = self._stats.setdefault(key, _FunctionStats())
            target.calls += source.calls
            target.self_cpu_seconds += source.self_cpu_seconds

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
