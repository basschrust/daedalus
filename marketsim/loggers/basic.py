"""Actor-local Loguru sinks, with explicit ownership and lifetime."""

from __future__ import annotations

import sys
import weakref
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent
    from marketsim.market.instruments.security import Security

# Preserve ordinary CLI output and other application-installed handlers.
terminal = sys.stdout
try:
    logger.remove(0)  # Only Loguru's default stderr sink, never other handlers.
except ValueError:
    pass


class SubjectLogger:
    """Own one file sink, scoped to this actor instance rather than its numeric ID.

    The token and handler are diagnostic runtime state, never economic state.
    The filter must not retain the actor or this wrapper: doing so prevents
    finalization when a standalone participant goes out of scope.
    """

    # A GC finalizer may run while Loguru owns its non-reentrant core lock.
    # It must only enqueue the retired handler, never call Loguru. CPython's
    # SimpleQueue.put is reentrant, including from weakref callbacks.
    _retired_handlers: SimpleQueue[int] = SimpleQueue()

    def __init__(self, *, path: Path | None, subject: str, subject_id: int) -> None:
        self.release_retired()
        token = object()
        self._logger = logger.bind(**{subject: subject_id}, _daedalus_log_owner=token)
        self._finalizer: weakref.finalize | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = logger.add(
                path,
                format="{elapsed} | {message}",
                level="DEBUG",
                filter=lambda record: record["extra"].get("_daedalus_log_owner") is token,
            )
            self._finalizer = weakref.finalize(self, self._retired_handlers.put, handler)

    @classmethod
    def release_retired(cls) -> None:
        """Remove abandoned sinks at an ordinary application lifecycle boundary.

        Explicit close also drains this queue. Never call this method from a
        GC callback or Loguru callback. Remaining sinks at process shutdown
        are handled by Loguru's own shutdown cleanup.
        """
        while True:
            try:
                handler = cls._retired_handlers.get_nowait()
            except Empty:
                return
            cls._remove_handler(handler)

    @staticmethod
    def _remove_handler(handler: int) -> None:
        try:
            logger.remove(handler)
        except ValueError:
            # An embedding application may already have removed this sink.
            pass

    @property
    def has_open_sink(self) -> bool:
        return self._finalizer is not None and self._finalizer.alive

    def close(self) -> None:
        """Release this sink synchronously and drain previously retired ones."""
        if self._finalizer is not None:
            self._finalizer()
        self.release_retired()

    def __getattr__(self, name: str) -> Any:
        # Preserve Loguru's formatting, call-site attribution, and public
        # logging methods (including brace-formatted debug from HBL).
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._logger, name)

    @staticmethod
    def close_actor(*, actor: object) -> None:
        """Mocks, worker log buffers and detached checkpoints have no file sink."""
        owned = getattr(actor, "logger", None)
        if isinstance(owned, SubjectLogger):
            owned.close()


def setup_market_logger(*, market: Security, output_dir: Path | str = "tmp") -> SubjectLogger:
    path = (
        None
        if output_dir == "tmp"
        else Path(output_dir) / "market_logs" / f"market_{market.asset_id}_{market.short_name}.log"
    )
    return SubjectLogger(path=path, subject="market_id", subject_id=market.asset_id)


def setup_agent_logger(*, agent: Agent, output_dir: Path | str = "tmp") -> SubjectLogger:
    path = (
        None
        if output_dir == "tmp"
        else Path(output_dir) / "agent_logs" / f"agent_{agent.agent_id}_{agent.group}.log"
    )
    return SubjectLogger(path=path, subject="agent_id", subject_id=agent.agent_id)


class StreamToLogger:
    """Optional explicit adapter; never installed globally during module import."""

    def write(self, log: str) -> None:
        log = log.strip()
        if log:
            logger.info(log)

    def flush(self) -> None:
        pass
