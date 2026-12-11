"""Monotonic IDs isolated to the active simulation context.

A Simulator owns its IdGenerator. ContextVar connects legacy allocation call
sites (including replacement orders) without changing their public signatures.
Standalone objects keep a legacy allocator for existing unit fixtures.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Iterator


class IdGenerator:
    def __init__(self) -> None:
        self._next_id = 0

    def next(self) -> int:
        value = self._next_id
        self._next_id += 1
        return value

    def peek_next_id(self) -> int:
        return self._next_id

    def restore_next_id(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise ValueError("next ID must be a nonnegative integer")
        self._next_id = value


_active: ContextVar[IdGenerator | None] = ContextVar("daedalus_id_generator", default=None)
_legacy = IdGenerator()


class _ActiveIdGenerator:
    """Backward-compatible API; routes production calls to the current run."""

    @staticmethod
    def _owner() -> IdGenerator:
        return _active.get() or _legacy

    def next(self) -> int:
        return self._owner().next()

    def peek_next_id(self) -> int:
        return self._owner().peek_next_id()

    def restore_next_id(self, value: int) -> None:
        self._owner().restore_next_id(value)


id_generator = _ActiveIdGenerator()


@contextmanager
def use_id_generator(generator: IdGenerator) -> Iterator[None]:
    token = _active.set(generator)
    try:
        yield
    finally:
        _active.reset(token)


def initialize_simulation_ids(method):
    """Create the allocator before the Simulator constructor creates markets."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self.id_generator = IdGenerator()
        with use_id_generator(self.id_generator):
            return method(self, *args, **kwargs)

    return wrapped


def simulation_ids(method):
    """Run one simulator method with its own allocator, including on threads."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        # Tests may invoke Simulator methods on __new__ objects or lightweight
        # stand-ins without running Simulator.__init__. Keep those methods
        # callable without binding an unrelated allocator. Real simulators
        # always receive their allocator from initialize_simulation_ids.
        generator = getattr(self, "id_generator", None)
        if generator is None:
            return method(self, *args, **kwargs)
        with use_id_generator(generator):
            return method(self, *args, **kwargs)

    return wrapped
