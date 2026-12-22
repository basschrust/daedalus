"""Shared logical tick coordinates, independent of agents and markets."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from marketsim.utils.seed import logical_event_index

_logical_time: ContextVar[tuple[int, int] | None] = ContextVar(
    "daedalus_logical_time", default=None
)


def current_logical_time() -> tuple[int, int] | None:
    """Return the immutable dispatch coordinates, or None outside a tick."""
    return _logical_time.get()


@contextmanager
def logical_tick(*, day: int, tick: int) -> Iterator[None]:
    """Bind a logical event clock for one execution scope (also in workers)."""
    logical_event_index(day, tick)  # validate before changing context
    token = _logical_time.set((day, tick))
    try:
        yield
    finally:
        _logical_time.reset(token)
