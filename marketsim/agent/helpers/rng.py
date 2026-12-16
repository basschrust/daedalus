"""Logical-time-addressed agent draws and compatibility for standalone fixtures.

Production dispatch supplies immutable (day, tick) coordinates in a task-local
scope. Every named helper obtains a fresh Philox generator for its event. A
repeated address replays a variate: use a distinct semantic slot for a distinct
same-purpose draw. The scope contains no RNG, draw counter, or actor state.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from marketsim.utils.seed import LogicalTimeStreams, PurposeStreams, logical_event_index

_logical_time: ContextVar[tuple[int, int] | None] = ContextVar(
    "daedalus_logical_time", default=None
)


def current_logical_time() -> tuple[int, int] | None:
    """Return the immutable dispatch coordinates, or None outside a tick."""
    return _logical_time.get()


@contextmanager
def logical_tick(*, day: int, tick: int):
    """Bind a logical event clock for one execution scope (also in workers)."""
    logical_event_index(day, tick)  # validate before changing context
    token = _logical_time.set((day, tick))
    try:
        yield
    finally:
        _logical_time.reset(token)


def run_agent_action(agent, *, day: int, tick: int):
    """Worker boundary: supply simulation time explicitly, never wall time."""
    with logical_tick(day=day, tick=tick):
        return agent.take_action(current_time=tick)


def _rng_for(agent, purpose: str | None, asset_id: int | None, slot: str):
    streams = getattr(agent, "rng_streams", None)
    if isinstance(streams, PurposeStreams):
        if purpose is None:
            raise ValueError("Registered actor RNG draws require an explicit purpose")
        if isinstance(streams, LogicalTimeStreams):
            address = current_logical_time()
            if address is None:
                raise RuntimeError(
                    "Logical-time RNG draw outside logical_tick; use run_agent_action"
                )
            day, tick = address
            return streams.at(purpose, asset_id, day=day, tick=tick, slot=slot)
        return streams.get(purpose, asset_id)
    return getattr(agent, "rng", None)


def random_value(
    agent, *, purpose: str | None = None, asset_id: int | None = None, slot: str = "main"
) -> float:
    rng = _rng_for(agent, purpose, asset_id, slot)
    return float(rng.random()) if rng is not None else random.random()


def choice(
    agent, values, *, purpose: str | None = None, asset_id: int | None = None, slot: str = "main"
):
    rng = _rng_for(agent, purpose, asset_id, slot)
    if rng is None:
        return random.choice(values)
    value = rng.choice(values)
    return value.item() if isinstance(value, np.generic) else value


def poisson(
    agent,
    *args,
    purpose: str | None = None,
    asset_id: int | None = None,
    slot: str = "main",
    **kwargs,
):
    rng = _rng_for(agent, purpose, asset_id, slot)
    return (rng.poisson if rng is not None else np.random.poisson)(*args, **kwargs)


def normal(
    agent,
    *args,
    purpose: str | None = None,
    asset_id: int | None = None,
    slot: str = "main",
    **kwargs,
):
    rng = _rng_for(agent, purpose, asset_id, slot)
    return (rng.normal if rng is not None else np.random.normal)(*args, **kwargs)
