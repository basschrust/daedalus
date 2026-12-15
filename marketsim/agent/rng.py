"""Purpose-addressed draws with a legacy fallback for standalone fixtures.

Registered actors own PurposeStreams. The compatibility generator and global
functions remain available only for fixtures without a purpose registry.
Production helper calls must explicitly name their economic purpose.
"""

from __future__ import annotations

import random

import numpy as np

from marketsim.utils.seed import PurposeStreams


def _rng_for(agent, purpose: str | None, asset_id: int | None):
    streams = getattr(agent, "rng_streams", None)
    if isinstance(streams, PurposeStreams):
        if purpose is None:
            raise ValueError("Registered actor RNG draws require an explicit purpose")
        return streams.get(purpose, asset_id)
    return getattr(agent, "rng", None)


def random_value(agent, *, purpose: str | None = None, asset_id: int | None = None) -> float:
    rng = _rng_for(agent, purpose, asset_id)
    return float(rng.random()) if rng is not None else random.random()


def choice(agent, values, *, purpose: str | None = None, asset_id: int | None = None):
    rng = _rng_for(agent, purpose, asset_id)
    if rng is None:
        return random.choice(values)
    value = rng.choice(values)
    return value.item() if isinstance(value, np.generic) else value


def poisson(agent, *args, purpose: str | None = None, asset_id: int | None = None, **kwargs):
    rng = _rng_for(agent, purpose, asset_id)
    return (rng.poisson if rng is not None else np.random.poisson)(*args, **kwargs)


def normal(agent, *args, purpose: str | None = None, asset_id: int | None = None, **kwargs):
    rng = _rng_for(agent, purpose, asset_id)
    return (rng.normal if rng is not None else np.random.normal)(*args, **kwargs)
