"""Agent random draws, with a legacy fallback for standalone unit fixtures.

Every agent registered with Simulator has its own numpy Generator. An agent
created outside a Simulator (legacy direct-action tests) intentionally uses
the established global functions; production agents never use this fallback.
"""

from __future__ import annotations

import random

import numpy as np


def random_value(agent) -> float:
    rng = getattr(agent, "rng", None)
    return float(rng.random()) if rng is not None else random.random()


def choice(agent, values):
    rng = getattr(agent, "rng", None)
    if rng is None:
        return random.choice(values)
    value = rng.choice(values)
    return value.item() if isinstance(value, np.generic) else value


def poisson(agent, *args, **kwargs):
    rng = getattr(agent, "rng", None)
    return (rng.poisson if rng is not None else np.random.poisson)(*args, **kwargs)


def normal(agent, *args, **kwargs):
    rng = getattr(agent, "rng", None)
    return (rng.normal if rng is not None else np.random.normal)(*args, **kwargs)
