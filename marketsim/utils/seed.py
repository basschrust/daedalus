"""Platform-independent, domain-separated seeds and the Philox RNG factory.

The SHA-256 seed derivation is stable across Python processes, architectures,
and operating systems. Every *production* stochastic stream must be owned by
an identifiable simulation entity or by a keyed logical event.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np


def derive_seed(root_seed: int, namespace: str, identity: int | str) -> int:
    """Existing v1 scenario-seed contract; keep it unchanged for compatibility."""
    if type(root_seed) is not int or not 0 <= root_seed < 2**32:
        raise ValueError("root_seed must be an integer from 0 to 4294967295")
    if not namespace:
        raise ValueError("namespace must be nonempty")
    encoded = f"daedalus-agent-rng-v1|{root_seed}|{namespace}|{identity}".encode("utf-8")
    return int.from_bytes(sha256(encoded).digest()[:16], "big")


def derive_stream_seed(seed: int, namespace: str, identity: int | str) -> int:
    """Derive a deterministic 128-bit child seed from an already-derived seed.

    This is distinct from derive_seed(), which deliberately restricts inputs
    to the configured 32-bit simulation seed. Identical keys give identical
    results; keys never depend on process, thread, wall clock, or hash().
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not namespace or not isinstance(namespace, str):
        raise ValueError("namespace must be a nonempty string")
    if type(identity) not in (int, str):
        raise TypeError("identity must be an integer or string")
    payload = f"daedalus-philox-stream-v1|{seed}|{namespace}|{type(identity).__name__}|{identity}"
    return int.from_bytes(sha256(payload.encode("utf-8")).digest()[:16], "big")


def philox_rng(seed: int) -> np.random.Generator:
    """Explicit Philox bit generator, never NumPy's changing default_rng choice."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Philox seed must be a nonnegative integer")
    return np.random.Generator(np.random.Philox(seed))


def stream_rng(seed: int, namespace: str, identity: int | str) -> np.random.Generator:
    """Independent Philox stream keyed by logical event or owner identity."""
    return philox_rng(derive_stream_seed(seed, namespace, identity))


def counter_rng(
    seed: int, namespace: str, identity: int | str, event_index: int
) -> np.random.Generator:
    """Independent Philox RNG at an explicitly addressed logical event.

    A 256-bit Philox counter is split into a 128-bit event index (high half)
    and 128-bit within-event block counter (low half). One event can generate
    up to 2**128 blocks without overlapping another event using the same key.
    No sequential draw state or process-local allocation is needed to address
    an event. The returned generator is local to that event.
    """
    if type(event_index) is not int or not 0 <= event_index < 2**128:
        raise ValueError("event_index must be in [0, 2**128)")
    key = derive_stream_seed(seed, namespace, identity)
    return np.random.Generator(np.random.Philox(key=key, counter=event_index << 128))
