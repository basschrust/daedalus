"""Stable, domain-separated seeds from one scenario seed."""

from __future__ import annotations

from hashlib import sha256


def derive_seed(root_seed: int, namespace: str, identity: int | str) -> int:
    """Independent 128-bit seed, stable across machines and Python processes."""
    if type(root_seed) is not int or not 0 <= root_seed < 2**32:
        raise ValueError("root_seed must be an integer from 0 to 4294967295")
    if not namespace:
        raise ValueError("namespace must be nonempty")
    encoded = f"daedalus-agent-rng-v1|{root_seed}|{namespace}|{identity}".encode("utf-8")
    return int.from_bytes(sha256(encoded).digest()[:16], "big")
