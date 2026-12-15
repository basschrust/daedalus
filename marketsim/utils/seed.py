"""Platform-independent, domain-separated seeds and the Philox RNG factory.

The SHA-256 seed derivation is stable across Python processes, architectures,
and operating systems. Every *production* stochastic stream must be owned by
an identifiable simulation entity or by a keyed logical event.
"""

from __future__ import annotations

from hashlib import sha256
from json import dumps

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


class PurposeStreams:
    """Lazy, lifetime-local Philox streams keyed by economic purpose and asset.

    The owner seed already identifies the agent or market. Stream creation
    never consumes another stream, and stream lookup is O(1). The actual
    generators (including their buffered bits) are pickled with the owner.
    One actor is executed by one worker at a time; this is not a concurrent
    shared-generator API. Draws within a single key remain sequential.
    """

    def __init__(self, owner_seed: int) -> None:
        if type(owner_seed) is not int or owner_seed < 0:
            raise ValueError("owner_seed must be a nonnegative integer")
        self.owner_seed = owner_seed
        self._streams: dict[tuple[str, int | None], np.random.Generator] = {}

    def get(self, purpose: str, asset_id: int | None = None) -> np.random.Generator:
        """Return the same generator on every lookup of this logical stream."""
        if not isinstance(purpose, str) or not purpose or purpose != purpose.strip():
            raise ValueError("RNG purpose must be a nonempty, stripped string")
        if asset_id is not None and (type(asset_id) is not int or asset_id < 0):
            raise ValueError("RNG asset_id must be a nonnegative integer or None")
        key = (purpose, asset_id)
        rng = self._streams.get(key)
        if rng is None:
            # Canonical, typed encoding distinguishes asset 0 from global None.
            identity = dumps(key, ensure_ascii=True, separators=(",", ":"))
            rng = stream_rng(self.owner_seed, "purpose-v1", identity)
            self._streams[key] = rng
        return rng

    def snapshot(self) -> tuple:
        """Exact, comparable Philox state in key order, without consuming draws."""
        states = []
        for (purpose, asset_id), rng in sorted(
            self._streams.items(),
            key=lambda item: (item[0][0], -1 if item[0][1] is None else item[0][1]),
        ):
            state = rng.bit_generator.state
            states.append(
                (
                    purpose,
                    asset_id,
                    tuple(int(x) for x in state["state"]["counter"]),
                    tuple(int(x) for x in state["state"]["key"]),
                    tuple(int(x) for x in state["buffer"]),
                    int(state["buffer_pos"]),
                    int(state["has_uint32"]),
                    int(state["uinteger"]),
                )
            )
        return self.owner_seed, tuple(states)


def logical_event_index(day: int, tick: int) -> int:
    """Injectively encode two unsigned 64-bit logical coordinates in 128 bits."""
    for name, value in (("day", day), ("tick", tick)):
        if type(value) is not int or not 0 <= value < 2**64:
            raise ValueError(f"RNG {name} must be an integer in [0, 2**64)")
    return (day << 64) | tick


class LogicalTimeStreams(PurposeStreams):
    """Stateless event draws, plus inherited lifetime streams when explicitly needed.

    An event's key identifies its owner, purpose, asset and semantic draw slot;
    its counter identifies the simulation day and tick. Each call to at()
    creates a fresh generator at the same event origin. Repeating an address
    intentionally replays the same variate, not the next sequential variate.

    Use a different stable slot for distinct draws of the same purpose within
    a tick, or keep one returned generator for a single multi-variate event.
    Never allocate slots by invocation order. No event history is stored or
    required for checkpoints; inherited get()/snapshot() concern only explicit
    lifetime streams (e.g. private-value compatibility). A cache of immutable
    keys avoids re-hashing the same logical stream at every tick.
    """

    def __init__(self, owner_seed: int) -> None:
        super().__init__(owner_seed)
        self._event_keys: dict[tuple[str, int | None, str], int] = {}

    def at(
        self,
        purpose: str,
        asset_id: int | None = None,
        *,
        day: int,
        tick: int,
        slot: str = "main",
    ) -> np.random.Generator:
        if not isinstance(purpose, str) or not purpose or purpose != purpose.strip():
            raise ValueError("RNG purpose must be a nonempty, stripped string")
        if asset_id is not None and (type(asset_id) is not int or asset_id < 0):
            raise ValueError("RNG asset_id must be a nonnegative integer or None")
        if not isinstance(slot, str) or not slot or slot != slot.strip():
            raise ValueError("RNG slot must be a nonempty, stripped string")
        event_index = logical_event_index(day, tick)
        stream = (purpose, asset_id, slot)
        key = self._event_keys.get(stream)
        if key is None:
            identity = dumps(stream, ensure_ascii=True, separators=(",", ":"))
            key = derive_stream_seed(self.owner_seed, "logical-time-v1", identity)
            self._event_keys[stream] = key
        # Same non-overlapping event-counter layout as counter_rng().
        return np.random.Generator(np.random.Philox(key=key, counter=event_index << 128))
