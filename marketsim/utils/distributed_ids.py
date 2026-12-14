"""Stable actor IDs and independent market-owned child-order IDs.

An actor's identity never comes from a thread, process, pod, clock or hash().
MarketChildIds is the production remainder allocator. StableIdPlan and
OwnedOrderIds remain available for the earlier foundation and its tests;
OwnedOrderIds is not wired into the production matching engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from threading import Lock
from typing import Iterable, Literal

EntityKind = Literal["market", "agent"]

# The actor-scoped *foundation* ID encoding is confined to the lower 62 bits.
# Bit 62 is reserved for market-owned children, ensuring disjoint namespaces.
# Foundation actor IDs: (agent_id+1)[22 bits] | child_flag[1] | payload[39].
OWNER_BITS = 22
OWNER_SHIFT = 40
OWNER_CHILD_FLAG = 1 << 39
ROOT_BITS = 25
CHILD_BITS = 14
MAX_AGENT_ID = (1 << OWNER_BITS) - 2
MAX_ROOT_ORDINAL = (1 << ROOT_BITS) - 1
MAX_CHILD_ORDINAL = (1 << CHILD_BITS) - 1
# Production market-generated child IDs occupy bit 62 set, sign bit clear.
CHILD_FLAG = 1 << 62
MARKET_BITS = 20
SEQUENCE_BITS = 42
MAX_MARKET_ID = (1 << MARKET_BITS) - 1
MAX_CHILD_SEQUENCE = (1 << SEQUENCE_BITS) - 1
MAX_ROOT_ORDER_ID = CHILD_FLAG - 1
MAX_SIGNED_BIGINT = (1 << 63) - 1


def _valid_key(key: str) -> str:
    if not isinstance(key, str) or not key or key != key.strip():
        raise ValueError("An actor key must be a nonempty, stripped string")
    return key


@dataclass(frozen=True)
class StableIdPlan:
    """Immutable actor-key registry built once from the complete scenario.

    Keys are sorted before indexing. Worker count and construction order cannot
    change IDs. Agents and markets have separate integer namespaces, as requested.
    Plans must be identical across workers within one simulation.
    """

    markets: tuple[str, ...]
    agents: tuple[str, ...]

    @classmethod
    def build(cls, *, markets: Iterable[str], agents: Iterable[str]) -> StableIdPlan:
        market_keys = [_valid_key(key) for key in markets]
        agent_keys = [_valid_key(key) for key in agents]
        if len(set(market_keys)) != len(market_keys):
            raise ValueError("Duplicate market identity in scenario")
        if len(set(agent_keys)) != len(agent_keys):
            raise ValueError("Duplicate agent identity in scenario")
        if len(agent_keys) > MAX_AGENT_ID + 1:
            raise OverflowError("Scenario exceeds the available agent namespace")
        if len(market_keys) >= (1 << 31):
            raise OverflowError("Scenario exceeds SQL INTEGER market IDs")
        return cls(tuple(sorted(market_keys)), tuple(sorted(agent_keys)))

    def id_for(self, kind: EntityKind, key: str) -> int:
        from bisect import bisect_left

        _valid_key(key)
        if kind not in ("market", "agent"):
            raise ValueError(f"Unknown entity kind: {kind!r}")
        entries = self.markets if kind == "market" else self.agents
        position = bisect_left(entries, key)
        if position == len(entries) or entries[position] != key:
            raise KeyError(f"Unregistered {kind} identity: {key!r}")
        return position

    @property
    def fingerprint(self) -> str:
        payload = dumps(
            {"markets": self.markets, "agents": self.agents},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    def require_compatible(self, other_fingerprint: str) -> None:
        if self.fingerprint != other_fingerprint:
            raise ValueError("Actor ID plans differ across workers or checkpoints")


def market_actor_key(market_name: str, series_index: int = 0) -> str:
    """Stable logical identity, not dependent on worker/process identity."""
    _valid_key(market_name)
    if type(series_index) is not int or series_index < 0:
        raise ValueError("Invalid market series index")
    return dumps(["market", market_name, series_index], separators=(",", ":"))


def agent_actor_key(
    group: str, index: int, *, market_name: str | None = None, series_index: int = 0
) -> str:
    _valid_key(group)
    if type(index) is not int or index < 0:
        raise ValueError("Invalid agent ordinal")
    source = market_actor_key(market_name, series_index) if market_name is not None else "global"
    return dumps(["agent", source, group, index], separators=(",", ":"))


def plan_from_scenario(
    *, markets: Mapping[str, dict], agents: Mapping[str, dict] | None = None
) -> StableIdPlan:
    """Enumerate all logical actors once, BEFORE distributing execution.

    This is data-only: no agent objects, markets, processes, RNG, or DB handles
    are constructed. It includes every configured option strike and both
    instrument-local and simulation-global agent groups.
    """
    market_keys: list[str] = []
    agent_keys: list[str] = []
    for market_name, market in markets.items():
        if not isinstance(market, Mapping):
            raise ValueError(f"Invalid market configuration: {market_name!r}")
        strikes = (
            (market.get("derivatives_config") or {}).get("strikes", [])
            if market.get("instrument_class") == "option"
            else []
        )
        if not isinstance(strikes, list):
            raise ValueError(f"Invalid strikes for market: {market_name}")
        for series_index in range(len(strikes) or 1):
            market_keys.append(market_actor_key(market_name, series_index))
            for group_name, definition in (market.get("agent_groups") or {}).items():
                count = definition.get("number")
                if type(count) is not int or count < 0:
                    raise ValueError(f"Invalid actor count for {group_name!r}")
                agent_keys.extend(
                    agent_actor_key(
                        group_name, i, market_name=market_name, series_index=series_index
                    )
                    for i in range(count)
                )
    for group_name, definition in (agents or {}).items():
        count = definition.get("number")
        if type(count) is not int or count < 0:
            raise ValueError(f"Invalid actor count for {group_name!r}")
        agent_keys.extend(agent_actor_key(group_name, i) for i in range(count))
    return StableIdPlan.build(markets=market_keys, agents=agent_keys)


def _root_parts(order_id: int) -> tuple[int, int]:
    if type(order_id) is not int or order_id < (1 << OWNER_SHIFT) or order_id > MAX_ROOT_ORDER_ID:
        raise ValueError("Not a structured Daedalus order ID")
    agent_id = (order_id >> OWNER_SHIFT) - 1
    if not 0 <= agent_id <= MAX_AGENT_ID:
        raise ValueError("Order owner outside supported namespace")
    payload = order_id & ((1 << OWNER_SHIFT) - 1)
    if payload & OWNER_CHILD_FLAG:
        root_ordinal = (payload & (OWNER_CHILD_FLAG - 1)) >> CHILD_BITS
        if (payload & MAX_CHILD_ORDINAL) == 0:
            raise ValueError("Invalid remainder order ordinal")
    else:
        root_ordinal = payload
    if root_ordinal > MAX_ROOT_ORDINAL:
        raise ValueError("Order root ordinal overflow")
    return agent_id, root_ordinal


def order_owner(order_id: int) -> int:
    """Decode the stable agent ID without querying a registry."""
    return _root_parts(order_id)[0]


def root_order_id(order_id: int) -> int:
    """Get the original root identifier from any descendant ID."""
    agent_id, ordinal = _root_parts(order_id)
    return ((agent_id + 1) << OWNER_SHIFT) | ordinal


class OwnedOrderIds:
    """One *logical actor* owns one generator, regardless of worker/process.

    An agent uses next_root(). The exchange handling a root uses next_child().
    Migration/recovery transfers the actor's snapshot; two replicas must never
    allocate on behalf of the same logical owner simultaneously.
    """

    def __init__(self, *, owner_id: int | None = None):
        if owner_id is not None and (
            type(owner_id) is not int or not 0 <= owner_id <= MAX_AGENT_ID
        ):
            raise ValueError("owner_id must be a supported agent ID")
        self.owner_id = owner_id
        self._next_root = 0
        self._children: dict[int, int] = {}
        self._lock = Lock()

    def next_root(self, *, agent_id: int | None = None) -> int:
        owner = self.owner_id if agent_id is None else agent_id
        if type(owner) is not int or not 0 <= owner <= MAX_AGENT_ID:
            raise ValueError("Root order requires a valid agent ID")
        if self.owner_id is not None and owner != self.owner_id:
            raise ValueError("Order allocated by the wrong agent")
        with self._lock:
            if self._next_root > MAX_ROOT_ORDINAL:
                raise OverflowError("Agent root-order ID capacity exhausted")
            ordinal = self._next_root
            self._next_root += 1
        return ((owner + 1) << OWNER_SHIFT) | ordinal

    def next_child(self, parent_order_id: int, *, agent_id: int | None = None) -> int:
        owner, root_ordinal = _root_parts(parent_order_id)
        if agent_id is not None and owner != agent_id:
            raise ValueError("Remainder order differs from parent agent")
        if self.owner_id is not None and self.owner_id != owner:
            raise ValueError("Remainder allocated by the wrong owner")
        original = ((owner + 1) << OWNER_SHIFT) | root_ordinal
        with self._lock:
            child_ordinal = self._children.get(original, 0) + 1
            if child_ordinal > MAX_CHILD_ORDINAL:
                raise OverflowError("Root order remainder ID capacity exhausted")
            self._children[original] = child_ordinal
        return (
            ((owner + 1) << OWNER_SHIFT)
            | OWNER_CHILD_FLAG
            | (root_ordinal << CHILD_BITS)
            | child_ordinal
        )

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "owner_id": self.owner_id,
                "next_root": self._next_root,
                "children": dict(self._children),
            }

    @classmethod
    def restore(cls, saved: dict) -> OwnedOrderIds:
        owner = saved["owner_id"]
        obj = cls(owner_id=owner)
        next_root = saved["next_root"]
        if type(next_root) is not int or not 0 <= next_root <= MAX_ROOT_ORDINAL + 1:
            raise ValueError("Invalid saved root-order counter")
        children = saved["children"]
        if not isinstance(children, dict):
            raise ValueError("Invalid saved remainder counters")
        for root, ordinal in children.items():
            if type(root) is not int or root_order_id(root) != root:
                raise ValueError("Invalid root key in saved remainder counters")
            if type(ordinal) is not int or not 1 <= ordinal <= MAX_CHILD_ORDINAL:
                raise ValueError("Invalid saved remainder ordinal")
            if owner is not None and order_owner(root) != owner:
                raise ValueError("Saved state belongs to another actor")
        obj._next_root = next_root
        obj._children = dict(children)
        return obj

    def __getstate__(self) -> dict:
        return self.snapshot()

    def __setstate__(self, state: dict) -> None:
        restored = self.restore(state)
        self.__dict__.update(restored.__dict__)


def is_child_order_id(order_id: int) -> bool:
    """Whether an integer belongs to the child-order namespace (O(1))."""
    return type(order_id) is int and CHILD_FLAG <= order_id <= MAX_SIGNED_BIGINT


def child_order_parts(order_id: int) -> tuple[int, int]:
    """Return (market_id, sequence) without a database lookup (O(1))."""
    if not is_child_order_id(order_id):
        raise ValueError("Not a market-generated child-order ID")
    return ((order_id >> SEQUENCE_BITS) & MAX_MARKET_ID, order_id & MAX_CHILD_SEQUENCE)


class MarketChildIds:
    """Thread-safe O(1) allocator owned by a logical market for its lifetime.

    Distinct market IDs and local sequences cannot collide; child and root ID
    ranges cannot collide. This class never calls another actor or service.
    """

    def __init__(self, market_id: int, *, next_sequence: int = 0) -> None:
        if type(market_id) is not int or not 0 <= market_id <= MAX_MARKET_ID:
            raise ValueError(f"market_id must be in [0, {MAX_MARKET_ID}]")
        if type(next_sequence) is not int or not 0 <= next_sequence <= 1 << SEQUENCE_BITS:
            raise ValueError("Invalid market child-order sequence")
        self.market_id = market_id
        self._next_sequence = next_sequence
        self._lock = Lock()

    def next_child(self) -> int:
        """Allocate a unique order ID, or fail before counter wrap."""
        with self._lock:
            if self._next_sequence > MAX_CHILD_SEQUENCE:
                raise OverflowError(
                    f"Child-order ID capacity exhausted for market {self.market_id}"
                )
            sequence = self._next_sequence
            self._next_sequence += 1
        return CHILD_FLAG | (self.market_id << SEQUENCE_BITS) | sequence

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"market_id": self.market_id, "next_sequence": self._next_sequence}

    @classmethod
    def restore(cls, snapshot: dict[str, int]) -> MarketChildIds:
        if set(snapshot) != {"market_id", "next_sequence"}:
            raise ValueError("Invalid child-order allocator snapshot")
        return cls(snapshot["market_id"], next_sequence=snapshot["next_sequence"])

    def __getstate__(self) -> dict[str, int]:
        return self.snapshot()

    def __setstate__(self, state: dict[str, int]) -> None:
        restored = self.restore(state)
        self.__dict__.update(restored.__dict__)
