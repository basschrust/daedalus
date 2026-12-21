"""Stable actor IDs and independent market-owned child-order IDs.

An actor's identity never comes from a thread, process, pod, clock or hash().
OwnedOrderIds allocates agent-owned root IDs; MarketChildIds allocates
market-owned remainder IDs. StableIdPlan reserves dense actor identifiers in
scenario declaration order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import cached_property
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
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
    """Dense, declaration-ordered actor IDs, independent of construction order.

    Tuple position is the numeric ID. Across comparable experiments the old
    sequences must be prefixes of the new ones. Never sort or recycle IDs.
    """

    markets: tuple[str, ...]
    agents: tuple[str, ...]

    def __post_init__(self) -> None:
        for kind, keys, maximum in (
            ("market", self.markets, MAX_MARKET_ID),
            ("agent", self.agents, MAX_AGENT_ID),
        ):
            if not isinstance(keys, tuple):
                raise TypeError("Actor sequences must be immutable tuples")
            for key in keys:
                _valid_key(key)
            if len(set(keys)) != len(keys):
                raise ValueError(f"Duplicate {kind} identity in scenario")
            if len(keys) > maximum + 1:
                raise OverflowError(f"Scenario exceeds the available {kind} namespace")

    @classmethod
    def build(cls, *, markets: Iterable[str], agents: Iterable[str]) -> StableIdPlan:
        return cls(tuple(markets), tuple(agents))

    @cached_property
    def _market_ids(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.markets)}

    @cached_property
    def _agent_ids(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.agents)}

    def id_for(self, kind: EntityKind, key: str) -> int:
        _valid_key(key)
        if kind not in ("market", "agent"):
            raise ValueError(f"Unknown entity kind: {kind!r}")
        entries = self._market_ids if kind == "market" else self._agent_ids
        try:
            return entries[key]
        except KeyError:
            raise KeyError(f"Unregistered {kind} identity: {key!r}") from None

    def contains(self, kind: EntityKind, key: str) -> bool:
        if kind == "market":
            return key in self._market_ids
        if kind == "agent":
            return key in self._agent_ids
        raise ValueError(f"Unknown entity kind: {kind!r}")

    def extended(self, *, markets: Iterable[str] = (), agents: Iterable[str] = ()) -> StableIdPlan:
        """Append new identities, rejecting duplicates even if actors expired."""
        return self.build(markets=(*self.markets, *markets), agents=(*self.agents, *agents))

    def require_extension_of(self, base: StableIdPlan) -> None:
        """Fail on any insertion, deletion, or reorder of the original prefix."""
        for kind, original, current in (
            ("market", base.markets, self.markets),
            ("agent", base.agents, self.agents),
        ):
            for i, key in enumerate(original):
                actual = current[i] if i < len(current) else None
                if actual != key:
                    raise ValueError(
                        f"Not an append-only {kind} plan at ID {i}: "
                        f"expected {key!r}, got {actual!r}"
                    )

    @cached_property
    def fingerprint(self) -> str:
        payload = dumps(
            {"version": 2, "markets": self.markets, "agents": self.agents},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    def require_compatible(self, other_fingerprint: str) -> None:
        if self.fingerprint != other_fingerprint:
            raise ValueError("Actor ID plans differ across workers or checkpoints")

    def snapshot(self) -> dict:
        return {
            "version": 2,
            "markets": list(self.markets),
            "agents": list(self.agents),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def restore(cls, snapshot: dict) -> StableIdPlan:
        if (
            set(snapshot) != {"version", "markets", "agents", "fingerprint"}
            or snapshot["version"] != 2
            or not isinstance(snapshot["markets"], list)
            or not isinstance(snapshot["agents"], list)
        ):
            raise ValueError("Invalid actor ID plan snapshot")
        plan = cls.build(markets=snapshot["markets"], agents=snapshot["agents"])
        plan.require_compatible(snapshot["fingerprint"])
        return plan

    def write(self, path: Path | str) -> None:
        """Publish the audit snapshot; array index is the numeric actor ID."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            dumps(self.snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)

    @classmethod
    def read(cls, path: Path | str) -> StableIdPlan:
        return cls.restore(loads(Path(path).read_text(encoding="utf-8")))


def market_actor_key(market_name: str, series_index: int = 0, *, strike=None) -> str:
    """YAML market key; option series use the actual strike, not list position.

    The positional series_index API remains for old standalone callers. The
    production plan uses strike keys, normalized to the current Price tick.
    """
    _valid_key(market_name)
    if type(series_index) is not int or series_index < 0:
        raise ValueError("Invalid market series index")
    if strike is None:
        parts = ["market", market_name, series_index]
    else:
        if series_index != 0:
            raise ValueError("Specify strike or series index, not both")
        amount = Decimal(str(strike))
        if not amount.is_finite() or not 0 < amount <= Decimal("100000000"):
            raise ValueError("Invalid option strike")
        amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if amount <= 0:
            raise ValueError("Invalid rounded option strike")
        parts = ["market", market_name, "strike", format(amount, "f")]
    return dumps(parts, separators=(",", ":"))


def scenario_market_keys(market_name: str, market: Mapping) -> tuple[str, ...]:
    if market.get("instrument_class", "stock") != "option":
        return (market_actor_key(market_name),)
    config = market.get("derivatives_config") or {}
    strikes = config.get("strikes", [])
    if not isinstance(strikes, list):
        raise ValueError(f"Invalid strikes for market: {market_name}")
    if not strikes:
        strikes = [config["strike"]]
    return tuple(market_actor_key(market_name, strike=strike) for strike in strikes)


def agent_actor_key(
    group: str,
    index: int,
    *,
    market_name: str | None = None,
    series_index: int = 0,
    market_key: str | None = None,
) -> str:
    _valid_key(group)
    if type(index) is not int or index < 0:
        raise ValueError("Invalid agent ordinal")
    if market_key is not None:
        if market_name is not None or series_index != 0:
            raise ValueError("Specify the market key or market name, not both")
        source = _valid_key(market_key)
    else:
        source = (
            market_actor_key(market_name, series_index) if market_name is not None else "global"
        )
    return dumps(["agent", source, group, index], separators=(",", ":"))


def agent_group_keys(
    group: str, definition: Mapping, *, market_key: str | None = None
) -> tuple[str, ...]:
    count = definition.get("number")
    if type(count) is not int or count < 0:
        raise ValueError(f"Invalid actor count for {group!r}")
    return tuple(agent_actor_key(group, i, market_key=market_key) for i in range(count))


def plan_from_scenario(
    *, markets: Mapping[str, dict], agents: Mapping[str, dict] | None = None
) -> StableIdPlan:
    """Preserve YAML order, expanding stock/option local groups before globals.

    For an effective Simulator plan, pass only eligible global groups. Their
    eligibility is resolved against instantiated markets by Simulator.
    """
    market_keys: list[str] = []
    agent_keys: list[str] = []
    for market_name, market in markets.items():
        if not isinstance(market, Mapping):
            raise ValueError(f"Invalid market configuration: {market_name!r}")
        for key in scenario_market_keys(market_name, market):
            market_keys.append(key)
            # Simulator creates local agents only for stocks and options.
            if market.get("instrument_class", "stock") in ("stock", "option"):
                for group_name, definition in (market.get("agent_groups") or {}).items():
                    agent_keys.extend(agent_group_keys(group_name, definition, market_key=key))
    for group_name, definition in (agents or {}).items():
        agent_keys.extend(agent_group_keys(group_name, definition))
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

    def advance_to(self, *, snapshot: dict) -> None:
        """Publish a worker's root counter into the existing authoritative owner."""
        restored = self.restore(snapshot)
        with self._lock:
            if (
                restored.owner_id != self.owner_id
                or restored._next_root < self._next_root
                or restored._children != self._children
            ):
                raise ValueError("Invalid worker root-order counter")
            self._next_root = restored._next_root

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

    def advance_to(self, *, snapshot: dict[str, int]) -> None:
        """Synchronize a worker's counter without replacing the shared allocator."""
        restored = self.restore(snapshot)
        with self._lock:
            if (
                restored.market_id != self.market_id
                or restored._next_sequence < self._next_sequence
            ):
                raise ValueError("Invalid market child-order allocator advancement")
            self._next_sequence = restored._next_sequence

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
