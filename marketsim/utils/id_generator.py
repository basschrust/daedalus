"""Independent actor namespaces and owner-local order IDs per simulation.

The active context is needed for actor construction and standalone Order
fixtures only. Initialized agents and markets hold their own order allocators
and never consult the context when generating production order IDs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from typing import Iterator

from marketsim.utils.distributed_ids import (
    CHILD_FLAG,
    MAX_AGENT_ID,
    MAX_MARKET_ID,
    EntityKind,
    MarketChildIds,
    OwnedOrderIds,
    StableIdPlan,
)


@dataclass
class _ActorReservation:
    owner: IdGenerator
    kind: EntityKind
    actor_id: int
    consumed: bool = False


_reservation: ContextVar[_ActorReservation | None] = ContextVar(
    "daedalus_actor_reservation", default=None
)


class IdGenerator:
    def __init__(self) -> None:
        self._next_agent = 0
        self._next_market = 0
        # Historical fixture API only; no production actor/order calls next().
        self._next_id = 0
        self._roots: dict[int, OwnedOrderIds] = {}
        self._children: dict[int, MarketChildIds] = {}
        self._lock = Lock()
        self.actor_plan: StableIdPlan | None = None
        self._claimed_agents: set[int] = set()
        self._claimed_markets: set[int] = set()
        self._constructing: set[tuple[EntityKind, int]] = set()
        self._construction_failed = False

    def install_plan(self, plan: StableIdPlan) -> None:
        """Reserve all declared IDs before construction, or append at a barrier."""
        with self._lock:
            if self._constructing or self._construction_failed:
                raise RuntimeError(
                    "Actor plans can only be extended at a successful construction barrier"
                )
            if self.actor_plan is None:
                if self._next_agent or self._next_market:
                    raise ValueError("Install the actor plan before allocating actors")
            else:
                plan.require_extension_of(self.actor_plan)
            self.actor_plan = plan
            self._next_agent = len(plan.agents)
            self._next_market = len(plan.markets)

    def _planned_id(self, kind: EntityKind) -> int | None:
        reservation = _reservation.get()
        if reservation is not None and reservation.owner is self:
            if reservation.kind != kind or reservation.consumed:
                raise RuntimeError("Actor constructor attempted an unexpected ID allocation")
            reservation.consumed = True
            return reservation.actor_id
        if self.actor_plan is not None:
            raise RuntimeError("Planned actors require a declared identity at construction")
        return None

    def construct_actor(self, kind: EntityKind, key: str, factory, **kwargs):
        """Pass an assigned ID through existing constructors without renumbering.

        Claim once even if constructors execute in different worker order. A
        failed constructor aborts initialization; its ID is not recycled.
        """
        with self._lock:
            if self._construction_failed:
                raise RuntimeError("An earlier actor construction failed")
            if self.actor_plan is None:
                raise RuntimeError("No actor ID plan installed")
            actor_id = self.actor_plan.id_for(kind, key)
            claimed = self._claimed_agents if kind == "agent" else self._claimed_markets
            ticket = (kind, actor_id)
            if actor_id in claimed or ticket in self._constructing:
                raise ValueError(f"Duplicate actor construction: {key!r}")
            self._constructing.add(ticket)
        reservation = _ActorReservation(self, kind, actor_id)
        token = _reservation.set(reservation)
        try:
            with use_id_generator(self):
                actor = factory(**kwargs)
            attribute = "agent_id" if kind == "agent" else "asset_id"
            if not reservation.consumed or getattr(actor, attribute, None) != actor_id:
                raise RuntimeError(f"Constructor did not honor planned {kind} ID {actor_id}")
            actor.actor_key = key
            with self._lock:
                claimed.add(actor_id)
            return actor
        except BaseException:
            with self._lock:
                self._construction_failed = True
            raise
        finally:
            with self._lock:
                self._constructing.remove(ticket)
            _reservation.reset(token)

    def require_all_actors_constructed(self) -> None:
        with self._lock:
            if self._constructing or self._construction_failed:
                raise RuntimeError("Actor construction is incomplete or failed")
            if self.actor_plan is not None and (
                len(self._claimed_agents) != len(self.actor_plan.agents)
                or len(self._claimed_markets) != len(self.actor_plan.markets)
            ):
                raise RuntimeError("Not all planned actor identities were constructed")

    def next_agent(self) -> int:
        with self._lock:
            planned = self._planned_id("agent")
            if planned is not None:
                return planned
            if self._next_agent > MAX_AGENT_ID:
                raise OverflowError("Agent ID namespace exhausted")
            value = self._next_agent
            self._next_agent += 1
            return value

    def next_market(self) -> int:
        with self._lock:
            planned = self._planned_id("market")
            if planned is not None:
                return planned
            if self._next_market > MAX_MARKET_ID:
                raise OverflowError("Market ID namespace exhausted")
            value = self._next_market
            self._next_market += 1
            return value

    def root_ids_for(self, agent_id: int) -> OwnedOrderIds:
        """Return the unique allocator for a logical agent in this simulation."""
        if type(agent_id) is not int or not 0 <= agent_id <= MAX_AGENT_ID:
            raise ValueError("Invalid agent ID")
        with self._lock:
            owner = self._roots.get(agent_id)
            if owner is None:
                owner = OwnedOrderIds(owner_id=agent_id)
                self._roots[agent_id] = owner
            return owner

    def child_ids_for(self, market_id: int) -> MarketChildIds:
        """Return the unique lifetime allocator for a logical market."""
        if type(market_id) is not int or not 0 <= market_id <= MAX_MARKET_ID:
            raise ValueError("Invalid market ID")
        with self._lock:
            owner = self._children.get(market_id)
            if owner is None:
                owner = MarketChildIds(market_id)
                self._children[market_id] = owner
            return owner

    def next(self) -> int:
        """Legacy standalone fixture counter, not an actor or order namespace."""
        with self._lock:
            value = self._next_id
            if value >= CHILD_FLAG:
                raise OverflowError("Legacy fixture ID namespace exhausted")
            self._next_id += 1
            return value

    def peek_next_id(self) -> int:
        with self._lock:
            return self._next_id

    def restore_next_id(self, value: int) -> None:
        if type(value) is not int or not 0 <= value <= CHILD_FLAG:
            raise ValueError("next ID must be within the legacy fixture namespace")
        with self._lock:
            self._next_id = value

    def snapshot(self) -> dict:
        """Checkpoint metadata; call at a quiescent simulation barrier."""
        with self._lock:
            if self._constructing or self._construction_failed:
                raise RuntimeError("Cannot checkpoint incomplete or failed actor construction")
            state = {
                "next_agent": self._next_agent,
                "next_market": self._next_market,
                "next_legacy": self._next_id,
                "roots": {key: owner.snapshot() for key, owner in self._roots.items()},
                "children": {key: owner.snapshot() for key, owner in self._children.items()},
            }
            if self.actor_plan is not None:
                state["actor_plan"] = self.actor_plan.snapshot()
                state["claimed_agents"] = sorted(self._claimed_agents)
                state["claimed_markets"] = sorted(self._claimed_markets)
            return state

    def restore_snapshot(self, snapshot: dict) -> None:
        """Restore standalone fixture state, never replace live production owners.

        Production checkpoints pickle the shared object graph and validate its
        snapshot instead of calling this method.
        """
        fields = {"next_agent", "next_market", "next_legacy", "roots", "children"}
        planned_fields = {"actor_plan", "claimed_agents", "claimed_markets"}
        if set(snapshot) not in (fields, fields | planned_fields):
            raise ValueError("Invalid ID allocator snapshot")
        for name, limit in (
            ("next_agent", MAX_AGENT_ID + 1),
            ("next_market", MAX_MARKET_ID + 1),
            ("next_legacy", CHILD_FLAG),
        ):
            value = snapshot[name]
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError(f"Invalid ID counter: {name}")
        roots = {key: OwnedOrderIds.restore(value) for key, value in snapshot["roots"].items()}
        children = {
            key: MarketChildIds.restore(value) for key, value in snapshot["children"].items()
        }
        if any(type(key) is not int or key != owner.owner_id for key, owner in roots.items()):
            raise ValueError("Root allocator owner mismatch")
        if any(type(key) is not int or key != owner.market_id for key, owner in children.items()):
            raise ValueError("Child allocator owner mismatch")
        plan = None
        claimed_agents: set[int] = set()
        claimed_markets: set[int] = set()
        if "actor_plan" in snapshot:
            plan = StableIdPlan.restore(snapshot["actor_plan"])
            for kind, keys, claimed in (
                ("agent", plan.agents, claimed_agents),
                ("market", plan.markets, claimed_markets),
            ):
                values = snapshot[f"claimed_{kind}s"]
                if (
                    snapshot[f"next_{kind}"] != len(keys)
                    or not isinstance(values, list)
                    or any(type(value) is not int or not 0 <= value < len(keys) for value in values)
                    or len(values) != len(set(values))
                ):
                    raise ValueError(f"Invalid planned {kind} claims")
                claimed.update(values)
        with self._lock:
            self.actor_plan = plan
            self._claimed_agents = claimed_agents
            self._claimed_markets = claimed_markets
            self._constructing = set()
            self._construction_failed = False
            self._next_agent = snapshot["next_agent"]
            self._next_market = snapshot["next_market"]
            self._next_id = snapshot["next_legacy"]
            self._roots = roots
            self._children = children

    def __getstate__(self) -> dict:
        # Preserve references to the *same* allocator objects held by agents
        # and markets. Rebuilding them here would break ownership on resume.
        with self._lock:
            if self._constructing or self._construction_failed:
                raise RuntimeError("Cannot serialize incomplete or failed actor construction")
            state = self.__dict__.copy()
            state["_roots"] = dict(self._roots)
            state["_children"] = dict(self._children)
            state["_claimed_agents"] = set(self._claimed_agents)
            state["_claimed_markets"] = set(self._claimed_markets)
            state["_constructing"] = set()
        state.pop("_lock")
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = Lock()


_active: ContextVar[IdGenerator | None] = ContextVar("daedalus_id_generator", default=None)
_legacy = IdGenerator()


class _ActiveIdGenerator:
    """Resolve actor construction and standalone fixtures to the active run."""

    @staticmethod
    def _owner() -> IdGenerator:
        return _active.get() or _legacy

    def next_agent(self) -> int:
        return self._owner().next_agent()

    def next_market(self) -> int:
        return self._owner().next_market()

    def root_ids_for(self, agent_id: int) -> OwnedOrderIds:
        return self._owner().root_ids_for(agent_id)

    def child_ids_for(self, market_id: int) -> MarketChildIds:
        return self._owner().child_ids_for(market_id)

    def next(self) -> int:
        return self._owner().next()

    def peek_next_id(self) -> int:
        return self._owner().peek_next_id()

    def restore_next_id(self, value: int) -> None:
        self._owner().restore_next_id(value)

    def snapshot(self) -> dict:
        return self._owner().snapshot()

    def restore_snapshot(self, snapshot: dict) -> None:
        self._owner().restore_snapshot(snapshot)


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
        generator = getattr(self, "id_generator", None)
        if generator is None:
            return method(self, *args, **kwargs)
        with use_id_generator(generator):
            return method(self, *args, **kwargs)

    return wrapped
