"""Insertion-invariant, tick-isolated exchange event scheduling with an explicit close barrier.

The simulator already collects agent actions before it calls market.step(). The
queue atomically seals a tick before handing its batch to matching. Distributed
orchestrators must await all expected producer completions BEFORE sealing; a
late submission or command for a sealed tick is an error, never silently deferred.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, replace
from json import dumps
from threading import Lock
from typing import TYPE_CHECKING

from marketsim.market.fourheap.exchange_events import (
    COMMAND_TYPES,
    Command,
    ModifyOrder,
    OwnOrderObservation,
)
from marketsim.utils.seed import counter_rng, philox_rng
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order


@dataclass(frozen=True, slots=True)
class SealedArrivals:
    """Detached, exclusively owned arrivals for one already closed queue tick.

    The tuple membership is fixed, but Order objects remain mutable: the
    ordering stage assigns seq_num and matching subsequently owns them.
    No clock, RNG object, lock, queue or pending future order is transferred.
    """

    asset_id: int | None
    tick: int
    seed: int
    orders: tuple[Order, ...]
    commands: tuple[Command, ...]


@dataclass(frozen=True, slots=True)
class QueueOrdering:
    """Identity-only ordering receipt; not another copy of exchange orders."""

    asset_id: int | None
    tick: int
    seed: int
    canonical_ids: tuple[int, ...]
    shuffled_ids: tuple[int, ...]
    shuffled_events: tuple[tuple[str, int | tuple[int, str]], ...] | None = None

    def snapshot(self) -> dict:
        """Preserve the existing public debug_snapshot format byte-for-value."""
        result = {
            "tick": self.tick,
            "seed": self.seed,
            "canonical_ids": self.canonical_ids,
            "shuffled_ids": self.shuffled_ids,
        }
        if self.shuffled_events is not None:
            result["shuffled_events"] = self.shuffled_events
        return result

    def validate_for(self, *, arrivals: SealedArrivals) -> None:
        """Check the reply's clock and membership without rerunning priorities."""
        if (self.asset_id, self.tick, self.seed) != (
            arrivals.asset_id,
            arrivals.tick,
            arrivals.seed,
        ):
            raise ValueError("Queue ordering receipt disagrees with sealed arrivals")
        expected = Counter(EventQueue._order_identity(order) for order in arrivals.orders)
        if Counter(self.canonical_ids) != expected or Counter(self.shuffled_ids) != expected:
            raise ValueError("Queue ordering receipt has different order membership")
        if arrivals.commands:
            expected_commands = Counter(
                (type(command).__name__, command.identity) for command in arrivals.commands
            )
            mixed = self.shuffled_events
            if (
                mixed is None
                or tuple(identity for kind, identity in mixed if kind == "Order")
                != self.shuffled_ids
                or Counter((kind, identity) for kind, identity in mixed if kind != "Order")
                != expected_commands
            ):
                raise ValueError("Queue ordering receipt has different command membership")
        elif self.shuffled_events is not None:
            raise ValueError("Unexpected commands in queue ordering receipt")


class _TrackedRandom:
    """Legacy queue.rand API backed entirely by Philox, not Mersenne Twister.

    This is a seed/state compatibility facade. Order priorities use addressed
    Philox counters, so calling random() here does not affect a tick.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed(seed)

    def seed(self, a: int | None = None, version: int = 2) -> None:
        del version  # signature compatible with random.Random.seed
        self.seed_value = 0 if a is None else int(a)
        self._rng = philox_rng(self.seed_value)

    def random(self) -> float:
        return float(self._rng.random())

    def getstate(self) -> tuple:
        state = self._rng.bit_generator.state
        return (
            self.seed_value,
            tuple(int(v) for v in state["state"]["counter"]),
            tuple(int(v) for v in state["state"]["key"]),
            tuple(int(v) for v in state["buffer"]),
            int(state["buffer_pos"]),
            int(state["has_uint32"]),
            int(state["uinteger"]),
        )


class EventQueue:
    def __init__(self, rand_seed: int | None = None, *, asset_id: int | None = None):
        # Simulator.sod() sets an independent market/day seed on this object.
        self.rand = _TrackedRandom(0 if rand_seed is None else rand_seed)
        self.asset_id = asset_id
        # The unarrived inbox is private to the exchange.
        self._scheduled_activities = defaultdict(list)
        self._scheduled_commands: dict[int, dict[tuple[int, str], Command]] = {}
        # Derived, bucket-local immutable observations. Only changed arrival
        # buckets need rebuilding; the scheduled inbox remains authoritative.
        self._pending_order_views: dict[int, dict[int, tuple[OwnOrderObservation, ...]]] = {}
        self._pending_command_views: dict[int, dict[int, tuple[Command, ...]]] = {}
        self._closed_through = -1
        self._lock = Lock()
        # Smallest useful checkpoint/debug record: just the most recent batch.
        self.last_batch: dict | None = None

    @property
    def scheduled_activities(self):
        """Legacy standalone diagnostics; never an agent observation API."""
        if TickContext.current() is not None:
            raise RuntimeError("The unarrived exchange inbox is private during a managed tick")
        self._pending_order_views.clear()
        return self._scheduled_activities

    @scheduled_activities.setter
    def scheduled_activities(self, value):
        if TickContext.current() is not None:
            raise RuntimeError("The unarrived exchange inbox is private during a managed tick")
        self._scheduled_activities = value
        self._pending_order_views.clear()

    def schedule_activity(self, order: Order | Command, *, _from_market: bool = False):
        if isinstance(order, COMMAND_TYPES):
            self.schedule_command(order, _from_market=_from_market)
            return
        TickContext.require_submission(order, asset_id=self.asset_id)
        if TickContext.current() is not None and not _from_market:
            raise RuntimeError("Managed orders must be submitted through the market")
        tick = int(order.time)
        with self._lock:
            if tick <= self._closed_through:
                raise RuntimeError(
                    f"Cannot submit order {getattr(order, 'order_id', None)} "
                    f"for sealed tick {tick}; last sealed tick={self._closed_through}"
                )
            self._scheduled_activities[tick].append(order)
            self._pending_order_views.pop(tick, None)

    def schedule_command(self, command: Command, *, _from_market: bool = False) -> None:
        if not isinstance(command, COMMAND_TYPES):
            raise TypeError("Unsupported exchange command")
        TickContext.require_submission(command, asset_id=self.asset_id)
        if TickContext.current() is not None and not _from_market:
            raise RuntimeError("Managed commands must be submitted through the market")
        with self._lock:
            if command.time <= self._closed_through:
                raise RuntimeError(f"Cannot submit command for sealed tick {command.time}")
            bucket = self._scheduled_commands.setdefault(command.time, {})
            if command.identity in bucket:
                raise ValueError(f"Duplicate exchange command identity: {command.identity}")
            bucket[command.identity] = command
            self._pending_command_views.pop(command.time, None)

    def own_pending_orders(
        self, *, agent_id: int, current_time: int
    ) -> tuple[OwnOrderObservation, ...]:
        """Return detached observations of only the requesting owner's orders.

        The caller must enforce the decision/execution barrier; the lock guards
        the inbox, not concurrently mutated LOB orders. No queue references leak.
        An unarrived instruction remains a potential exposure until the venue
        processes it; never infer that it has been cancelled from its validity.
        """
        context = TickContext.require_owner(agent_id, tick=current_time)
        with self._lock:
            if context is None:
                # The standalone inbox exposes mutable objects for diagnostics.
                observations = [
                    OwnOrderObservation.from_order(order, awaiting_arrival=True)
                    for tick, orders in self._scheduled_activities.items()
                    if tick >= current_time
                    for order in orders
                    if order.agent_id == agent_id and order.quantity > 0
                ]
            else:
                observations = []
                for tick, orders in self._scheduled_activities.items():
                    if tick < current_time:
                        continue
                    partition = self._pending_orders_at(tick=tick, orders=orders)
                    observations.extend(partition.get(agent_id, ()))
        return tuple(sorted(observations, key=lambda order: order.order_id))

    def own_pending_commands(self, *, agent_id: int, current_time: int) -> tuple[Command, ...]:
        """Owner-scoped copies of control requests awaiting exchange arrival."""
        context = TickContext.require_owner(agent_id, tick=current_time)
        with self._lock:
            if context is None:
                commands = [
                    replace(command)
                    for tick, bucket in self._scheduled_commands.items()
                    if tick >= current_time
                    for command in bucket.values()
                    if command.agent_id == agent_id
                ]
            else:
                commands = []
                for tick, bucket in self._scheduled_commands.items():
                    if tick < current_time:
                        continue
                    partition = self._pending_commands_at(tick=tick, bucket=bucket)
                    commands.extend(partition.get(agent_id, ()))
        return tuple(sorted(commands, key=lambda command: (command.time, command.request_id)))

    def _pending_orders_at(self, *, tick: int, orders: list[Order]) -> dict:
        """Caller holds the inbox lock. Rebuild only an invalidated bucket."""
        partition = self._pending_order_views.get(tick)
        if partition is None:
            by_owner: dict[int, list[OwnOrderObservation]] = defaultdict(list)
            for order in orders:
                if order.quantity > 0:
                    by_owner[order.agent_id].append(
                        OwnOrderObservation.from_order(order, awaiting_arrival=True)
                    )
            partition = {
                owner: tuple(sorted(rows, key=lambda row: row.order_id))
                for owner, rows in by_owner.items()
            }
            self._pending_order_views[tick] = partition
        return partition

    def _pending_commands_at(self, *, tick: int, bucket: dict) -> dict:
        """Caller holds the inbox lock; preserve detached immutable commands."""
        partition = self._pending_command_views.get(tick)
        if partition is None:
            by_owner: dict[int, list[Command]] = defaultdict(list)
            for command in bucket.values():
                by_owner[command.agent_id].append(replace(command))
            partition = {
                owner: tuple(sorted(rows, key=lambda row: (row.time, row.request_id)))
                for owner, rows in by_owner.items()
            }
            self._pending_command_views[tick] = partition
        return partition

    def pending_observation_partitions(
        self, *, tick: int
    ) -> tuple[dict[int, tuple[OwnOrderObservation, ...]], dict[int, tuple[Command, ...]]]:
        """Read only nonempty owner partitions of the frozen pre-dispatch inbox.

        The existing bucket invalidations on admission and drain are the only
        mutation source. No pending instruction ledger is added.
        """
        TickContext.require_coordinator_decision(tick=tick)
        with self._lock:
            orders: dict[int, list[OwnOrderObservation]] = defaultdict(list)
            commands: dict[int, list[Command]] = defaultdict(list)
            for arrival, scheduled in self._scheduled_activities.items():
                if arrival >= tick:
                    for owner, rows in self._pending_orders_at(
                        tick=arrival, orders=scheduled
                    ).items():
                        orders[owner].extend(rows)
            for arrival, bucket in self._scheduled_commands.items():
                if arrival >= tick:
                    for owner, rows in self._pending_commands_at(
                        tick=arrival, bucket=bucket
                    ).items():
                        commands[owner].extend(rows)
            return (
                {
                    owner: tuple(sorted(rows, key=lambda row: row.order_id))
                    for owner, rows in orders.items()
                },
                {
                    owner: tuple(sorted(rows, key=lambda row: (row.time, row.request_id)))
                    for owner, rows in commands.items()
                },
            )

    def pending_routing_conflicts(
        self,
        *,
        agent_id: int,
        current_time: int,
        root_ids: Collection[int],
        command_keys: Collection[tuple[int, str]],
    ) -> tuple[set[int], set[tuple[int, str]]]:
        """Check candidate IDs against the authoritative unarrived commands.

        Routing needs identities, not sorted/canonicalized observation copies.
        Command identities can be probed directly by arrival tick and owner.
        Pending replacements reserve roots even in another authorized market.
        No additional ledger or cached reservation state is maintained.
        """
        TickContext.require_owner(agent_id, tick=current_time)
        reserved: set[int] = set()
        duplicates: set[tuple[int, str]] = set()
        with self._lock:
            for time, request_id in command_keys:
                if time >= current_time and (agent_id, request_id) in self._scheduled_commands.get(
                    time, {}
                ):
                    duplicates.add((time, request_id))
            if root_ids:
                for time, bucket in self._scheduled_commands.items():
                    if time < current_time:
                        continue
                    for command in bucket.values():
                        if (
                            isinstance(command, ModifyOrder)
                            and command.agent_id == agent_id
                            and command.replacement_order_id in root_ids
                        ):
                            reserved.add(command.replacement_order_id)
        return reserved, duplicates

    def seal_tick(self, current_time: int) -> None:
        """Declare that all producers have finished submitting for this tick.

        The caller must enforce the producer-completion barrier. This is a local
        atomic close, *not* an interprocess coordination primitive.
        """
        TickContext.require(TickPhase.SEAL, asset_id=self.asset_id, tick=current_time)
        with self._lock:
            self._closed_through = max(self._closed_through, current_time)

    def step(self) -> list[Order | Command]:
        raise NotImplementedError

    @staticmethod
    def _canonical_order_key(order: Order) -> tuple:
        """Stable ordering independent of concurrent queue append timing."""
        valid_until = getattr(order, "valid_until", None)
        parent_id = getattr(order, "parent_id", None)
        return (
            int(getattr(order, "day", 0)),
            int(order.time),
            int(getattr(order, "agent_id", -1)),
            int(getattr(order, "asset_id", -1)),
            int(getattr(order, "order_type", 0)),
            getattr(order, "price", 0),
            int(getattr(order, "quantity", 0)),
            -1 if valid_until is None else int(valid_until),
            -1 if parent_id is None else int(parent_id),
            int(getattr(order, "order_id", getattr(order, "number", 0))),
        )

    def _tick_seed(self, current_time: int) -> int:
        # Its base is already derived from simulation seed, logical market and
        # day by Simulator.sod(). Never use hash(), clock, process or RNG state.
        payload = (f"daedalus-event-tick-v1|{self.rand.seed_value}|{current_time}").encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")

    @staticmethod
    def _order_identity(order: Order) -> int:
        # The number fallback supports existing lightweight queue test fixtures.
        # Production orders carry a globally unique, signed-BIGINT order_id.
        return int(getattr(order, "order_id", getattr(order, "number", None)))

    @staticmethod
    def _order_priority(tick_seed: int, order_id: int) -> int:
        """Address an order directly, without consuming a shared random stream."""
        rng = counter_rng(tick_seed, "event_queue_priority", "order", order_id)
        return int(rng.bit_generator.random_raw())

    def drain_sealed(self, *, current_time: int) -> SealedArrivals:
        """Detach this tick only, after the managed global seal barrier."""
        context = TickContext.require(
            TickPhase.EXECUTION, asset_id=self.asset_id, tick=current_time
        )
        # Standalone callers still auto-seal. Managed ticks require the global barrier.
        with self._lock:
            if context is not None and self._closed_through < current_time:
                raise RuntimeError("Managed exchange batch has not been sealed")
            self._closed_through = max(self._closed_through, current_time)
            activities = self._scheduled_activities.pop(current_time, [])
            commands = list(self._scheduled_commands.pop(current_time, {}).values())
            self._pending_order_views.pop(current_time, None)
            self._pending_command_views.pop(current_time, None)
            seed = self._tick_seed(current_time)
        return SealedArrivals(self.asset_id, current_time, seed, tuple(activities), tuple(commands))

    @staticmethod
    def order_sealed(*, arrivals: SealedArrivals) -> tuple[list[Order | Command], QueueOrdering]:
        """The single ordering implementation, used locally or in a worker.

        Address priorities by the same logical seed and order/command
        identity as before. No process-specific RNG or mutable RNG stream.
        """
        TickContext.require(TickPhase.EXECUTION, asset_id=arrivals.asset_id, tick=arrivals.tick)
        activities = list(arrivals.orders)
        activities.sort(key=EventQueue._canonical_order_key)
        canonical_ids = tuple(EventQueue._order_identity(order) for order in activities)
        tick_seed = arrivals.seed

        def priority_key(event: Order | Command) -> tuple:
            if isinstance(event, COMMAND_TYPES):
                # Separate domain: adding a command cannot shift order priorities.
                # JSON encodes an unambiguous semantic identity, not a draw counter.
                identity = dumps(event.identity, separators=(",", ":"))
                rng = counter_rng(tick_seed, "exchange_command_priority", identity, 0)
                return int(rng.bit_generator.random_raw()), 1, event.identity
            order_id = EventQueue._order_identity(event)
            return EventQueue._order_priority(tick_seed, order_id), 0, order_id

        activities.extend(arrivals.commands)
        # Interleave orders and control requests by addressed priorities. Existing
        # order-only batches retain their exact historical ordering contract.
        activities.sort(key=priority_key)
        for seq_num, event in enumerate(activities, start=1):
            if not isinstance(event, COMMAND_TYPES):
                event.seq_num = seq_num
        receipt = QueueOrdering(
            asset_id=arrivals.asset_id,
            tick=arrivals.tick,
            seed=tick_seed,
            canonical_ids=canonical_ids,
            shuffled_ids=tuple(
                EventQueue._order_identity(event)
                for event in activities
                if not isinstance(event, COMMAND_TYPES)
            ),
            shuffled_events=(
                tuple(
                    (type(event).__name__, event.identity)
                    if isinstance(event, COMMAND_TYPES)
                    else ("Order", EventQueue._order_identity(event))
                    for event in activities
                )
                if arrivals.commands
                else None
            ),
        )
        return activities, receipt

    def record_ordering(self, *, receipt: QueueOrdering) -> None:
        """Publish the identity-only receipt to the owning queue's diagnostics."""
        TickContext.require(TickPhase.EXECUTION, asset_id=self.asset_id, tick=receipt.tick)
        with self._lock:
            if (
                receipt.asset_id != self.asset_id
                or receipt.tick > self._closed_through
                or receipt.seed != self._tick_seed(receipt.tick)
            ):
                raise ValueError("Queue ordering receipt belongs to a different sealed tick")
            self.last_batch = receipt.snapshot()

    def get_activities(self, current_time: int) -> list[Order | Command]:
        """Sequential/standalone compatibility; uses the same ordering code."""
        arrivals = self.drain_sealed(current_time=current_time)
        activities, receipt = self.order_sealed(arrivals=arrivals)
        self.record_ordering(receipt=receipt)
        return activities

    def debug_snapshot(self) -> dict:
        """Portable snapshot sufficient to inspect/reconstruct the last batch."""
        return dict(self.last_batch) if self.last_batch is not None else {}

    def __getstate__(self) -> dict:
        with self._lock:
            state = self.__dict__.copy()
            state.pop("_scheduled_activities", None)
            state["scheduled_activities"] = defaultdict(
                list,
                {tick: list(orders) for tick, orders in self._scheduled_activities.items()},
            )
            state["_scheduled_commands"] = {
                tick: dict(commands) for tick, commands in self._scheduled_commands.items()
            }
        state.pop("_lock", None)
        state.pop("_pending_order_views", None)
        state.pop("_pending_command_views", None)
        # Persist the seed explicitly for independently keyed per-tick streams.
        # The Philox state is serialized by its NumPy Generator.
        state["_saved_base_seed"] = self.rand.seed_value
        return state

    def __setstate__(self, state: dict) -> None:
        base_seed = state.pop("_saved_base_seed", None)
        pending = state.pop("scheduled_activities", None)
        self.__dict__.update(state)
        self.__dict__.setdefault("asset_id", None)
        self.__dict__.setdefault(
            "_scheduled_activities", pending if pending is not None else defaultdict(list)
        )
        self.__dict__.setdefault("_scheduled_commands", {})
        self._pending_order_views = {}
        self._pending_command_views = {}
        if base_seed is not None:
            self.rand.seed_value = base_seed
        self._lock = Lock()
