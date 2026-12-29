"""Replay frozen synthetic exchange arrivals without agents, workers or repositories."""

from __future__ import annotations

import cProfile
import hashlib
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext
from typing import Any

from marketsim.analysis.matching_transcript import MatchingTranscript
from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import MarketBatch, MatchingBackend
from marketsim.market.fourheap.exchange_events import CancelAllOrders, CancelOrder, ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MAX_AGENT_ID, MarketChildIds, OwnedOrderIds
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.seed import stream_rng
from marketsim.utils.tick_phases import TickContext


@dataclass(frozen=True, slots=True)
class MatchingCase:
    workload: str
    mode: str
    agents: int
    ticks: int
    seed: int

    WORKLOADS = ("resting", "crossing", "mixed")
    MODES = ("continuous", "discrete")

    def __post_init__(self) -> None:
        if self.workload not in self.WORKLOADS or self.mode not in self.MODES:
            raise ValueError("Unknown matching workload or mode")
        if not 2 <= self.agents <= MAX_AGENT_ID + 1 or self.ticks < 2 or self.seed < 0:
            raise ValueError("Require at least two agents, two ticks and a nonnegative seed")

    @property
    def name(self) -> str:
        return f"{self.workload}_{self.mode}_agents{self.agents}_seed{self.seed}"


class MatchingWorkload:
    """Versioned synthetic, already ordered input; never use a simulated market's RNG.

    Each synthetic participant has independent event and priority streams. Adding
    an owner cannot affect earlier owners' intents or their relative order.
    This is not a second implementation of EventQueue: the benchmark starts
    *after* queue ordering, with a reproducible artificial sequence.
    """

    VERSION = 1
    ASSET = 7
    DAY = 0

    def __init__(self, case: MatchingCase) -> None:
        self.case = case
        owners = tuple(range(case.agents))
        ids = {owner: OwnedOrderIds(owner_id=owner) for owner in owners}
        streams = {owner: stream_rng(case.seed, "matching-benchmark-v1", owner) for owner in owners}
        priorities = {
            owner: stream_rng(case.seed, "matching-benchmark-priority-v1", owner)
            for owner in owners
        }
        latest: dict[int, int] = {}
        batches = []
        with localcontext(Context(prec=28)):
            for tick in range(case.ticks):
                ranked = []
                # Include empty batches (with potential expirations) in mixed flow.
                for owner in owners if case.workload != "mixed" or tick % 17 != 16 else ():
                    rng = streams[owner]
                    common = dict(asset_id=self.ASSET, day=self.DAY, time=tick, agent_id=owner)
                    side = 1 if owner % 2 == 0 else -1
                    offset = int(rng.integers(1, 21))
                    quantity = int(rng.integers(1, 21))
                    action = int(rng.integers(0, 10))
                    crossing = case.workload == "crossing" or (
                        case.workload == "mixed" and tick > 1 and action >= 7
                    )
                    cents = 10000 + side * offset * (1 if crossing else -1)
                    price = Price(Decimal(cents).scaleb(-2))
                    control = dict(**common, request_id=f"{tick}:{owner}")
                    if case.workload == "mixed" and owner in latest and action == 0:
                        event = CancelOrder(**control, root_order_id=latest[owner])
                    elif case.workload == "mixed" and owner in latest and action == 1:
                        fresh = ids[owner].next_root()
                        event = ModifyOrder(
                            **control,
                            root_order_id=latest[owner],
                            replacement_order_id=fresh,
                            new_price=price,
                            new_total_quantity=quantity,
                        )
                        latest[owner] = fresh
                    elif case.workload == "mixed" and tick and action == 2:
                        event = CancelAllOrders(**control, resting_before_tick=tick)
                    else:
                        root = ids[owner].next_root()
                        latest[owner] = root
                        expiry = (
                            tick + int(rng.integers(1, 7)) if case.workload == "mixed" else None
                        )
                        event = Order(
                            **common,
                            order_id=root,
                            order_type=side,
                            price=price,
                            quantity=quantity,
                            valid_until=expiry,
                        )
                    ranked.append((int(priorities[owner].bit_generator.random_raw()), owner, event))
                events = tuple(event for _, _, event in sorted(ranked))
                for position, event in enumerate(events, 1):
                    if isinstance(event, Order):
                        event.seq_num = position
                batches.append(
                    MarketBatch(self.ASSET, self.DAY, tick, case.mode, frozenset(owners), events)
                )
        self._batches = tuple(batches)
        self.arrivals = sum(len(batch.events) for batch in self._batches)
        self.orders = sum(
            isinstance(event, Order) for batch in self._batches for event in batch.events
        )
        self.sha256 = self.fingerprint()

    def fingerprint(self) -> str:
        return MatchingTranscript.digest(
            {
                "version": self.VERSION,
                "case": asdict(self.case),
                "asset": self.ASSET,
                "day": self.DAY,
                "batches": [MatchingTranscript.value(batch.events) for batch in self._batches],
            }
        )

    def fresh_batches(self) -> tuple[MarketBatch, ...]:
        # A matcher takes ownership of mutable Order objects. Never let it
        # mutate the fixture, nor feed Python-mutated orders to Rust.
        return deepcopy(self._batches)


class MatchingMismatch(ValueError):
    """A deterministic acceptance failure, not a performance regression."""


class MatchingReplay:
    STAGES = ("expiry", "match", "publication", "depth_queries")
    DEPTH_VOLUMES = (1, 10, 100, 1000)

    def __init__(
        self, workload: MatchingWorkload, backend: MatchingBackend, *, timed: bool
    ) -> None:
        self.workload = workload
        self.backend = backend
        self.child_ids = MarketChildIds(workload.ASSET)
        self.audit = ExchangeAudit(workload.ASSET, workload.DAY)
        self.book = backend.create_book(
            asset_id=workload.ASSET, child_ids=self.child_ids, audit=self.audit
        )
        self.book.start_resting_replication()
        self.timings = PhaseTimings(enabled=timed)
        self.timings.begin_day(workload.DAY)
        # No nested/intrusive timings in the matcher, even if .env enables them.
        self.match_timings = PhaseTimings(enabled=False)
        self.peak_resting = 0
        self._hash = hashlib.sha256()

    def _record(self, value: Any) -> None:
        # Fixed-length digests give unambiguous boundaries to the rolling hash.
        self._hash.update(bytes.fromhex(MatchingTranscript.digest(value)))

    def publication(self) -> tuple:
        with self.timings.measure("publication"):
            report = (
                self.book.drain_resting_changes(),
                self.book.resting_order_count(),
                self.book.get_best_bid(),
                self.book.get_best_ask(),
            )
        self.peak_resting = max(self.peak_resting, report[1])
        return report

    def step(
        self, batch: MarketBatch, *, inspect: bool, profiler: cProfile.Profile | None = None
    ) -> dict:
        self.audit.tick = batch.tick
        execution_start = len(self.audit.executions)
        arrival_start = len(self.audit.arrivals)
        command_start = len(self.audit.command_results)
        with TickContext.worker_preparation(
            day=batch.day, tick=batch.tick, asset_id=batch.asset_id
        ):
            with self.timings.measure("expiry"):
                self.book.cancel_outdated_orders(current_time=batch.tick)
            before = self.publication()
            pre_resting = (
                MatchingTranscript.value(tuple(self.book.resting_orders())) if inspect else None
            )
        # Exchange ingress is deliberately outside matching timing.
        for event in batch.events:
            if isinstance(event, Order):
                self.audit.register_submission(order=event)
        with TickContext.worker_execution(day=batch.day, tick=batch.tick, asset_id=batch.asset_id):
            kwargs = dict(batch=batch, book=self.book, audit=self.audit, timings=self.match_timings)
            with self.timings.measure("match"):
                result = (
                    self.backend.match(**kwargs)
                    if profiler is None
                    else profiler.runcall(self.backend.match, **kwargs)
                )
            after = self.publication()
            with self.timings.measure("depth_queries"):
                depth = tuple(
                    (self.book.get_bid_at_volume(volume), self.book.get_ask_at_volume(volume))
                    for volume in self.DEPTH_VOLUMES
                )
        # Validation and hashing never enter a timed scope. Capture now so no
        # later mutation can alter an earlier tick's result or order values.
        snapshot = MatchingTranscript.value(
            {
                "tick": batch.tick,
                "preparation": before,
                "match": result,
                "publication": after,
                "depth": depth,
                "input_after_match": batch.events,
                "midprices": dict(self.book.midprices),
                "allocator": self.child_ids.snapshot(),
                "audit_events": {
                    "executions": self.audit.executions[execution_start:],
                    "arrivals": self.audit.arrivals[arrival_start:],
                    "commands": self.audit.command_results[command_start:],
                    "event_seq": self.audit.event_seq,
                    "arrival_seq": self.audit.arrival_seq,
                    "execution_seq": self.audit.execution_seq,
                },
            }
        )
        self._record(snapshot)
        if inspect:
            snapshot.update(
                pre_resting=pre_resting,
                resting=MatchingTranscript.value(tuple(self.book.resting_orders())),
            )
        return snapshot

    def finish(self) -> tuple[str, dict, dict]:
        terminal = MatchingTranscript.value(
            {"audit": self.audit, "resting": tuple(self.book.resting_orders())}
        )
        self._record(terminal)
        counts = {
            "arrivals": self.workload.arrivals,
            "submitted_orders": len(self.audit.submitted_orders),
            "executions": len(self.audit.executions),
            "remainders": len(self.audit.remainders),
            "commands": len(self.audit.command_results),
            "commands_applied": sum(row.status == "APPLIED" for row in self.audit.command_results),
            "commands_rejected": sum(
                row.status == "REJECTED" for row in self.audit.command_results
            ),
            "cancellations": len(self.audit.cancellations),
            "expirations": sum(
                row[0] == "VALIDITY_EXPIRED" for row in self.audit.cancellations.values()
            ),
            "peak_resting": self.peak_resting,
            "final_resting": self.book.resting_order_count(),
        }
        return self._hash.hexdigest(), counts, terminal

    @classmethod
    def accept(
        cls, workload: MatchingWorkload, reference: MatchingBackend, candidate: MatchingBackend
    ) -> tuple[str, dict]:
        """Untimed lockstep acceptance. Compare full book at both barriers."""
        with localcontext(Context(prec=28)):
            a, b = cls(workload, reference, timed=False), cls(workload, candidate, timed=False)
            for left, right in zip(workload.fresh_batches(), workload.fresh_batches(), strict=True):
                expected = a.step(left, inspect=True)
                actual = b.step(right, inspect=True)
                for section, value in expected.items():
                    if MatchingTranscript.canonical(
                        actual[section]
                    ) != MatchingTranscript.canonical(value):
                        raise MatchingMismatch(
                            f"{workload.case.name}: tick {left.tick}, {section} differs"
                        )
            expected_hash, counts, expected_end = a.finish()
            actual_hash, actual_counts, actual_end = b.finish()
            for section, value in expected_end.items():
                if MatchingTranscript.canonical(
                    actual_end[section]
                ) != MatchingTranscript.canonical(value):
                    raise MatchingMismatch(f"{workload.case.name}: terminal {section} differs")
            if actual_hash != expected_hash or actual_counts != counts:
                raise MatchingMismatch(f"{workload.case.name}: transcript digest or counts differ")
            return expected_hash, counts

    @classmethod
    def run(
        cls,
        workload: MatchingWorkload,
        backend: MatchingBackend,
        *,
        expected_hash: str | None = None,
        profiler: cProfile.Profile | None = None,
    ) -> tuple[str, dict, dict]:
        """Fresh book for every sample; timed samples verify their own transcript."""
        with localcontext(Context(prec=28)):
            replay = cls(workload, backend, timed=profiler is None)
            for batch in workload.fresh_batches():
                replay.step(batch, inspect=False, profiler=profiler)
            fingerprint, counts, _ = replay.finish()
        if expected_hash is not None and fingerprint != expected_hash:
            raise MatchingMismatch(
                f"{workload.case.name}: replay transcript differs from accepted reference"
            )
        durations = {stage: replay.timings.duration(stage) for stage in cls.STAGES}
        return fingerprint, counts, durations
