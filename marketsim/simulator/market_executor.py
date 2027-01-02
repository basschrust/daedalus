"""Persistent, run-local process shards for independent exchange matching.

The coordinator owns submissions, the seal barrier, publication and accounts.
Each worker owns the matching book and child allocator for its session shard.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from decimal import Context, Decimal, getcontext, localcontext
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.audit_transport import AuditDelta
from marketsim.market.execution.backend_spec import MatchingBackendSpec
from marketsim.market.execution.book_updates import BookPhase, RestingBookDelta
from marketsim.market.execution.matching import (
    MatchingBackend,
    MatchResult,
    PythonMatchingBackend,
    SealedMarketBatch,
)
from marketsim.market.execution.remote_book import RemoteBook
from marketsim.market.fourheap.event_queue import QueueOrdering
from marketsim.market.fourheap.exchange_events import COMMAND_TYPES
from marketsim.market.fourheap.order import MatchedOrder
from marketsim.utils.distributed_ids import MarketChildIds
from marketsim.utils.native_component_profile import NativeProfileSettings
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickController, TickPhase

if TYPE_CHECKING:
    from marketsim.market.instruments.security import Security


Operation = BookPhase


@dataclass(frozen=True, slots=True)
class MarketSeed:
    asset_id: int
    backend: MatchingBackendSpec | MatchingBackend
    child_ids: dict[str, int]


@dataclass(frozen=True, slots=True)
class MarketTask:
    asset_id: int
    batch: SealedMarketBatch | None = None
    submissions: tuple[dict, ...] = ()


@dataclass(frozen=True, slots=True)
class MarketRequest:
    day: int
    tick: int
    operation: Operation
    tasks: tuple[MarketTask, ...]
    decimal: Context
    profile: bool
    initialization: tuple[MarketSeed, ...] | None = None
    native_settings: NativeProfileSettings | None = None


@dataclass(frozen=True, slots=True)
class MarketReply:
    asset_id: int
    audit: AuditDelta
    book: RestingBookDelta
    child_ids: dict[str, int]
    match: MatchResult | None = None
    midprice: Decimal | float | None = None
    ordering: QueueOrdering | None = None


@dataclass(frozen=True, slots=True)
class MarketResponse:
    day: int
    tick: int
    operation: Operation
    replies: tuple[MarketReply, ...]
    timings: PhaseTimings


@dataclass(frozen=True, slots=True)
class MarketWorkerFailure:
    message: str
    traceback: str


class MarketWorkerState:
    """One local market; no instrument, participant, DB or cross-market references."""

    def __init__(self, *, seed: MarketSeed, day: int) -> None:
        self.asset_id = seed.asset_id
        # Built-in engines are constructed here, not in the coordinator.
        self.backend = (
            seed.backend.create() if isinstance(seed.backend, MatchingBackendSpec) else seed.backend
        )
        self.child_ids = MarketChildIds.restore(seed.child_ids)
        self.audit = ExchangeAudit(asset_id=seed.asset_id, day=day)
        self.book = self.backend.create_book(
            asset_id=seed.asset_id, child_ids=self.child_ids, audit=self.audit
        )
        self.book.start_resting_replication()
        self.next_tick = 0
        self.prepared = False

    def _book_delta(self, *, tick: int, phase: BookPhase) -> RestingBookDelta:
        return RestingBookDelta(
            asset_id=self.asset_id,
            day=self.audit.day,
            tick=tick,
            phase=phase,
            changes=self.book.drain_resting_changes(),
            order_count=self.book.resting_order_count(),
            best_bid=self.book.get_best_bid(),
            best_ask=self.book.get_best_ask(),
        )

    def prepare(self, *, day: int, tick: int, timings: PhaseTimings) -> MarketReply:
        if self.prepared or (day, tick) != (self.audit.day, self.next_tick):
            raise ValueError("Unexpected market preparation clock")
        self.audit.tick = tick
        with TickContext.worker_preparation(day=day, tick=tick, asset_id=self.asset_id):
            self.book.cancel_outdated_orders(current_time=tick)
            with timings.measure("preparation.market_worker.book_delta"):
                book_delta = self._book_delta(tick=tick, phase="prepare")
        self.prepared = True
        return MarketReply(
            asset_id=self.asset_id,
            audit=AuditDelta.drain(audit=self.audit),
            book=book_delta,
            child_ids=self.child_ids.snapshot(),
        )

    def match(self, *, task: MarketTask, timings: PhaseTimings) -> MarketReply:
        sealed = task.batch
        if (
            sealed is None
            or not self.prepared
            or (sealed.asset_id, sealed.day, sealed.tick)
            != (self.asset_id, self.audit.day, self.next_tick)
        ):
            raise ValueError("Unexpected sealed market batch")
        for record in task.submissions:
            identity = record["order_id"]
            if identity in self.audit.submitted_records:
                raise ValueError("Duplicate market submission transfer")
            self.audit.submitted_records[identity] = record
        with TickContext.worker_execution(day=sealed.day, tick=sealed.tick, asset_id=self.asset_id):
            with timings.measure("execution.market_worker.ordering"):
                batch, ordering = sealed.ordered()
            with timings.measure("execution.market_worker.matching"):
                result = self.backend.match(
                    batch=batch, book=self.book, audit=self.audit, timings=timings
                )
        # The backend assigns queue positions even to zero-sized arrivals.
        positions = tuple(
            (event.order_id, self.audit.submitted_records[event.order_id]["seq_num"])
            for event in batch.events
            if not isinstance(event, COMMAND_TYPES)
            and event.order_id in self.audit.submitted_records
        )
        with timings.measure("execution.market_worker.book_delta"):
            book_delta = self._book_delta(tick=batch.tick, phase="match")
        with timings.measure("execution.market_worker.audit_delta"):
            delta = AuditDelta.drain(audit=self.audit, positions=positions)
        self.next_tick += 1
        self.prepared = False
        return MarketReply(
            asset_id=self.asset_id,
            audit=delta,
            book=book_delta,
            child_ids=self.child_ids.snapshot(),
            match=result,
            midprice=self.book.midprices.get(batch.tick),
            ordering=ordering,
        )


class MarketWorker:
    @staticmethod
    def serve(*, connection: Connection, worker_id: int) -> None:
        states: dict[int, MarketWorkerState] = {}
        session: int | None = None
        try:
            while True:
                request: MarketRequest | None = connection.recv()
                if request is None:
                    return
                timings = PhaseTimings(
                    enabled=request.profile, native_settings=request.native_settings
                )
                timings.begin_day(request.day)
                with (
                    localcontext(request.decimal),
                    timings.profile_native(
                        scope=f"market_worker.{request.operation}", tick=request.tick
                    ),
                ):
                    if request.initialization is not None:
                        if request.operation != "prepare" or request.tick != 0:
                            raise ValueError("Market initialization requires the first preparation")
                        with timings.measure("preparation.market_worker.session_refresh"):
                            states = {
                                seed.asset_id: MarketWorkerState(seed=seed, day=request.day)
                                for seed in request.initialization
                            }
                            session = request.day
                    if session != request.day or tuple(states) != tuple(
                        task.asset_id for task in request.tasks
                    ):
                        raise ValueError("Market worker session or membership disagrees")
                    replies = []
                    prefix = "preparation" if request.operation == "prepare" else "execution"
                    with timings.measure(f"{prefix}.market_worker.shard.{worker_id}"):
                        for task in request.tasks:
                            state = states[task.asset_id]
                            if request.operation == "prepare":
                                replies.append(
                                    state.prepare(
                                        day=request.day, tick=request.tick, timings=timings
                                    )
                                )
                            elif request.operation == "match":
                                replies.append(state.match(task=task, timings=timings))
                            else:
                                raise ValueError("Unknown market worker operation")
                connection.send(
                    MarketResponse(
                        request.day, request.tick, request.operation, tuple(replies), timings
                    )
                )
        except EOFError:
            return
        except BaseException as exc:
            try:
                connection.send(MarketWorkerFailure(str(exc), traceback.format_exc()))
            except (OSError, EOFError):
                pass
        finally:
            connection.close()


class ProcessMarketExecutionBackend:
    """Stable process pool; membership refreshed only at session boundaries."""

    def __init__(
        self, *, workers: int, matching: MatchingBackendSpec = MatchingBackendSpec()
    ) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError("DAEDALUS_MARKET_WORKERS must be a positive integer")
        self.workers = workers
        self.matching = matching
        self._context = get_context("spawn")
        self._processes: list[BaseProcess] = []
        self._connections: list[Connection] = []
        self._shards: tuple[tuple[int, ...], ...] = ()
        self._submitted: dict[int, int] = {}
        self._session_day: int | None = None
        self._closed = False

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return tuple(process.pid for process in self._processes if process.pid is not None)

    def _start(self) -> None:
        for index in range(self.workers):
            parent, child = self._context.Pipe()
            process = self._context.Process(
                target=MarketWorker.serve,
                kwargs={"connection": child, "worker_id": index},
                name=f"daedalus-market-{index}",
                daemon=True,
            )
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._processes.append(process)
            self._connections.append(parent)

    def _request(
        self,
        *,
        day: int,
        tick: int,
        operation: Operation,
        tasks: dict[int, MarketTask],
        timings: PhaseTimings,
        seeds: dict[int, MarketSeed] | None = None,
    ) -> dict[int, MarketReply]:
        if self._closed:
            raise RuntimeError("Market executor is closed")
        prefix = "preparation" if operation == "prepare" else "execution"
        responses: dict[int, MarketReply] = {}
        request_bytes = response_bytes = 0
        try:
            with timings.measure(f"{prefix}.market_workers"):
                if not self._connections:
                    with timings.measure("preparation.market_worker.startup"):
                        self._start()
                pending = dict(zip(self._connections, self._shards, strict=True))
                with timings.measure(f"{prefix}.market_worker.dispatch"):
                    for connection, shard in pending.items():
                        with timings.measure(f"{prefix}.market_worker.request_encode"):
                            payload = ForkingPickler.dumps(
                                MarketRequest(
                                    day=day,
                                    tick=tick,
                                    operation=operation,
                                    tasks=tuple(tasks[identity] for identity in shard),
                                    decimal=getcontext().copy(),
                                    profile=timings.enabled,
                                    native_settings=timings.native_settings,
                                    initialization=(
                                        tuple(seeds[identity] for identity in shard)
                                        if seeds is not None
                                        else None
                                    ),
                                )
                            )
                        with timings.measure(f"{prefix}.market_worker.request_transport"):
                            connection.send_bytes(payload)
                        request_bytes += len(payload)
                with timings.measure(f"{prefix}.market_worker.receive"):
                    while pending:
                        with timings.measure(f"{prefix}.market_worker.wait"):
                            ready = wait(list(pending))
                        for connection in ready:
                            shard = pending.pop(connection)
                            try:
                                with timings.measure(f"{prefix}.market_worker.response_transport"):
                                    payload = connection.recv_bytes()
                                response_bytes += len(payload)
                                with timings.measure(f"{prefix}.market_worker.response_decode"):
                                    response = ForkingPickler.loads(payload)
                            except (EOFError, OSError) as exc:
                                raise RuntimeError(
                                    f"Market worker exited for shard {shard}"
                                ) from exc
                            with timings.measure(f"{prefix}.market_worker.response_validate"):
                                if isinstance(response, MarketWorkerFailure):
                                    raise RuntimeError(
                                        f"Market worker failed for shard {shard}: {response.message}\n"
                                        f"{response.traceback}"
                                    )
                                if (
                                    type(response) is not MarketResponse
                                    or (response.day, response.tick, response.operation)
                                    != (day, tick, operation)
                                    or tuple(reply.asset_id for reply in response.replies) != shard
                                ):
                                    raise ValueError(
                                        "Invalid market worker response clock or identity"
                                    )
                                for reply in response.replies:
                                    match = reply.match
                                    if (
                                        (
                                            operation == "prepare"
                                            and (match is not None or reply.ordering is not None)
                                        )
                                        or (
                                            operation == "match"
                                            and (
                                                match is None
                                                or type(reply.ordering) is not QueueOrdering
                                                or (match.asset_id, match.day, match.tick)
                                                != (reply.asset_id, day, tick)
                                            )
                                        )
                                        or type(reply.book) is not RestingBookDelta
                                        or (
                                            reply.book.asset_id,
                                            reply.book.day,
                                            reply.book.tick,
                                            reply.book.phase,
                                        )
                                        != (reply.asset_id, day, tick, operation)
                                        or reply.child_ids["market_id"] != reply.asset_id
                                    ):
                                        raise ValueError("Invalid market worker result")
                                    responses[reply.asset_id] = reply
                            with timings.measure(f"{prefix}.market_worker.merge_timings"):
                                timings.merge_worker(worker=response.timings)
                if timings.enabled:
                    books = tuple(reply.book for reply in responses.values())
                    timings.record_market_traffic(
                        stage=prefix,
                        requests=len(self._connections),
                        responses=len(self._connections),
                        request_bytes=request_bytes,
                        response_bytes=response_bytes,
                        market_replies=len(books),
                        full_order_records=sum(book.order_count for book in books),
                        upsert_records=sum(len(book.changes.upserts) for book in books),
                        removed_ids=sum(len(book.changes.removed_ids) for book in books),
                        unchanged_replies=sum(
                            not book.changes.upserts and not book.changes.removed_ids
                            for book in books
                        ),
                    )
            return responses
        except BaseException:
            self.close(abort=True)
            raise

    def prepare(
        self, *, markets: list[Security], day: int, tick: int, timings: PhaseTimings
    ) -> None:
        """Finish all expiries, keeping non-tradable instruments local."""
        if self._closed:
            raise RuntimeError("Market executor is closed")
        tradable = [market for market in markets if market.is_tradable]
        try:
            if tradable:
                self._prepare_tradable(markets=tradable, day=day, tick=tick, timings=timings)
            elif self._processes:
                raise RuntimeError("Market worker roster is empty; close the pool first")
            for market in markets:
                if not market.is_tradable:
                    market.prepare_tick(current_time=tick)
        except BaseException:
            self.close(abort=True)
            raise

    def _prepare_tradable(
        self, *, markets: list[Security], day: int, tick: int, timings: PhaseTimings
    ) -> None:
        """Finish all remote expiries before capturing any observation."""
        by_id = {market.asset_id: market for market in markets}
        for market in markets:
            market.prepare_tick(current_time=tick, expire_orders=False)
        seeds = None
        if self._session_day != day:
            if tick != 0:
                raise RuntimeError("Market workers must initialize at session start")
            seeds = {}
            for identity, market in by_id.items():
                if any(market.order_book.resting_orders()):
                    raise RuntimeError("Market workers require a fresh session book")
                # The standard engines transfer only the immutable selection.
                # Preserve the existing injectable Python-backend test seam.
                backend = market._backend
                selection = (
                    self.matching
                    if self.matching.name == "rust" or type(backend) is PythonMatchingBackend
                    else backend
                )
                seeds[identity] = MarketSeed(identity, selection, market.child_ids.snapshot())
            # Stable logical IDs, independent of registration and completion order.
            identities = sorted(by_id)
            self._shards = tuple(
                tuple(identities[index :: self.workers]) for index in range(self.workers)
            )
            self._submitted = dict.fromkeys(by_id, 0)
        elif set(by_id) != set(self._submitted):
            raise RuntimeError("Market worker membership changed inside a session")
        replies = self._request(
            day=day,
            tick=tick,
            operation="prepare",
            tasks={identity: MarketTask(identity) for identity in by_id},
            timings=timings,
            seeds=seeds,
        )
        try:
            # Even at session start, validate every replica before exposing
            # any state to the decision phase.
            with timings.measure("preparation.market_worker.replica_validate"):
                replicas = {}
                for market in markets:
                    replica = (
                        RemoteBook(market_id=market.asset_id, day=day)
                        if seeds is not None
                        else market.order_book
                    )
                    if not isinstance(replica, RemoteBook):
                        raise RuntimeError("Market has no coordinator book replica")
                    replica.validate(delta=replies[market.asset_id].book)
                    replicas[market.asset_id] = replica
            with timings.measure("preparation.market_worker.apply"):
                for market in markets:
                    if seeds is not None:
                        market.order_book = replicas[market.asset_id]
                    self._apply(market=market, reply=replies[market.asset_id], timings=timings)
        except BaseException:
            self.close(abort=True)
            raise
        self._session_day = day

    def _match(
        self,
        *,
        markets: list[Security],
        batches: dict[int, SealedMarketBatch],
        day: int,
        tick: int,
        timings: PhaseTimings,
    ) -> dict[int, MarketReply]:
        """Run all sealed jobs; no coordinator instrument changes on receipt."""
        if self._session_day != day or set(batches) != set(self._submitted):
            raise RuntimeError("Market matching roster or session disagrees")
        with timings.measure("execution.market_worker.requests"):
            tasks = {
                market.asset_id: MarketTask(
                    asset_id=market.asset_id,
                    batch=batches[market.asset_id],
                    submissions=tuple(
                        market._audit.submitted_orders[self._submitted[market.asset_id] :]
                    ),
                )
                for market in markets
            }
        replies = self._request(day=day, tick=tick, operation="match", tasks=tasks, timings=timings)
        # Validate all ordering receipts before any instrument result is applied.
        # This is linear identity checking, not another priority sort.
        try:
            with timings.measure("execution.market_worker.replica_validate"):
                for market in markets:
                    if not isinstance(market.order_book, RemoteBook):
                        raise RuntimeError("Market has no coordinator book replica")
                    market.order_book.validate(delta=replies[market.asset_id].book)
            with timings.measure("execution.market_worker.ordering_receipts"):
                for identity, batch in batches.items():
                    receipt = replies[identity].ordering
                    if receipt is None:
                        raise ValueError("Missing ordering receipt")
                    receipt.validate_for(arrivals=batch.arrivals)
                    events = receipt.shuffled_events
                    if events is None:
                        positions = tuple(
                            (order_id, seq)
                            for seq, order_id in enumerate(receipt.shuffled_ids, start=1)
                        )
                        commands = ()
                    else:
                        positions = tuple(
                            (order_id, seq)
                            for seq, (kind, order_id) in enumerate(events, start=1)
                            if kind == "Order"
                        )
                        commands = tuple(event for event in events if event[0] != "Order")
                    audit = replies[identity].audit
                    if (
                        audit.positions != positions
                        or tuple(
                            (type(result.command).__name__, result.command.identity)
                            for result in audit.commands
                        )
                        != commands
                    ):
                        raise ValueError("Queue ordering receipt disagrees with exchange audit")
        except BaseException:
            self.close(abort=True)
            raise
        return replies

    def _apply(self, *, market: Security, reply: MarketReply, timings: PhaseTimings) -> None:
        if not isinstance(market.order_book, RemoteBook):
            raise RuntimeError("Market has no coordinator book replica")
        snapshot = market.child_ids.snapshot()
        if (
            reply.asset_id != market.asset_id
            or snapshot["market_id"] != reply.child_ids["market_id"]
            or snapshot["next_sequence"] > reply.child_ids["next_sequence"]
        ):
            raise ValueError("Market worker child allocator disagrees")
        # Update the existing allocator object, preserving its alias in the
        # run-local IdGenerator and consequently in checkpoints.
        market.child_ids.advance_to(snapshot=reply.child_ids)
        reply.audit.apply(audit=market._audit)
        prefix = "preparation" if reply.book.phase == "prepare" else "execution"
        with timings.measure(f"{prefix}.market_worker.replica_apply"):
            market.order_book.publish(delta=reply.book, midprice=reply.midprice)

    def _apply_matching(
        self, *, market: Security, reply: MarketReply, tick: int, timings: PhaseTimings
    ) -> MatchResult:
        """Apply a validated barrier result in original coordinator order."""
        if reply.match is None or reply.ordering is None or reply.book.tick != tick:
            raise ValueError("Missing sealed matching result or incorrect tick")
        with timings.measure("execution.market_worker.apply"):
            market.event_queue.record_ordering(receipt=reply.ordering)
            self._apply(market=market, reply=reply, timings=timings)
            self._submitted[market.asset_id] = len(market._audit.submitted_orders)
        return reply.match

    def execute_markets(
        self,
        *,
        markets: list[Security],
        controller: TickController,
        timings: PhaseTimings,
        lob_plot_interval: int | None,
    ) -> dict[int, list[MatchedOrder]]:
        """Run the entire matching barrier, then attach results in venue order."""
        if self._closed:
            raise RuntimeError("Market executor is closed")
        day, tick = controller.day, controller.tick
        tradable = [market for market in markets if market.is_tradable]
        matched: dict[int, list[MatchedOrder]] = {}
        try:
            replies: dict[int, MarketReply] = {}
            if tradable:
                sealed_batches: dict[int, SealedMarketBatch] = {}
                for market in tradable:
                    with controller.execution_input(asset_id=market.asset_id):
                        if (
                            lob_plot_interval is not None
                            and tick > 0
                            and tick % lob_plot_interval == 0
                        ):
                            with timings.measure("execution.lob_plot"):
                                market.plot_lob(tick)
                        sealed_batches[market.asset_id] = market.prepare_sealed_matching_batch(
                            current_time=tick, timings=timings
                        )
                replies = self._match(
                    markets=tradable,
                    batches=sealed_batches,
                    day=day,
                    tick=tick,
                    timings=timings,
                )
            elif self._processes:
                raise RuntimeError("Market worker roster is empty; close the pool first")
            for market in markets:
                with controller.phase(TickPhase.EXECUTION, asset_id=market.asset_id):
                    with timings.measure("execution.market_step"):
                        if market.is_tradable:
                            result = self._apply_matching(
                                market=market,
                                reply=replies[market.asset_id],
                                tick=tick,
                                timings=timings,
                            )
                            matched[market.asset_id] = market.apply_matching_result(
                                result=result, current_time=tick, timings=timings
                            )
                        else:
                            matched[market.asset_id] = market.step(
                                current_time=tick, timings=timings
                            )
            return matched
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        for connection, process in zip(self._connections, self._processes, strict=True):
            if not abort and process.is_alive():
                try:
                    connection.send(None)
                except (OSError, EOFError):
                    pass
            connection.close()
        for process in self._processes:
            if abort and process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        self._connections.clear()
        self._processes.clear()
