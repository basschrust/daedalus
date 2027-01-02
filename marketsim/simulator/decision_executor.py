"""Run-local subprocess shards with session-local decision replicas."""

from __future__ import annotations

import os
import pickle
import traceback
from contextvars import Context
from dataclasses import dataclass, replace
from decimal import Context as DecimalContext, getcontext, localcontext
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from multiprocessing.reduction import ForkingPickler
from time import perf_counter_ns, process_time_ns
from types import MappingProxyType
from typing import Any

import cloudpickle

from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.gateway.messages import Instruction
from marketsim.market.gateway.prepared_decision import PreparedDecision
from marketsim.simulator.decision_private_transport import (
    ParticipantFrame,
    PrivateObservationTransport,
)
from marketsim.simulator.decision_public_transport import PublicObservationTransport
from marketsim.simulator.decision_replica import DecisionReplica
from marketsim.simulator.decision_request_codec import DecisionRequestCodec
from marketsim.simulator.decision_shared_inputs import SharedDecisionInputs, SharedInputReferences
from marketsim.simulator.decision_workload import (
    DecisionWorkloadPlanner,
    DecisionWorkloadSchedule,
)
from marketsim.simulator.shared_public_frame import (
    SharedPublicFrame,
    SharedPublicFrameReader,
    SharedPublicFrameWriter,
)
from marketsim.simulator.worker_diagnostics import (
    WorkerDispatchTiming,
    WorkerReceiptTiming,
    WorkerReplyTiming,
    WorkerTickDiagnostics,
)
from marketsim.utils.logical_time import logical_tick
from marketsim.utils.native_component_profile import NativeProfileSettings
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext


@dataclass(frozen=True, slots=True)
class DecisionTask:
    participant: ParticipantFrame
    gateway: MarketGateway
    feedback: dict[str, Any]
    current_time: int
    shared_inputs: SharedInputReferences | None = None


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    day: int
    tick: int
    public: bytes | SharedPublicFrame
    tasks: tuple[DecisionTask, ...]
    decimal: DecimalContext
    profile: bool
    initialization: bytes | None = None
    native_settings: NativeProfileSettings | None = None


@dataclass(frozen=True, slots=True)
class DecisionResult:
    agent_id: int
    messages: tuple[Instruction, ...]
    state: tuple[bytes, ...]
    logs: tuple[tuple[str, str], ...]
    work_ns: int


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    day: int
    tick: int
    results: tuple[DecisionResult, ...]
    timings: PhaseTimings


@dataclass(frozen=True, slots=True)
class WorkerFailure:
    exception: bytes
    traceback: str


class DecisionWorker:
    """One spawned process with exclusive session-local replicas for its shard."""

    @staticmethod
    def serve(*, connection: Connection) -> None:
        shared_reader = SharedPublicFrameReader()
        try:
            session_day: int | None = None
            membership: tuple[int, ...] = ()
            while True:
                try:
                    payload = connection.recv_bytes()
                    received_ns = perf_counter_ns()
                    decode_cpu_started = process_time_ns()
                    request: DecisionRequest | None = pickle.loads(payload)
                    decode_cpu_ns = process_time_ns() - decode_cpu_started
                    decode_ns = perf_counter_ns() - received_ns
                    del payload
                except EOFError:
                    return
                if request is None:
                    return
                timings = PhaseTimings(
                    enabled=request.profile, native_settings=request.native_settings
                )
                timings.begin_day(request.day)
                if request.profile:
                    timings.add_sample(
                        stage="decision.worker_request_decode",
                        elapsed_ns=decode_ns,
                        cpu_ns=decode_cpu_ns,
                    )
                compute_started_ns = perf_counter_ns() if request.profile else 0
                with (
                    timings.measure("decision.worker_compute"),
                    timings.profile_native(scope="agent_worker.decision", tick=request.tick),
                ):
                    task_ids = tuple(task.gateway.agent_id for task in request.tasks)
                    if session_day != request.day:
                        if request.initialization is None or (
                            session_day is not None
                            and (request.day <= session_day or request.tick != 0)
                        ):
                            raise ValueError("Invalid decision session transition")
                        with timings.measure("decision.worker_session_refresh"):
                            specs: tuple[DecisionReplica, ...] = cloudpickle.loads(
                                request.initialization
                            )
                            identities = tuple(spec.identity.agent_id for spec in specs)
                            if identities != task_ids or len(set(identities)) != len(identities):
                                raise ValueError("Invalid decision session membership")
                            # Capture after coordinator SoD/preparation, exactly as with
                            # session-local spawning. Never carry stale strategy state
                            # or observation references across an EoD boundary. A new
                            # shard may own different participants after rebalancing.
                            actors = {spec.identity.agent_id: spec.build() for spec in specs}
                            fields = {spec.identity.agent_id: spec.state_fields for spec in specs}
                            previous = {
                                identity: DecisionReplica.state_groups(
                                    actor=actor, fields=fields[identity]
                                )
                                for identity, actor in actors.items()
                            }
                            public_transport = PublicObservationTransport()
                            private_transports = {
                                identity: PrivateObservationTransport(agent_id=identity)
                                for identity in actors
                            }
                            membership = identities
                            session_day = request.day
                            del specs
                    elif request.initialization is not None or task_ids != membership:
                        raise ValueError(
                            "Decision shard membership or initialization changed within a session"
                        )
                    with timings.measure("decision.worker_decode_public"):
                        if isinstance(request.public, SharedPublicFrame):
                            with shared_reader.read(
                                frame=request.public, day=request.day, tick=request.tick
                            ) as public:
                                decoded, shared_inputs = public_transport.decode_with_shared(
                                    payload=public, day=request.day, tick=request.tick
                                )
                        elif isinstance(request.public, bytes):
                            decoded, shared_inputs = public_transport.decode_with_shared(
                                payload=request.public, day=request.day, tick=request.tick
                            )
                        else:
                            raise ValueError("Unknown decision public frame transport")
                        views = MappingProxyType(decoded)
                    results = []
                    for task in request.tasks:
                        identity = task.gateway.agent_id
                        work_started_ns = perf_counter_ns()
                        with timings.measure(f"decision.worker_agent.{identity}"):
                            actor = actors[identity]
                            vars(actor).update(task.feedback)
                            actor.portfolio = replace(
                                actor.portfolio, current_time=task.current_time
                            )
                            if (task.gateway.day, task.gateway.tick) != (request.day, request.tick):
                                raise ValueError("Worker task disagrees with request clock")
                            with timings.measure("decision.worker_decode_private"):
                                participant = private_transports[identity].decode(
                                    frame=task.participant, day=request.day, tick=request.tick
                                )
                                participant = SharedDecisionInputs.restore(
                                    view=participant,
                                    references=task.shared_inputs,
                                    entries=shared_inputs,
                                    gateway=task.gateway,
                                )
                            with (
                                TickContext.worker_decision(
                                    day=request.day, tick=request.tick, agent_id=identity
                                ),
                                logical_tick(day=request.day, tick=request.tick),
                                localcontext(request.decimal),
                            ):
                                messages = PreparedDecision(
                                    actor, views, participant, task.gateway
                                ).run_strategy(timings=timings)
                            with timings.measure("decision.worker_state_encode"):
                                state = DecisionReplica.state_groups(
                                    actor=actor, fields=fields[identity]
                                )
                                if not set(previous[identity]).issubset(state):
                                    raise RuntimeError("Strategy deleted declared worker state")
                                delta = tuple(
                                    value
                                    for name, value in state.items()
                                    if value != previous[identity].get(name)
                                )
                                previous[identity] = state
                            logs = tuple(actor.logger.entries)
                            actor.logger.entries.clear()
                            results.append(
                                DecisionResult(
                                    identity,
                                    messages,
                                    delta,
                                    logs,
                                    max(1, perf_counter_ns() - work_started_ns),
                                )
                            )
                response = DecisionResponse(request.day, request.tick, tuple(results), timings)
                if request.profile:
                    compute_finished_ns = perf_counter_ns()
                    # Use the same serializer as Connection.send, then measure
                    # the actual data frame transmission separately. Send a
                    # small scalar-only timing trailer immediately afterwards.
                    encode_started_ns = perf_counter_ns()
                    encode_cpu_started = process_time_ns()
                    payload = ForkingPickler.dumps(response)
                    encode_cpu_ns = process_time_ns() - encode_cpu_started
                    encoded_ns = perf_counter_ns()
                    send_started_ns = perf_counter_ns()
                    send_cpu_started = process_time_ns()
                    connection.send_bytes(payload)
                    send_cpu_ns = process_time_ns() - send_cpu_started
                    sent_ns = perf_counter_ns()
                    connection.send(
                        WorkerReplyTiming(
                            day=request.day,
                            tick=request.tick,
                            pid=os.getpid(),
                            request_received_ns=received_ns,
                            compute_started_ns=compute_started_ns,
                            compute_finished_ns=compute_finished_ns,
                            encoded_ns=encoded_ns,
                            sent_ns=sent_ns,
                            encode_elapsed_ns=encoded_ns - encode_started_ns,
                            encode_cpu_ns=encode_cpu_ns,
                            send_elapsed_ns=sent_ns - send_started_ns,
                            send_cpu_ns=send_cpu_ns,
                            response_bytes=len(payload),
                        )
                    )
                else:
                    connection.send(response)
        except BaseException as exc:
            try:
                payload = cloudpickle.dumps(exc)
            except Exception:
                payload = pickle.dumps(RuntimeError(f"{type(exc).__name__}: {exc}"))
            try:
                connection.send(WorkerFailure(payload, traceback.format_exc()))
            except (BrokenPipeError, OSError):
                pass
        finally:
            try:
                shared_reader.close()
            finally:
                connection.close()


class ProcessDecisionBackend:
    """Persistent spawned decision workers; deliberately no serial fallback."""

    PUBLIC_TRANSPORT_ENV = "DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT"

    def __init__(self, *, workers: int) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError("DAEDALUS_AGENT_WORKERS must be a positive integer")
        self.workers = workers
        transport = os.environ.get(self.PUBLIC_TRANSPORT_ENV, "auto").strip().lower()
        if transport not in ("auto", "pipe", "shared"):
            raise ValueError(f"{self.PUBLIC_TRANSPORT_ENV} must be auto, pipe or shared")
        self.public_transport = (
            ("shared" if workers > 1 else "pipe") if transport == "auto" else transport
        )
        self._shared_public = (
            SharedPublicFrameWriter() if self.public_transport == "shared" else None
        )
        # Always exercise Windows-compatible spawn, even on Linux.
        self._context = get_context("spawn")
        self._processes: list[BaseProcess] = []
        self._connections: list[Connection] = []
        self._schedule = DecisionWorkloadSchedule(shards=(), loads=(), dispatch_order=())
        self._work_totals: dict[int, int] = {}
        self._closed = False
        self._session_day: int | None = None
        self._public_transport = PublicObservationTransport()
        self._private_transports: dict[int, PrivateObservationTransport] = {}

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return tuple(process.pid for process in self._processes if process.pid is not None)

    def _start(self) -> None:
        for _ in self._schedule.shards:
            parent, child = self._context.Pipe()
            process = self._context.Process(
                target=DecisionWorker.serve,
                kwargs={"connection": child},
                name=f"daedalus-agent-{len(self._processes)}",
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

    def decide(
        self,
        *,
        jobs: list[tuple[Context, PreparedDecision]],
        timings: PhaseTimings,
    ) -> list[tuple[Instruction, ...]]:
        if self._closed:
            raise RuntimeError("Decision executor is closed")
        if not jobs:
            if self._processes:
                self.close(abort=True)
                raise ValueError("Decision membership changed within a run")
            return []
        decisions = [decision for _, decision in jobs]
        by_id = {decision.gateway.agent_id: decision for decision in decisions}
        day, tick = decisions[0].gateway.day, decisions[0].gateway.tick
        profile = timings.enabled
        batch_started_ns = perf_counter_ns() if profile else 0
        dispatches: dict[tuple[int, ...], WorkerDispatchTiming] = {}
        diagnostics: dict[tuple[int, ...], WorkerTickDiagnostics] = {}
        with timings.measure("decision.parallel_workers"):
            try:
                if len(by_id) != len(decisions) or (
                    self._processes
                    and set(by_id)
                    != {identity for shard in self._schedule.shards for identity in shard}
                ):
                    raise ValueError("Decision membership changed within a run")
                refresh = self._session_day != day
                if refresh:
                    if self._session_day is not None and (day <= self._session_day or tick != 0):
                        raise ValueError("Invalid decision session transition")
                    with timings.measure("decision.worker_balance"):
                        if self._session_day is None:
                            costs = {
                                identity: getattr(
                                    type(decision.agent),
                                    "decision_workload_hint",
                                    DecisionWorkloadPlanner.DEFAULT_HINT,
                                )
                                for identity, decision in by_id.items()
                            }
                            previous = None
                        else:
                            # Every participant has one successful task per tick.
                            # Session totals therefore have the same denominator.
                            costs = self._work_totals
                            previous = self._schedule
                            if set(costs) != set(by_id):
                                raise RuntimeError("Incomplete decision workload estimates")
                        self._schedule = DecisionWorkloadPlanner.plan(
                            costs=costs, workers=self.workers, previous=previous
                        )
                        self._work_totals = dict.fromkeys(by_id, 0)
                    if not self._processes:
                        with timings.measure("decision.worker_startup"):
                            self._start()
                    with timings.measure("decision.session_refresh"):
                        initializations = {
                            shard: cloudpickle.dumps(
                                tuple(
                                    DecisionReplica.capture(actor=by_id[identity].agent)
                                    for identity in shard
                                ),
                                protocol=5,
                            )
                            for shard in self._schedule.shards
                        }
                        self._public_transport = PublicObservationTransport()
                        self._private_transports = {
                            identity: PrivateObservationTransport(agent_id=identity)
                            for identity in by_id
                        }
                    self._session_day = day
                else:
                    initializations = {}
                with timings.measure("decision.worker_send"):
                    # Build once in canonical participant order, before shard
                    # dispatch. The public frame carries values; tasks carry
                    # owner-scoped references. Private delta caches stay small.
                    with timings.measure("decision.worker_send.shared_inputs"):
                        catalog = SharedDecisionInputs(day=day, tick=tick)
                        inputs = {
                            identity: catalog.split(
                                view=decision.participant, gateway=decision.gateway
                            )
                            for identity, decision in by_id.items()
                        }
                    with timings.measure("decision.worker_send.public_encode"):
                        encoded_public = self._public_transport.encode(
                            public=dict(decisions[0].market_views),
                            day=day,
                            tick=tick,
                            shared_inputs=catalog.entries,
                        )
                    public: bytes | SharedPublicFrame = encoded_public
                    public_size = len(encoded_public)
                    if self._shared_public is not None:
                        with timings.measure("decision.worker_send.public_publish"):
                            public = self._shared_public.publish(
                                payload=encoded_public, day=day, tick=tick
                            )
                    del encoded_public
                    for worker_id in self._schedule.dispatch_order:
                        connection = self._connections[worker_id]
                        shard = self._schedule.shards[worker_id]
                        dispatch_started_ns = perf_counter_ns() if profile else 0
                        with timings.measure("decision.worker_send.private_delta"):
                            tasks = tuple(
                                DecisionTask(
                                    self._private_transports[identity].encode(
                                        view=inputs[identity][0], day=day, tick=tick
                                    ),
                                    by_id[identity].gateway,
                                    DecisionReplica.capture_feedback(actor=by_id[identity].agent),
                                    getattr(by_id[identity].agent, "current_time", 0),
                                    shared_inputs=inputs[identity][1],
                                )
                                for identity in shard
                            )
                        encode_started_ns = perf_counter_ns() if profile else 0
                        with timings.measure("decision.worker_send.request_encode"):
                            payload = DecisionRequestCodec.encode(
                                request=DecisionRequest(
                                    day,
                                    tick,
                                    public,
                                    tasks,
                                    getcontext().copy(),
                                    timings.enabled,
                                    initialization=initializations.get(shard),
                                    native_settings=timings.native_settings,
                                ),
                            )
                        send_started_ns = perf_counter_ns() if profile else 0
                        with timings.measure("decision.worker_send.transport"):
                            try:
                                connection.send_bytes(payload)
                            except (BrokenPipeError, OSError) as exc:
                                raise RuntimeError(
                                    f"Decision worker exited for shard {shard}"
                                ) from exc
                        if profile:
                            dispatches[shard] = WorkerDispatchTiming(
                                started_ns=dispatch_started_ns,
                                encode_started_ns=encode_started_ns,
                                send_started_ns=send_started_ns,
                                sent_ns=perf_counter_ns(),
                                request_bytes=len(payload),
                            )
                responses = {}
                pending = dict(zip(self._connections, self._schedule.shards, strict=True))
                with timings.measure("decision.worker_receive"):
                    while pending:
                        for connection in wait(list(pending)):
                            shard = pending.pop(connection)
                            try:
                                if profile:
                                    receive_started_ns = perf_counter_ns()
                                    payload = connection.recv_bytes()
                                    received_ns = perf_counter_ns()
                                    response = pickle.loads(payload)
                                    decoded_ns = perf_counter_ns()
                                    response_bytes = len(payload)
                                else:
                                    response = connection.recv()
                            except (EOFError, OSError) as exc:
                                raise RuntimeError(
                                    f"Decision worker exited for shard {shard}"
                                ) from exc
                            if isinstance(response, WorkerFailure):
                                error = cloudpickle.loads(response.exception)
                                error.add_note(response.traceback)
                                raise error
                            if (
                                type(response) is not DecisionResponse
                                or (response.day, response.tick) != (day, tick)
                                or tuple(r.agent_id for r in response.results) != shard
                            ):
                                raise ValueError("Invalid decision response identity or clock")
                            if profile:
                                try:
                                    reply_timing = connection.recv()
                                except (EOFError, OSError) as exc:
                                    raise RuntimeError(
                                        f"Decision worker exited for shard {shard}"
                                    ) from exc
                                diagnostics_received_ns = perf_counter_ns()
                                if isinstance(reply_timing, WorkerFailure):
                                    error = cloudpickle.loads(reply_timing.exception)
                                    error.add_note(reply_timing.traceback)
                                    raise error
                                if (
                                    type(reply_timing) is not WorkerReplyTiming
                                    or (reply_timing.day, reply_timing.tick) != (day, tick)
                                    or reply_timing.response_bytes != response_bytes
                                ):
                                    raise ValueError("Invalid worker timing response")
                                diagnostics[shard] = WorkerTickDiagnostics(
                                    dispatch=dispatches[shard],
                                    reply=reply_timing,
                                    receipt=WorkerReceiptTiming(
                                        started_ns=receive_started_ns,
                                        received_ns=received_ns,
                                        decoded_ns=decoded_ns,
                                        diagnostics_received_ns=diagnostics_received_ns,
                                    ),
                                )
                            responses[shard] = response
                barrier_end_ns = perf_counter_ns() if profile else 0
                if profile:
                    with timings.measure("decision.worker_diagnostics"):
                        for worker_id, shard in enumerate(self._schedule.shards):
                            if diagnostics[shard].reply.pid != self._processes[worker_id].pid:
                                raise ValueError("Invalid worker timing process identity")
                            diagnostics[shard].record(
                                timings=timings,
                                worker=responses[shard].timings,
                                worker_id=worker_id,
                                members=tuple(
                                    (identity, type(by_id[identity].agent).__name__)
                                    for identity in shard
                                ),
                                batch_started_ns=batch_started_ns,
                                barrier_end_ns=barrier_end_ns,
                            )
                # Validate all state before applying ANY worker result. Then
                # synchronize in original registration order, not response order.
                with timings.measure("decision.worker_state"):
                    results = {
                        result.agent_id: result
                        for shard in self._schedule.shards
                        for result in responses[shard].results
                    }
                    if any(
                        type(result.work_ns) is not int or result.work_ns < 1
                        for result in results.values()
                    ):
                        raise ValueError("Invalid decision workload measurement")
                    states = {
                        identity: DecisionReplica.validate_state(
                            actor=by_id[identity].agent, payload=result.state
                        )
                        for identity, result in results.items()
                        if result.state
                    }
                    for identity, decision in by_id.items():
                        if identity in states:
                            DecisionReplica.apply_state(
                                actor=decision.agent, state=states[identity]
                            )
                        for level, message in results[identity].logs:
                            getattr(decision.agent.logger, level)(message)
                        decision.gateway._close()
                    for shard in self._schedule.shards:
                        timings.merge_worker(worker=responses[shard].timings)
                with timings.measure("decision.worker_workload_update"):
                    for identity, result in results.items():
                        self._work_totals[identity] += result.work_ns
                if isinstance(public, SharedPublicFrame):
                    assert self._shared_public is not None
                    self._shared_public.complete(frame=public)
                if profile:
                    timings.record_decision_traffic(
                        transport=self.public_transport,
                        requests=len(dispatches),
                        public_payload_bytes=public_size,
                        request_bytes=sum(item.request_bytes for item in dispatches.values()),
                        shared_capacity_bytes=(
                            self._shared_public.capacity if self._shared_public is not None else 0
                        ),
                    )
                return [results[identity].messages for identity in by_id]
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
                except (BrokenPipeError, OSError):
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
        self._private_transports.clear()
        self._work_totals.clear()
        self._public_transport = PublicObservationTransport()
        if self._shared_public is not None:
            self._shared_public.close()
