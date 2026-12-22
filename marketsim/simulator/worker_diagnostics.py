"""Scalar diagnostics only; never supplied to a strategy or used for scheduling."""

from __future__ import annotations

from dataclasses import dataclass

from marketsim.utils.phase_timings import PhaseTimings


@dataclass(frozen=True, slots=True)
class WorkerDispatchTiming:
    started_ns: int
    encode_started_ns: int
    send_started_ns: int
    sent_ns: int
    request_bytes: int


@dataclass(frozen=True, slots=True)
class WorkerReplyTiming:
    day: int
    tick: int
    pid: int
    request_received_ns: int
    compute_started_ns: int
    compute_finished_ns: int
    encoded_ns: int
    sent_ns: int
    encode_elapsed_ns: int
    encode_cpu_ns: int
    send_elapsed_ns: int
    send_cpu_ns: int
    response_bytes: int


@dataclass(frozen=True, slots=True)
class WorkerReceiptTiming:
    started_ns: int
    received_ns: int
    decoded_ns: int
    diagnostics_received_ns: int


@dataclass(frozen=True, slots=True)
class WorkerTickDiagnostics:
    """One completed coordinator/worker exchange on the common host clock."""

    dispatch: WorkerDispatchTiming
    reply: WorkerReplyTiming
    receipt: WorkerReceiptTiming

    def record(
        self,
        *,
        timings: PhaseTimings,
        worker: PhaseTimings,
        worker_id: int,
        members: tuple[tuple[int, str], ...],
        batch_started_ns: int,
        barrier_end_ns: int,
    ) -> None:
        dispatch, reply, receipt = self.dispatch, self.reply, self.receipt
        worker.add_sample(
            stage="decision.worker_response_encode",
            elapsed_ns=reply.encode_elapsed_ns,
            cpu_ns=reply.encode_cpu_ns,
        )
        worker.add_sample(
            stage="decision.worker_response_transport",
            elapsed_ns=reply.send_elapsed_ns,
            cpu_ns=reply.send_cpu_ns,
        )
        compute_ns, compute_cpu = worker.duration("decision.worker_compute")
        strategy_ns, strategy_cpu = worker.duration("decision.strategy")
        decode_ns, _ = worker.duration("decision.worker_request_decode")
        offsets = {
            "dispatch_start_ms": dispatch.started_ns,
            "request_send_start_ms": dispatch.send_started_ns,
            "request_send_end_ms": dispatch.sent_ns,
            "request_received_ms": reply.request_received_ns,
            "worker_compute_start_ms": reply.compute_started_ns,
            "worker_compute_end_ms": reply.compute_finished_ns,
            "response_encoded_ms": reply.encoded_ns,
            "response_sent_ms": reply.sent_ns,
            "receive_start_ms": receipt.started_ns,
            "response_received_ms": receipt.received_ns,
            "response_decoded_ms": receipt.decoded_ns,
            "diagnostics_received_ms": receipt.diagnostics_received_ns,
            "barrier_end_ms": barrier_end_ns,
        }
        durations = {
            "private_delta_ms": dispatch.encode_started_ns - dispatch.started_ns,
            "request_encode_ms": dispatch.send_started_ns - dispatch.encode_started_ns,
            "request_decode_ms": decode_ns,
            "worker_compute_ms": compute_ns,
            "worker_compute_cpu_ms": compute_cpu,
            "strategy_ms": strategy_ns,
            "strategy_cpu_ms": strategy_cpu,
            "response_encode_ms": reply.encode_elapsed_ns,
            "response_send_ms": reply.send_elapsed_ns,
            "response_recv_ms": receipt.received_ns - receipt.started_ns,
            "response_decode_ms": receipt.decoded_ns - receipt.received_ns,
            # The worker may finish sending before the coordinator reads it.
            # This includes collection/sidecar overhead, not just load imbalance.
            "completion_gap_ms": barrier_end_ns - reply.sent_ns,
        }
        row: dict[str, int | float] = {
            "day": reply.day,
            "tick": reply.tick,
            "worker_id": worker_id,
            "pid": reply.pid,
            "agent_count": len(members),
            "request_bytes": dispatch.request_bytes,
            "response_bytes": reply.response_bytes,
        }
        row.update(
            {name: round((time - batch_started_ns) / 1e6, 6) for name, time in offsets.items()}
        )
        row.update({name: round(time / 1e6, 6) for name, time in durations.items()})
        timings.record_worker(
            worker_id=worker_id, pid=reply.pid, members=members, worker=worker, tick_row=row
        )
