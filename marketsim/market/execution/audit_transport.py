"""Incremental exchange audit transfer from an exclusively owned worker.

Root submissions are retained on the worker for cancel/replace validation.
Everything else is emitted once to the coordinator's authoritative full ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.fourheap.exchange_events import CommandResult


@dataclass(frozen=True, slots=True)
class AuditDelta:
    submissions: list[dict]
    positions: tuple[tuple[int, int], ...]
    executions: list[dict]
    arrivals: list[tuple[int, int, int]]
    commands: list[CommandResult]
    remainders: dict[int, dict]
    cancellations: dict[int, tuple[str, int | None, int]]
    event_seq: int
    arrival_seq: int
    execution_seq: int

    @staticmethod
    def drain(*, audit: ExchangeAudit, positions: tuple[tuple[int, int], ...] = ()) -> AuditDelta:
        """Transfer then release output-only records; keep root lookup and counters."""
        delta = AuditDelta(
            submissions=audit.submitted_orders,
            positions=positions,
            executions=audit.executions,
            arrivals=audit.arrivals,
            commands=audit.command_results,
            remainders=audit.remainders,
            cancellations=audit.cancellations,
            event_seq=audit.event_seq,
            arrival_seq=audit.arrival_seq,
            execution_seq=audit.execution_seq,
        )
        audit.submitted_orders = []
        audit.executions = []
        audit.arrivals = []
        audit.command_results = []
        audit.remainders = {}
        audit.cancellations = {}
        return delta

    def apply(self, *, audit: ExchangeAudit) -> None:
        if (
            self.event_seq < audit.event_seq
            or self.arrival_seq < audit.arrival_seq
            or self.execution_seq < audit.execution_seq
        ):
            raise ValueError("Exchange audit sequence moved backwards")
        for identity, seq in self.positions:
            record = audit.submitted_records.get(identity)
            if record is not None:
                record["seq_num"] = seq
        for record in self.submissions:
            identity = record["order_id"]
            if identity in audit.submitted_records:
                raise ValueError("Duplicate worker replacement submission")
            audit.submitted_orders.append(record)
            audit.submitted_records[identity] = record
        audit.executions.extend(self.executions)
        audit.arrivals.extend(self.arrivals)
        audit.command_results.extend(self.commands)
        audit.remainders.update(self.remainders)
        for identity, cancellation in self.cancellations.items():
            audit.cancellations.setdefault(identity, cancellation)
        audit.event_seq = self.event_seq
        audit.arrival_seq = self.arrival_seq
        audit.execution_seq = self.execution_seq
