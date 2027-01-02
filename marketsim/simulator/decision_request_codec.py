"""Compact, request-local pickle reductions for immutable private observations."""

from __future__ import annotations

from marketsim.simulator.decision_private_transport import (
    ChangedRecord,
    ParticipantFrame,
    PrivateObservationTransport,
    RecordDelta,
    RetainedRecords,
    SequenceDelta,
)
from marketsim.simulator.observation_pickle import ObservationPickle


class DecisionRequestCodec:
    """Serialize a whole shard request with one standard pickle memo.

    Only the explicitly known private value records use positional reduction.
    All other objects (feedback, gateway, context, etc.) retain normal pickle
    semantics. The worker's standard pickle decoder reconstructs the original
    DTO types, so the existing owner/clock and delta checks remain in force.
    """

    _RECORD_TYPES = (
        *PrivateObservationTransport._RECORD_TYPES,
        ParticipantFrame,
        RecordDelta,
        RetainedRecords,
        ChangedRecord,
        SequenceDelta,
    )
    _CODEC = ObservationPickle(record_types=_RECORD_TYPES)
    _REDUCERS = _CODEC.reducers

    @classmethod
    def encode(cls, *, request: object) -> bytes:
        return cls._CODEC.encode(value=request)
