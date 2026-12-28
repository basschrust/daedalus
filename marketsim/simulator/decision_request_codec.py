"""Compact, request-local pickle reductions for immutable private observations."""

from __future__ import annotations

import copyreg
import pickle
from dataclasses import fields
from io import BytesIO
from operator import attrgetter
from typing import Any

from marketsim.simulator.decision_private_transport import (
    ChangedRecord,
    ParticipantFrame,
    PrivateObservationTransport,
    RecordDelta,
    RetainedRecords,
    SequenceDelta,
)


class _PositionalRecordReducer:
    """Prebind exact positional fields instead of discovering slots per object."""

    def __init__(self, *, record_type: type) -> None:
        self._record_type = record_type
        names = record_type.__match_args__
        self._size = len(names)
        self._read = attrgetter(*names)

    @staticmethod
    def supports(*, record_type: type) -> bool:
        # Restrict the optimization to plain, frozen positional value records.
        # A future custom constructor/state contract must use normal pickle,
        # not silently lose fields or run normalization during deserialization.
        record_fields = fields(record_type)
        names = tuple(field.name for field in record_fields)
        return (
            bool(names)
            and names == getattr(record_type, "__match_args__", ())
            and all(field.init and not field.kw_only for field in record_fields)
            and record_type.__dataclass_params__.frozen
            and record_type.__dataclass_params__.init
            and not hasattr(record_type, "__post_init__")
            and getattr(record_type.__getstate__, "__module__", None) == "dataclasses"
            and getattr(getattr(record_type, "__setstate__", None), "__module__", None)
            == "dataclasses"
            and "__reduce__" not in record_type.__dict__
            and "__reduce_ex__" not in record_type.__dict__
        )

    def __call__(self, record: Any) -> tuple[type, tuple]:
        values = self._read(record)
        return self._record_type, (values,) if self._size == 1 else values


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
    _REDUCERS = {
        record: _PositionalRecordReducer(record_type=record)
        for record in _RECORD_TYPES
        if _PositionalRecordReducer.supports(record_type=record)
    }

    @classmethod
    def encode(cls, *, request: object) -> bytes:
        stream = BytesIO()
        pickler = pickle.Pickler(stream, protocol=5)
        # Keep standard registrations for other application types and never
        # install process-global reducers or share a memo across requests.
        table = copyreg.dispatch_table.copy()
        table.update(cls._REDUCERS)
        pickler.dispatch_table = table
        pickler.dump(request)
        return stream.getvalue()
