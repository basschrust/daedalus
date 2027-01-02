"""Lossless session-local, owner-scoped ParticipantView delta transport."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass, replace
from decimal import Decimal
from operator import attrgetter
from struct import pack
from typing import Any

from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.market.market_data.participant_view import (
    ArbitrageInputsView,
    CashBalanceView,
    CommandAcknowledgement,
    DailyMomentumBar,
    DailyMomentumHistory,
    FuturesReplicationView,
    MarketMakerInputsView,
    MarketMakerParametersView,
    MomentumParametersView,
    OptionMakerInputsView,
    OptionSeriesParametersView,
    OrderArrivalView,
    OwnExecutionView,
    OwnOrderView,
    ParticipantReports,
    ParticipantView,
    PendingCommandView,
    PositionView,
    RelativeMomentumHistoryView,
    StrategyInputsView,
    TradingParametersView,
)


@dataclass(frozen=True, slots=True)
class RecordDelta:
    changes: tuple[tuple[str, Any], ...]


@dataclass(frozen=True, slots=True)
class RetainedRecords:
    start: int
    count: int


@dataclass(frozen=True, slots=True)
class ChangedRecord:
    index: int
    delta: RecordDelta


@dataclass(frozen=True, slots=True)
class SequenceDelta:
    # Each part is an old contiguous run, one patched old record, or a
    # tuple of new/replacement records, in the new sequence's exact order.
    parts: tuple[RetainedRecords | ChangedRecord | tuple, ...]


@dataclass(frozen=True, slots=True)
class ParticipantFrame:
    agent_id: int
    day: int
    tick: int
    previous: tuple[int, int] | None
    full: ParticipantView | None
    delta: RecordDelta | None


class PrivateObservationTransport:
    """One encoder/decoder per participant; no cross-owner cache or live objects."""

    _CONTAINERS = frozenset(
        {
            ParticipantView,
            MarketMakerInputsView,
            OptionMakerInputsView,
            ArbitrageInputsView,
            RelativeMomentumHistoryView,
            OrderFlowView,
        }
    )
    _KEYED_FIELDS = {
        ParticipantView: {
            "positions": attrgetter("asset_id"),
            "cash_balances": attrgetter("currency"),
            "open_orders": attrgetter("asset_id", "order_id"),
            "pending_commands": attrgetter("asset_id", "request_id"),
            "trading_parameters": attrgetter("asset_id"),
            "momentum_parameters": attrgetter("asset_id"),
            "strategy_inputs": attrgetter("asset_id"),
            "order_flow": attrgetter("asset_id"),
        },
        MarketMakerInputsView: {"assets": attrgetter("asset_id")},
        OptionMakerInputsView: {"series": attrgetter("asset_id")},
        ArbitrageInputsView: {"futures": attrgetter("asset_id")},
        RelativeMomentumHistoryView: {"histories": attrgetter("asset_id")},
        OrderFlowView: {"orders": attrgetter("sequence")},
    }
    # Prebind field readers once for the known immutable observation schemas.
    # Only types are shared, never participant values or comparison results.
    # Derive the fields from the existing record contract, so an added field
    # cannot silently disappear from an exact comparison.
    _RECORD_TYPES = (
        ParticipantView,
        PositionView,
        CashBalanceView,
        OwnOrderView,
        PendingCommandView,
        ParticipantReports,
        OrderArrivalView,
        OwnExecutionView,
        CommandAcknowledgement,
        TradingParametersView,
        MomentumParametersView,
        DailyMomentumBar,
        DailyMomentumHistory,
        RelativeMomentumHistoryView,
        StrategyInputsView,
        MarketMakerParametersView,
        MarketMakerInputsView,
        OptionSeriesParametersView,
        OptionMakerInputsView,
        FuturesReplicationView,
        ArbitrageInputsView,
        OrderFlowView,
        OrderFlowOrder,
        OrderFlowFill,
        OrderFlowCancellation,
    )
    _RECORD_READERS = {
        record: attrgetter(*record.__match_args__)
        for record in _RECORD_TYPES
        # A multi-attribute getter returns a tuple; retain the generic path
        # for any future zero- or one-field observation record.
        if len(record.__match_args__) > 1
    }
    # The root clock is carried once, in ParticipantFrame, and cannot be patched.
    _DELTA_FIELDS = {
        record: tuple(
            field.name
            for field in fields(record)
            if record is not ParticipantView or field.name not in ("agent_id", "day", "tick")
        )
        for record in _CONTAINERS
    }
    _DELTA_READERS = {
        record: attrgetter(*names) for record, names in _DELTA_FIELDS.items() if len(names) > 1
    }
    _ALLOWED_FIELDS = {record: frozenset(names) for record, names in _DELTA_FIELDS.items()}
    _PLAIN_TYPES = frozenset({int, str, bool, bytes, type(None)})

    def __init__(self, *, agent_id: int) -> None:
        self.agent_id = agent_id
        self._previous: ParticipantView | None = None

    @classmethod
    def _exact_equal(cls, left: Any, right: Any) -> bool:
        if left is right:
            return True
        kind = type(left)
        if kind is not type(right):
            return False
        if kind in cls._PLAIN_TYPES:
            return left == right
        if isinstance(left, Decimal):
            # Preserve scale, sign of zero and any special representations.
            return left.compare_total(right) == 0
        if isinstance(left, float):
            # Only builtin, equal nonzero floats have a unique bit pattern.
            # For zero, NaN and subclasses retain the binary comparison.
            if kind is float and left == right and left != 0.0:
                return True
            return pack("!d", left) == pack("!d", right)
        if kind is tuple:
            if len(left) != len(right):
                return False
        else:
            reader = cls._RECORD_READERS.get(kind)
            if reader is not None:
                left, right = reader(left), reader(right)
            elif isinstance(left, tuple):
                # Preserve the generic semantics for custom tuple subclasses.
                return len(left) == len(right) and all(
                    cls._exact_equal(a, b) for a, b in zip(left, right, strict=True)
                )
            elif is_dataclass(left):
                return all(
                    cls._exact_equal(getattr(left, name), getattr(right, name))
                    for name in kind.__match_args__
                )
            else:
                return left == right

        # Most fields of a known DTO are shared or scalar. Compare them in
        # one pass instead of recursively dispatching on every scalar leaf.
        # Check the actual runtime type, not just the declared annotation.
        for before, after in zip(left, right, strict=True):
            if before is after:
                continue
            kind = type(before)
            if kind is not type(after):
                return False
            if kind in cls._PLAIN_TYPES:
                if before != after:
                    return False
            elif kind is Decimal:
                if before.compare_total(after) != 0:
                    return False
            elif kind is float:
                if before == after and before != 0.0:
                    continue
                if pack("!d", before) != pack("!d", after):
                    return False
            elif not cls._exact_equal(before, after):
                return False
        return True

    @classmethod
    def _record_delta(cls, *, old: Any, new: Any) -> RecordDelta:
        changes = []
        kind = type(new)
        keys = cls._KEYED_FIELDS.get(kind, {})
        names = cls._DELTA_FIELDS[kind]
        reader = cls._DELTA_READERS.get(kind)
        before_values = (
            reader(old) if reader is not None else tuple(getattr(old, name) for name in names)
        )
        after_values = (
            reader(new) if reader is not None else tuple(getattr(new, name) for name in names)
        )
        for name, before, after in zip(names, before_values, after_values, strict=True):
            if before is after:
                continue
            if kind is OrderFlowView and name == "orders":
                changed, value = cls._order_flow_delta(old=before, new=after)
            elif name in keys and isinstance(before, tuple) and isinstance(after, tuple):
                changed, value = cls._sequence_delta(old=before, new=after, key=keys[name])
            elif type(before) is type(after) and type(after) in cls._CONTAINERS:
                value = cls._record_delta(old=before, new=after)
                changed = bool(value.changes)
            else:
                changed, value = not cls._exact_equal(before, after), after
            if changed:
                changes.append((name, value))
        return RecordDelta(changes=tuple(changes))

    @classmethod
    def _order_flow_delta(
        cls, *, old: tuple[OrderFlowOrder, ...], new: tuple[OrderFlowOrder, ...]
    ) -> tuple[bool, tuple | SequenceDelta]:
        # A published order-flow window is a contiguous range of anonymous
        # arrival ordinals. Align its overlap arithmetically, rather than
        # constructing two key tables and hashing each historical record.
        if not old or not new:
            return bool(old or new), new
        old_start, new_start = old[0].sequence, new[0].sequence
        if not (
            all(order.sequence == old_start + i for i, order in enumerate(old))
            and all(order.sequence == new_start + i for i, order in enumerate(new))
        ):
            # Standalone/custom DTOs may have gaps, duplicates or reordering.
            return cls._sequence_delta(
                old=old, new=new, key=cls._KEYED_FIELDS[OrderFlowView]["orders"]
            )
        first = max(old_start, new_start)
        last = min(old_start + len(old), new_start + len(new))
        if last <= first:
            return True, new
        old_i, new_i = first - old_start, first - new_start
        count = last - first
        parts: list[RetainedRecords | tuple] = []
        pending = list(new[:new_i])
        run_start, run_count = old_i, 0
        for offset in range(count):
            index = old_i + offset
            before, after = old[index], new[new_i + offset]
            if before is after or cls._exact_equal(before, after):
                if pending:
                    parts.append(tuple(pending))
                    pending.clear()
                if not run_count:
                    run_start = index
                run_count += 1
            else:
                if run_count:
                    parts.append(RetainedRecords(start=run_start, count=run_count))
                    run_count = 0
                pending.append(after)
        if run_count:
            parts.append(RetainedRecords(start=run_start, count=run_count))
        pending.extend(new[new_i + count :])
        if pending:
            parts.append(tuple(pending))
        if parts == [RetainedRecords(start=0, count=len(old))]:
            return False, new
        if not any(isinstance(part, RetainedRecords) for part in parts):
            return True, new
        return True, SequenceDelta(parts=tuple(parts))

    @classmethod
    def _sequence_delta(
        cls, *, old: tuple, new: tuple, key: attrgetter
    ) -> tuple[bool, tuple | SequenceDelta]:
        if not old or not new:
            return bool(old or new), new
        # An unchanged aligned prefix is already exact, including newly
        # materialized values with equal representations. Do not compare it
        # again when a later record changes.
        prefix = 0
        if type(old) is tuple and type(new) is tuple and len(old) == len(new):
            for before, after in zip(old, new, strict=True):
                if before is not after and not cls._exact_equal(before, after):
                    break
                prefix += 1
            else:
                return False, new
        old_keys = tuple(map(key, old))
        new_keys = tuple(map(key, new))
        # Positions and other subscriptions normally retain their exact key
        # order. Use positional indices when this has been proved; only
        # build a lookup table for changed membership/order.
        indices: Iterable[int | None]
        if old_keys == new_keys:
            if len(set(new_keys)) != len(new):
                return not cls._exact_equal(old, new), new
            indices = range(prefix, len(new))
        else:
            old_indices = {identity: index for index, identity in enumerate(old_keys)}
            # Ambiguous logical keys are not safe for references.
            if len(old_indices) != len(old) or len(set(new_keys)) != len(new):
                return not cls._exact_equal(old, new), new
            if old_keys[:prefix] != new_keys[:prefix]:
                prefix = 0
            indices = map(old_indices.get, new_keys[prefix:])

        parts: list[RetainedRecords | ChangedRecord | tuple] = []
        pending: list = []
        start, count = 0, prefix
        references = bool(prefix)

        for index, record in zip(indices, new[prefix:], strict=True):
            patch = None
            same = False
            if index is not None:
                previous = old[index]
                if previous is record:
                    same = True
                elif type(previous) is type(record) and type(record) in cls._CONTAINERS:
                    patch = cls._record_delta(old=previous, new=record)
                    same = not patch.changes
                else:
                    same = cls._exact_equal(previous, record)
            if same:
                if pending:
                    parts.append(tuple(pending))
                    pending.clear()
                if count and index != start + count:
                    parts.append(RetainedRecords(start=start, count=count))
                    count = 0
                if not count:
                    start = index
                count += 1
                references = True
                continue
            if count:
                parts.append(RetainedRecords(start=start, count=count))
                count = 0
            if patch is not None:
                if pending:
                    parts.append(tuple(pending))
                    pending.clear()
                parts.append(ChangedRecord(index=index, delta=patch))
                references = True
            else:
                pending.append(record)
        if count:
            parts.append(RetainedRecords(start=start, count=count))
        if pending:
            parts.append(tuple(pending))
        if not references:
            return True, new
        if parts == [RetainedRecords(start=0, count=len(old))]:
            return False, new
        return True, SequenceDelta(parts=tuple(parts))

    @classmethod
    def _apply_record(
        cls, *, old: Any, delta: RecordDelta, clock: tuple[int, int] | None = None
    ) -> Any:
        allowed = cls._ALLOWED_FIELDS.get(type(old))
        if allowed is None or type(delta) is not RecordDelta:
            raise ValueError("Invalid private record delta")
        updates = {}
        for name, value in delta.changes:
            if name not in allowed or name in updates:
                raise ValueError("Invalid or duplicate private observation field")
            before = getattr(old, name)
            if isinstance(value, SequenceDelta):
                if name not in cls._KEYED_FIELDS.get(type(old), {}) or not isinstance(
                    before, tuple
                ):
                    raise ValueError("Private sequence delta requires a keyed field")
                value = cls._apply_sequence(old=before, delta=value)
            elif isinstance(value, RecordDelta):
                value = cls._apply_record(old=before, delta=value)
            updates[name] = value
        if clock is not None:
            # One reconstructed ParticipantView, rather than a second full
            # dataclass replacement just to update the authenticated clock.
            if type(old) is not ParticipantView:
                raise ValueError("Private clock requires a participant record")
            updates["day"], updates["tick"] = clock
        return replace(old, **updates)

    @classmethod
    def _apply_sequence(cls, *, old: tuple, delta: SequenceDelta) -> tuple:
        result = []
        used = set()
        for part in delta.parts:
            if type(part) is tuple:
                result.extend(part)
                continue
            if type(part) is RetainedRecords:
                if (
                    type(part.start) is not int
                    or type(part.count) is not int
                    or part.start < 0
                    or part.count <= 0
                    or part.start + part.count > len(old)
                ):
                    raise ValueError("Invalid private retained range")
                indices = range(part.start, part.start + part.count)
                if used.intersection(indices):
                    raise ValueError("Duplicate private retained record")
                used.update(indices)
                result.extend(old[part.start : part.start + part.count])
            elif type(part) is ChangedRecord:
                if (
                    type(part.index) is not int
                    or not 0 <= part.index < len(old)
                    or part.index in used
                ):
                    raise ValueError("Invalid private changed record index")
                used.add(part.index)
                result.append(cls._apply_record(old=old[part.index], delta=part.delta))
            else:
                raise ValueError("Unknown private sequence part")
        return tuple(result)

    def _previous_clock(self) -> tuple[int, int] | None:
        if self._previous is None:
            return None
        return self._previous.day, self._previous.tick

    def _require_clock(self, *, day: int, tick: int) -> None:
        previous = self._previous_clock()
        if previous is not None and (day, tick) <= previous:
            raise ValueError("Private participant frame clock must advance")

    def _require_view(self, *, view: ParticipantView, day: int, tick: int) -> None:
        if type(view) is not ParticipantView or (view.agent_id, view.day, view.tick) != (
            self.agent_id,
            day,
            tick,
        ):
            raise ValueError("Private participant observation owner or clock mismatch")
        if view.reports is not None and view.reports.agent_id != self.agent_id:
            raise ValueError("Private participant report owner mismatch")

    def encode(self, *, view: ParticipantView, day: int, tick: int) -> ParticipantFrame:
        self._require_clock(day=day, tick=tick)
        self._require_view(view=view, day=day, tick=tick)
        previous = self._previous
        delta = (
            self._record_delta(old=previous, new=view)
            if previous is not None and previous.day == day
            else None
        )
        frame = ParticipantFrame(
            agent_id=self.agent_id,
            day=day,
            tick=tick,
            previous=self._previous_clock(),
            full=view if delta is None else None,
            delta=delta,
        )
        self._previous = view
        return frame

    def decode(self, *, frame: ParticipantFrame, day: int, tick: int) -> ParticipantView:
        self._require_clock(day=day, tick=tick)
        if (
            type(frame) is not ParticipantFrame
            or (frame.agent_id, frame.day, frame.tick) != (self.agent_id, day, tick)
            or frame.previous != self._previous_clock()
        ):
            raise ValueError("Private participant frame owner or clock mismatch")
        previous = self._previous
        if previous is None or previous.day != day:
            if frame.full is None or frame.delta is not None:
                raise ValueError("Private participant session requires a full snapshot")
            view = frame.full
        else:
            if frame.full is not None or frame.delta is None:
                raise ValueError("Private participant tick requires a delta")
            view = self._apply_record(old=previous, delta=frame.delta, clock=(day, tick))
        self._require_view(view=view, day=day, tick=tick)
        self._previous = view
        return view
