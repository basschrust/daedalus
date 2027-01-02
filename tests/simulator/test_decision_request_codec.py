"""Lossless compact request serialization, including the actual shard envelope."""

import copyreg
import pickle
from dataclasses import dataclass, fields, is_dataclass, replace
from decimal import Decimal, getcontext
from struct import unpack

import pytest

from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowView,
)
from marketsim.market.market_data.participant_view import (
    CashBalanceView,
    CommandAcknowledgement,
    OrderArrivalView,
    OwnExecutionView,
    ParticipantReports,
)
from marketsim.simulator.decision_executor import DecisionRequest, DecisionTask
from marketsim.simulator.decision_private_transport import (
    ChangedRecord,
    ParticipantFrame,
    PrivateObservationTransport,
    RecordDelta,
    RetainedRecords,
    SequenceDelta,
)
from marketsim.simulator.decision_request_codec import DecisionRequestCodec
from marketsim.simulator.observation_pickle import PositionalRecordReducer
from marketsim.simulator.shared_public_frame import SharedPublicFrame
from marketsim.utils.native_component_profile import NativeProfileSettings
from tests.simulator.test_decision_private_transport import (
    CustomFloat,
    CustomRecord,
    CustomTuple,
    ReferenceComparison,
    order,
    participant,
)


def detailed_view(*, owner: int):
    view = participant(owner=owner)
    return replace(
        view,
        reports=ParticipantReports(
            owner,
            0,
            0,
            (OrderArrivalView(1, 0, 0, 1, 7, 1, Decimal("10.00"), 10),),
            (OwnExecutionView(1, 0, 0, 2, 7, 7, 1, Decimal("10.0"), 2),),
            (CommandAcknowledgement(1, 0, 0, "r", "cancel", "ok", "", (7,), 2, None, 0, 3),),
        ),
        order_flow=(
            OrderFlowView(
                1,
                0,
                0,
                0,
                1,
                (
                    replace(
                        order(sequence=1),
                        fills=(OrderFlowFill(0, Decimal("10.00"), 2),),
                        cancellations=(OrderFlowCancellation(0, 1),),
                    ),
                    order(sequence=2),
                ),
            ),
        ),
    )


def test_known_wire_records_roundtrip_all_fields_exactly() -> None:
    view = detailed_view(owner=3)
    frame = PrivateObservationTransport(agent_id=3).encode(view=view, day=0, tick=0)
    # Exercise every wire-only delta record as well as every observation type.
    delta = RecordDelta(
        (("order_flow", SequenceDelta((RetainedRecords(0, 1), ChangedRecord(1, RecordDelta(()))))),)
    )
    stack = [frame, delta]
    seen = set()
    while stack:
        record = stack.pop()
        if type(record) is tuple:
            stack.extend(record)
            continue
        if not is_dataclass(record):
            continue
        seen.add(type(record))
        actual = pickle.loads(DecisionRequestCodec.encode(request=record))
        assert actual is not record
        assert ReferenceComparison._exact_equal(actual, record)
        stack.extend(getattr(record, field.name) for field in fields(record))
    assert seen == set(DecisionRequestCodec._RECORD_TYPES)
    assert seen == set(DecisionRequestCodec._REDUCERS)


@pytest.mark.parametrize("shared", [False, True])
def test_shard_request_roundtrip_full_delta_and_new_session(shared: bool) -> None:
    owners = (3, 5)
    encoders = {owner: PrivateObservationTransport(agent_id=owner) for owner in owners}
    decoders = {owner: PrivateObservationTransport(agent_id=owner) for owner in owners}
    first = {owner: detailed_view(owner=owner) for owner in owners}
    # As in the simulator, anonymous order flow may share immutable records
    # across owners inside the same request; private cash remains owner-scoped.
    first[5] = replace(
        first[5],
        order_flow=first[3].order_flow,
        cash_balances=(CashBalanceView("PLN", Decimal("567.00")),),
    )
    updated = {
        owner: replace(
            view,
            tick=1,
            open_orders=(),
            pending_commands=(),
            positions=(replace(view.positions[0], collateral=Decimal("-0.00")),),
            trading_parameters=(replace(view.trading_parameters[0], volume_factor=-0.0),),
            order_flow=(
                replace(
                    view.order_flow[0],
                    tick=1,
                    orders=(view.order_flow[0].orders[1], order(sequence=3)),
                ),
            ),
            reports=None,
        )
        for owner, view in first.items()
    }
    fresh = {owner: participant(owner=owner, day=1, tick=0) for owner in owners}
    for day, tick, views in ((0, 0, first), (0, 1, updated), (1, 0, fresh)):
        public = SharedPublicFrame("segment", day, tick, 20) if shared else b"public"
        tasks = tuple(
            DecisionTask(
                participant=encoders[owner].encode(view=views[owner], day=day, tick=tick),
                gateway=MarketGateway(
                    agent_id=owner, day=day, tick=tick, asset_ids={1, 2}, session_ticks=5
                ),
                feedback={"custom": CustomRecord(CustomTuple((CustomFloat(-0.0),)))},
                current_time=day * 5 + tick,
            )
            for owner in owners
        )
        context = getcontext().copy()
        context.prec = 41
        request = DecisionRequest(
            day=day,
            tick=tick,
            public=public,
            tasks=tasks,
            decimal=context,
            profile=True,
            initialization=b"replicas" if tick == 0 else None,
            native_settings=NativeProfileSettings(every=20, scopes=frozenset({"coordinator.tick"})),
        )
        payload = DecisionRequestCodec.encode(request=request)
        actual = pickle.loads(payload)
        reference = pickle.loads(pickle.dumps(request, protocol=5))
        assert (
            actual.day,
            actual.tick,
            actual.public,
            actual.profile,
            actual.initialization,
            actual.native_settings,
        ) == (day, tick, public, True, request.initialization, request.native_settings)
        assert repr(actual.decimal) == repr(context)
        for task, prior, owner in zip(actual.tasks, reference.tasks, owners, strict=True):
            assert ReferenceComparison._exact_equal(task.participant, prior.participant)
            assert ReferenceComparison._exact_equal(
                task.feedback["custom"], prior.feedback["custom"]
            )
            assert task.current_time == day * 5 + tick
            assert (
                task.gateway.agent_id,
                task.gateway.day,
                task.gateway.tick,
                task.gateway.asset_ids,
            ) == (owner, day, tick, frozenset({1, 2}))
            reconstructed = decoders[owner].decode(frame=task.participant, day=day, tick=tick)
            assert ReferenceComparison._exact_equal(reconstructed, views[owner])
        if (day, tick) == (0, 0):
            left, right = actual.tasks
            assert left.participant.full.order_flow is right.participant.full.order_flow
            assert left.participant.full.cash_balances is not right.participant.full.cash_balances
        # A separately serialized shard/request is self-contained.
        again = pickle.loads(DecisionRequestCodec.encode(request=request))
        assert again.tasks[0].participant is not actual.tasks[0].participant


@pytest.mark.parametrize(
    "value",
    [
        Decimal("1.000"),
        Decimal("-0.00"),
        Decimal("NaN17"),
        Decimal("sNaN17"),
        Decimal("-Infinity"),
        -0.0,
        unpack("!d", bytes.fromhex("7ff8000000000041"))[0],
        CustomFloat(-0.0),
        CustomTuple((Decimal("1.00"), -0.0)),
    ],
)
def test_exact_scalar_representations_and_runtime_types(value: object) -> None:
    view = replace(participant(owner=3), cash_balances=(CashBalanceView("PLN", value),))
    actual = pickle.loads(DecisionRequestCodec.encode(request=view))
    assert ReferenceComparison._exact_equal(actual, view)


def test_wrong_owner_and_invalid_delta_fail_after_deserialization() -> None:
    encoder = PrivateObservationTransport(agent_id=3)
    decoder = PrivateObservationTransport(agent_id=3)
    first = encoder.encode(view=participant(owner=3), day=0, tick=0)
    second = encoder.encode(view=participant(owner=3, tick=1), day=0, tick=1)
    first = pickle.loads(DecisionRequestCodec.encode(request=first))
    with pytest.raises(ValueError, match="owner or clock"):
        PrivateObservationTransport(agent_id=5).decode(frame=first, day=0, tick=0)
    decoder.decode(frame=first, day=0, tick=0)
    invalid = replace(
        second, delta=RecordDelta((("open_orders", SequenceDelta((RetainedRecords(9, 1),))),))
    )
    with pytest.raises(ValueError, match="Invalid private retained range"):
        decoder.decode(
            frame=pickle.loads(DecisionRequestCodec.encode(request=invalid)), day=0, tick=1
        )
    assert decoder.decode(
        frame=pickle.loads(DecisionRequestCodec.encode(request=second)), day=0, tick=1
    ) == participant(owner=3, tick=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class KeywordOnlyRecord:
    value: int


@dataclass(frozen=True, slots=True)
class NormalizedRecord:
    value: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", self.value + 1)


def test_unrecognized_or_custom_records_keep_standard_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not PositionalRecordReducer.supports(record_type=KeywordOnlyRecord)
    assert not PositionalRecordReducer.supports(record_type=NormalizedRecord)
    normalized = NormalizedRecord(3)
    keyword = KeywordOnlyRecord(value=9)
    # Respect external copyreg registrations for non-observation types.
    monkeypatch.setitem(
        copyreg.dispatch_table, CustomRecord, lambda record: (CustomRecord, ("custom",))
    )
    before = copyreg.dispatch_table.copy()
    actual = pickle.loads(
        DecisionRequestCodec.encode(request=(normalized, keyword, CustomRecord(2)))
    )
    assert actual == (normalized, keyword, CustomRecord("custom"))
    assert copyreg.dispatch_table == before


def test_dense_payload_compacts_without_losing_values() -> None:
    base = participant(owner=3)
    view = replace(
        base,
        open_orders=tuple(
            replace(
                base.open_orders[0], order_id=i, root_order_id=i, price=Decimal(f"{100 + i}.00")
            )
            for i in range(1000)
        ),
        order_flow=(OrderFlowView(1, 0, 0, 0, 10, tuple(order(sequence=i) for i in range(1000))),),
    )
    frame = ParticipantFrame(agent_id=3, day=0, tick=0, previous=None, full=view, delta=None)
    original = pickle.dumps(frame, protocol=5)
    compact = DecisionRequestCodec.encode(request=frame)
    assert len(compact) < len(original) * 0.95
    assert ReferenceComparison._exact_equal(pickle.loads(compact), frame)
