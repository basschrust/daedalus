"""Public catalog/owner-reference transport, independent of the worker plan."""

from dataclasses import replace
from decimal import getcontext
from pickle import dumps, loads

import pytest

from marketsim.market.gateway.market_gateway import MarketGateway
from marketsim.market.market_data.shared_observations import SharedObservations
from marketsim.simulator.decision_executor import DecisionRequest, DecisionTask
from marketsim.simulator.decision_private_transport import PrivateObservationTransport
from marketsim.simulator.decision_public_transport import PublicObservationTransport
from marketsim.simulator.decision_request_codec import DecisionRequestCodec
from marketsim.simulator.decision_shared_inputs import SharedDecisionInputs
from marketsim.simulator.shared_public_frame import (
    SharedPublicFrame,
    SharedPublicFrameReader,
    SharedPublicFrameWriter,
)
from tests.agent.test_hbl_belief_optimization import make_flow
from tests.simulator.test_decision_private_transport import participant
from tests.simulator.test_decision_public_transport import view


def gateway(owner, *, day=0, tick=20, assets=(7, 8)):
    return MarketGateway(
        agent_id=owner, day=day, tick=tick, asset_ids=frozenset(assets), session_ticks=80
    )


def test_catalog_deduplicates_by_identity_and_keeps_scope_and_policy():
    flow = make_flow(2)
    cache = SharedObservations(day=0, tick=20)
    first = cache.hbl_evidence(flow, lookback=25, grace_period=2.5)
    other = cache.hbl_evidence(replace(flow, asset_id=8), lookback=25, grace_period=2.5)
    policy = cache.hbl_evidence(flow, lookback=25, grace_period=5.0)
    catalog = SharedDecisionInputs(day=0, tick=20)
    participants = (
        replace(participant(owner=3, tick=20), hbl_evidence=(other, first)),
        replace(participant(owner=5, tick=20), hbl_evidence=(first,)),
        replace(participant(owner=7, tick=20), hbl_evidence=(policy,)),
        # Independent raw-history subscriber; private channels aren't shared.
        replace(participant(owner=9, tick=20), order_flow=(flow,)),
    )
    split = [catalog.split(view=p, gateway=gateway(p.agent_id)) for p in participants]
    assert catalog.entries == (other, first, policy)
    assert split[3] == (participants[3], None)
    for original, (private, refs) in zip(participants, split, strict=True):
        assert private.hbl_evidence == ()
        assert PrivateObservationTransport._exact_equal(
            original,
            SharedDecisionInputs.restore(
                view=private,
                references=refs,
                entries=catalog.entries,
                gateway=gateway(original.agent_id),
            ),
        )
    assert split[0][1].fields == (("hbl_evidence", (0, 1)),)
    assert split[1][1].fields == (("hbl_evidence", (1,)),)
    assert split[2][1].fields == (("hbl_evidence", (2,)),)


@pytest.mark.parametrize("transport", ["pipe", "shared"])
def test_same_frame_roundtrip_across_workers_ticks_and_sessions(transport):
    owners = (3, 5, 9)
    writer, reader = SharedPublicFrameWriter(), SharedPublicFrameReader()
    encoder = PublicObservationTransport()
    decoders = (PublicObservationTransport(), PublicObservationTransport())
    sources = {i: PrivateObservationTransport(agent_id=i) for i in owners}
    targets = {i: PrivateObservationTransport(agent_id=i) for i in owners}
    prior_reference = None
    try:
        for day, tick in ((0, 0), (0, 1), (0, 2), (1, 0)):
            base = make_flow(2)
            flow = replace(
                base,
                day=day,
                tick=tick,
                orders=tuple(
                    replace(order, tick=0, fills=(), cancellations=()) for order in base.orders
                )
                if tick
                else (),
                execution_count=25 if tick else 0,
            )
            shared = SharedObservations(day=day, tick=tick).hbl_evidence(
                flow, lookback=25, grace_period=2.5
            )
            views = {7: view(asset_id=7, day=day, tick=tick)}
            # Owner 9 has no evidence, including immediately after a shared tick.
            # Owners 3 and 5 retain an explicit fallback record at both session opens.
            originals = {
                owner: replace(
                    participant(owner=owner, day=day, tick=tick),
                    hbl_evidence=(shared,) if owner != 9 and tick != 2 else (),
                )
                for owner in owners
            }
            catalog = SharedDecisionInputs(day=day, tick=tick)
            tasks = {}
            for owner, original in originals.items():
                target = gateway(owner, day=day, tick=tick)
                private, refs = catalog.split(view=original, gateway=target)
                tasks[owner] = DecisionTask(
                    sources[owner].encode(view=private, day=day, tick=tick),
                    target,
                    {},
                    tick,
                    shared_inputs=refs,
                )
                assert sources[owner]._previous.hbl_evidence == ()
            encoded = encoder.encode(
                public=views, day=day, tick=tick, shared_inputs=catalog.entries
            )
            public = (
                writer.publish(payload=encoded, day=day, tick=tick)
                if transport == "shared"
                else encoded
            )
            reconstructed = {}
            for shard, decoder in zip(((3,), (5, 9)), decoders, strict=True):
                request = DecisionRequest(
                    day, tick, public, tuple(tasks[i] for i in shard), getcontext().copy(), False
                )
                received = loads(DecisionRequestCodec.encode(request=request))
                if transport == "shared":
                    with reader.read(frame=received.public, day=day, tick=tick) as payload:
                        markets, entries = decoder.decode_with_shared(
                            payload=payload, day=day, tick=tick
                        )
                else:
                    markets, entries = decoder.decode_with_shared(
                        payload=received.public, day=day, tick=tick
                    )
                assert markets == views
                assert len(entries) == (0 if tick == 2 else 1)
                for task in received.tasks:
                    owner = task.gateway.agent_id
                    private = targets[owner].decode(frame=task.participant, day=day, tick=tick)
                    reconstructed[owner] = SharedDecisionInputs.restore(
                        view=private,
                        references=task.shared_inputs,
                        entries=entries,
                        gateway=task.gateway,
                    )
                    assert targets[owner]._previous.hbl_evidence == ()
                    assert PrivateObservationTransport._exact_equal(
                        originals[owner], reconstructed[owner]
                    )
                    if owner == 3 and prior_reference is not None:
                        with pytest.raises(ValueError, match="owner or clock"):
                            SharedDecisionInputs.restore(
                                view=private,
                                references=prior_reference,
                                entries=entries,
                                gateway=task.gateway,
                            )
            prior_reference = tasks[3].shared_inputs
            if transport == "shared":
                writer.complete(frame=public)
    finally:
        reader.close()
        writer.close()


def test_reference_validation_rejects_stale_wrong_owner_channel_and_asset():
    flow = make_flow(2)
    shared = SharedObservations(day=0, tick=20).hbl_evidence(flow, lookback=25, grace_period=2.5)
    catalog = SharedDecisionInputs(day=0, tick=20)
    original = replace(participant(owner=3, tick=20), hbl_evidence=(shared,))
    owner = gateway(3)
    with pytest.raises(ValueError, match="unauthorized"):
        catalog.split(view=original, gateway=gateway(3, assets=(8,)))
    with pytest.raises(ValueError, match="owner or clock"):
        catalog.split(view=original, gateway=gateway(5))
    private, refs = catalog.split(view=original, gateway=owner)
    for invalid in (
        replace(refs, agent_id=5),
        replace(refs, day=1),
        replace(refs, tick=19),
        replace(refs, fields=(("strategy_inputs", (0,)),)),
        replace(refs, fields=(("hbl_evidence", (0, 0)),)),
        replace(refs, fields=(("hbl_evidence", (True,)),)),
        replace(refs, fields=(("hbl_evidence", (-1,)),)),
        replace(refs, fields=(("hbl_evidence", (1,)),)),
        replace(refs, fields=refs.fields * 2),
    ):
        with pytest.raises(ValueError):
            SharedDecisionInputs.restore(
                view=private, references=invalid, entries=catalog.entries, gateway=owner
            )
    with pytest.raises(ValueError, match="unauthorized"):
        SharedDecisionInputs.restore(
            view=private,
            references=refs,
            entries=(replace(shared, asset_id=8),),
            gateway=gateway(3, assets=(7,)),
        )
    with pytest.raises(ValueError, match="private delta"):
        SharedDecisionInputs.restore(
            view=original, references=None, entries=catalog.entries, gateway=owner
        )


def test_public_decode_rejects_invalid_catalog_before_advancing_clock():
    flow = make_flow(2)
    shared = SharedObservations(day=0, tick=20).hbl_evidence(flow, lookback=25, grace_period=2.5)
    public = {7: view(asset_id=7, tick=20)}
    payload = PublicObservationTransport().encode(
        public=public, day=0, tick=20, shared_inputs=(shared,)
    )
    frame = loads(payload)
    decoder = PublicObservationTransport()
    for invalid in (
        (replace(shared, tick=19),),
        (replace(shared, asset_id=99),),
        (participant(owner=99, tick=20),),
        (flow,),
        [shared],
    ):
        with pytest.raises(ValueError, match="catalog"):
            decoder.decode_with_shared(
                payload=dumps(replace(frame, shared_inputs=invalid), protocol=5), day=0, tick=20
            )
    assert decoder.decode_with_shared(payload=payload, day=0, tick=20) == (public, (shared,))


def test_dense_history_no_longer_travels_in_hbl_private_requests():
    flow = make_flow(2, count=4000)
    evidence = SharedObservations(day=0, tick=20).hbl_evidence(flow, lookback=25, grace_period=2.5)
    catalog = SharedDecisionInputs(day=0, tick=20)
    # Four distinct worker requests, as with one HBL assigned per shard.
    old_bytes = new_bytes = 0
    for owner in range(4):
        old = replace(
            participant(owner=owner, tick=20), order_flow=(flow,), hbl_evidence=(evidence,)
        )
        current = replace(old, order_flow=())
        target = gateway(owner)
        private, refs = catalog.split(view=current, gateway=target)
        for snapshot, reference in ((old, None), (private, refs)):
            task = DecisionTask(
                PrivateObservationTransport(agent_id=owner).encode(view=snapshot, day=0, tick=20),
                target,
                {},
                20,
                shared_inputs=reference,
            )
            request = DecisionRequest(
                0,
                20,
                SharedPublicFrame("segment", 0, 20, 20),
                (task,),
                getcontext().copy(),
                False,
            )
            size = len(DecisionRequestCodec.encode(request=request))
            if reference is None:
                old_bytes += size
            else:
                new_bytes += size
    assert catalog.entries == (evidence,)
    public = {7: view(asset_id=7, tick=20)}
    old_bytes += len(PublicObservationTransport().encode(public=public, day=0, tick=20))
    new_bytes += len(
        PublicObservationTransport().encode(
            public=public, day=0, tick=20, shared_inputs=catalog.entries
        )
    )
    assert new_bytes < old_bytes / 5
