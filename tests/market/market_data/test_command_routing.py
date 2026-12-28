"""Regression tests for deterministic, batched exchange-side validation."""

import pickle
from collections import Counter
from decimal import Decimal
from random import Random
from types import SimpleNamespace

import pytest

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders, ModifyOrder
from marketsim.market.gateway import OrderInstruction, market_gateway
from marketsim.market.gateway.messages import Instruction
from marketsim.market.gateway.router import MarketMessageRouter
from marketsim.market.instruments.security import Security
from marketsim.utils.distributed_ids import OwnedOrderIds
from marketsim.utils.tick_phases import TickContext
from tests.market.market_data.test_market_gateway import market_fixture


def order(*, asset_id: int, root: int, time: int = 0) -> OrderInstruction:
    return OrderInstruction(
        agent_id=1,
        asset_id=asset_id,
        day=0,
        time=time,
        order_id=root,
        order_type=1,
        quantity=2,
        price=Decimal(100),
    )


def cancel(*, asset_id: int, time: int, request_id: str, agent_id: int = 1) -> CancelAllOrders:
    return CancelAllOrders(
        agent_id=agent_id, asset_id=asset_id, day=0, time=time, request_id=request_id
    )


def modify(
    *, asset_id: int, root: int, replacement: int, time: int, request_id: str, agent_id: int = 1
) -> ModifyOrder:
    return ModifyOrder(
        agent_id=agent_id,
        asset_id=asset_id,
        day=0,
        time=time,
        request_id=request_id,
        root_order_id=root,
        replacement_order_id=replacement,
        new_total_quantity=3,
    )


def route(
    *, markets: dict[int, Security], messages: tuple[Instruction, ...], tick: int = 0
) -> None:
    with TickContext.worker_decision(day=0, tick=tick, agent_id=1):
        MarketMessageRouter.route(markets, messages, agent_id=1, day=0, tick=tick, session_ticks=5)


def test_batch_reads_each_authorized_ledger_once(monkeypatch: pytest.MonkeyPatch) -> None:
    markets = {asset: market_fixture(asset)[0] for asset in range(7, 16)}
    markets[15].agents.pop(1)
    markets[14].status = "expired"
    ids = OwnedOrderIds(owner_id=1)
    messages = tuple(
        order(asset_id=asset, root=ids.next_root()) for _ in range(6) for asset in range(7, 14)
    )
    reads: Counter[int] = Counter()
    original = Security._submitted_order_records

    def counted(market: Security) -> dict[int, dict]:
        reads[market.asset_id] += 1
        return original.fget(market)

    def unexpected(*args, **kwargs):
        pytest.fail("Routing must not construct observation copies or submission receipts")

    monkeypatch.setattr(Security, "_submitted_order_records", property(counted, original.fset))
    monkeypatch.setattr(EventQueue, "own_pending_commands", unexpected)
    monkeypatch.setattr(market_gateway, "SubmissionReceipt", unexpected)
    route(markets=markets, messages=messages)
    # The live venue also consults its own ledger while accepting an order.
    # Measure validation separately from those unchanged venue operations.
    reads.clear()
    fresh = tuple(
        order(asset_id=asset, root=ids.next_root()) for _ in range(6) for asset in range(7, 14)
    )
    with TickContext.worker_decision(day=0, tick=0, agent_id=1):
        MarketMessageRouter._validate_venue_conflicts(
            markets=markets, allowed=frozenset(range(7, 14)), messages=fresh, agent_id=1, tick=0
        )
    assert reads == Counter({asset: 1 for asset in range(7, 14)})
    for asset in range(7, 14):
        assert [o.order_id for o in markets[asset].event_queue._scheduled_activities[0]] == [
            m.order_id for m in messages if m.asset_id == asset
        ]
    reads.clear()
    route(markets=markets, messages=(cancel(asset_id=7, time=1, request_id="withdraw"),))
    assert not reads


def test_cross_market_root_conflicts_and_outbox_preflight() -> None:
    markets = {asset: market_fixture(asset)[0] for asset in (7, 8)}
    ids = OwnedOrderIds(owner_id=1)
    existing, target, reserved, fresh = (ids.next_root() for _ in range(4))
    route(
        markets=markets,
        messages=(
            order(asset_id=7, root=existing, time=2),
            modify(asset_id=8, root=target, replacement=reserved, time=3, request_id="replace"),
        ),
    )
    for root in (existing, reserved):
        with pytest.raises(ValueError, match="already been submitted or reserved"):
            route(
                markets=markets,
                messages=(
                    order(asset_id=8, root=fresh),
                    order(asset_id=8 if root == existing else 7, root=root),
                ),
            )
        assert fresh not in markets[8]._submitted_order_records
    # The pending reservation must be visible to subsequent calls, not cached
    # at the start of the decision phase.
    with pytest.raises(ValueError, match="Duplicate pending exchange command identity"):
        route(
            markets=markets,
            messages=(
                order(asset_id=7, root=fresh),
                cancel(asset_id=8, time=3, request_id="replace"),
            ),
        )
    assert fresh not in markets[7]._submitted_order_records
    route(
        markets=markets,
        messages=(
            cancel(asset_id=7, time=3, request_id="replace"),
            cancel(asset_id=8, time=4, request_id="replace"),
        ),
    )
    assert len(markets[8].event_queue._scheduled_commands[3]) == 1
    assert len(markets[8].event_queue._scheduled_commands[4]) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("quantity", 0),
        ("agent_id", 2),
        ("asset_id", 9),
        ("day", 1),
        ("time", 5),
        ("price", Decimal("NaN")),
    ],
)
def test_worker_payload_is_still_revalidated(field: str, value: object) -> None:
    markets = {7: market_fixture(7)[0]}
    ids = OwnedOrderIds(owner_id=1)
    good, bad = (order(asset_id=7, root=ids.next_root()) for _ in range(2))
    # Frozen dataclasses are not a trust boundary for deserialized payloads.
    object.__setattr__(bad, field, value)
    with pytest.raises(ValueError):
        route(markets=markets, messages=(good, bad))
    assert not markets[7]._submitted_order_records
    assert not markets[7].event_queue._scheduled_activities


def test_pending_conflicts_are_owner_and_tick_scoped_after_pickle() -> None:
    queue = EventQueue(rand_seed=123, asset_id=7)
    ids = OwnedOrderIds(owner_id=1)
    peer = OwnedOrderIds(owner_id=2)
    target, past, future = (ids.next_root() for _ in range(3))
    peer_target, peer_root = peer.next_root(), peer.next_root()
    for message in (
        modify(asset_id=7, root=target, replacement=past, time=0, request_id="past"),
        modify(asset_id=7, root=target, replacement=future, time=3, request_id="future"),
        modify(
            asset_id=7,
            root=peer_target,
            replacement=peer_root,
            time=3,
            request_id="peer",
            agent_id=2,
        ),
    ):
        queue.schedule_command(message)
    for candidate in (queue, pickle.loads(pickle.dumps(queue))):
        with TickContext.worker_decision(day=0, tick=1, agent_id=1):
            assert candidate.pending_routing_conflicts(
                agent_id=1,
                current_time=1,
                root_ids={past, future, peer_root},
                command_keys={(0, "past"), (3, "future"), (3, "peer")},
            ) == ({future}, {(3, "future")})
            with pytest.raises(RuntimeError):
                candidate.pending_routing_conflicts(
                    agent_id=2, current_time=1, root_ids=set(), command_keys=set()
                )


def test_randomized_conflict_checks_match_previous_algorithm() -> None:
    rng = Random(4968)
    ids = OwnedOrderIds(owner_id=1)
    target = ids.next_root()
    roots = [ids.next_root() for _ in range(24)]
    allowed = frozenset((7, 8, 9))
    # Independent reference: the previous implementation materialized pending
    # commands and searched every authorized ledger separately for each root.
    for _ in range(150):
        markets = {}
        for asset in (7, 8, 9, 10):
            queue = EventQueue(rand_seed=123, asset_id=asset)
            for i, root in enumerate(rng.sample(roots, rng.randrange(5))):
                queue.schedule_command(
                    modify(
                        asset_id=asset,
                        root=target,
                        replacement=root,
                        time=rng.randrange(5),
                        request_id=f"r{i}",
                    )
                )
            markets[asset] = SimpleNamespace(
                event_queue=queue,
                _submitted_order_records=dict.fromkeys(rng.sample(roots, rng.randrange(5))),
            )
        messages = tuple(
            order(asset_id=rng.choice(sorted(allowed)), root=root, time=2)
            if rng.randrange(2)
            else modify(
                asset_id=rng.choice(sorted(allowed)),
                root=target,
                replacement=root,
                time=2,
                request_id=f"r{i}",
            )
            for i, root in enumerate(rng.sample(roots, rng.randrange(1, 8)))
        )
        with TickContext.worker_decision(day=0, tick=2, agent_id=1):
            pending = {
                (asset, cmd.time, cmd.request_id): cmd
                for asset in allowed
                for cmd in markets[asset].event_queue.own_pending_commands(
                    agent_id=1, current_time=2
                )
            }
            reserved = {cmd.replacement_order_id for cmd in pending.values()}
            expected = None
            for message in messages:
                root = (
                    message.order_id
                    if isinstance(message, OrderInstruction)
                    else message.replacement_order_id
                )
                if root in reserved or any(
                    root in markets[asset]._submitted_order_records for asset in allowed
                ):
                    expected = (
                        "Root order ID has already been submitted or reserved in this session"
                    )
                    break
                if (
                    isinstance(message, ModifyOrder)
                    and (message.asset_id, message.time, message.request_id) in pending
                ):
                    expected = "Duplicate pending exchange command identity"
                    break
            if expected is None:
                MarketMessageRouter._validate_venue_conflicts(
                    markets=markets, allowed=allowed, messages=messages, agent_id=1, tick=2
                )
            else:
                with pytest.raises(ValueError) as error:
                    MarketMessageRouter._validate_venue_conflicts(
                        markets=markets, allowed=allowed, messages=messages, agent_id=1, tick=2
                    )
                assert str(error.value) == expected
