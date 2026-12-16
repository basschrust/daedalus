"""Mixed exchange arrivals using the actual Security and FourHeap matching path."""

import pickle
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger

from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders, CancelOrder, ModifyOrder
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.order_flow_reconciliation import reconcile_order_flow
from marketsim.market.price import Price
from marketsim.utils.distributed_ids import MarketChildIds


def _id(agent=1, ordinal=0):
    return ((agent + 1) << 40) | ordinal


def _order(agent=1, ordinal=0, side=1, quantity=100, tick=0, price=100, valid_until=None):
    return Order(
        order_id=_id(agent, ordinal),
        agent_id=agent,
        asset_id=7,
        day=0,
        time=tick,
        order_type=side,
        quantity=quantity,
        price=Price(price),
        valid_until=valid_until,
    )


def _command(cls=CancelOrder, *, tick=1, request="cancel", agent=1, **fields):
    if cls is not CancelAllOrders:
        fields.setdefault("root_order_id", _id())
    if cls is ModifyOrder:
        fields.setdefault("replacement_order_id", _id(1, 10))
    return cls(agent_id=agent, asset_id=7, day=0, time=tick, request_id=request, **fields)


def _market(seed=1, mode="continuous"):
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.is_tradable = True
    market.status = "active"
    market.name = "Test"
    market.market_type = mode
    market.logger = Mock()
    market.agents = {i: SimpleNamespace(group="test") for i in range(1, 4)}
    market.agent_groups = {"test"}
    market.orders_by_agent_type = {"test": defaultdict(int)}
    market.trade_stats = {}
    market.bid_ask_history = {}
    market.traded_prices = {0: dict.fromkeys(("open", "high", "low", "close"), Price(100))}
    market.traded_prices[0]["volume"] = 0
    market.last_traded_price = Price(100)
    market.submitted_orders = []
    market._submitted_order_records = {}
    market._executions = []
    market._order_arrivals = []
    market._exchange_command_results = []
    market._exchange_event_seq = market._arrival_seq = market._execution_seq = 0
    market._order_remainders = {}
    market._order_cancellations = {}
    market._order_audit_tick = 0
    market.matched_orders = []
    market.matched_orders_hashed = {}
    market.child_ids = MarketChildIds(7)
    market.order_book = market._create_order_book()
    market.event_queue = EventQueue(rand_seed=seed)
    return market


@pytest.fixture(autouse=True)
def _quiet_matching_logs():
    logger.disable("marketsim")
    yield
    logger.enable("marketsim")


def _advance(market, tick):
    legs = market.step(tick)
    for leg in legs:
        if leg.order.order_type == 1:
            market.record_volume_and_price(leg)
    return legs


def _rest(market, order):
    market.add_orders([order])
    _advance(market, order.time)


def _live(market, agent=1):
    return [
        order
        for queue in (market.order_book.buy_unmatched, market.order_book.sell_unmatched)
        for order in queue.order_dict.values()
        if order.agent_id == agent
    ]


def _audit(market):
    checks = reconcile_order_flow(market, day=0)
    failures = [row for rows in checks.values() for row in rows if not row["passed"]]
    assert not failures, failures
    return {row["order_id"]: row for row in market._build_order_audit_rows()}


def _seed_for(first, second):
    """Find a real addressed-Philox ordering, without mocking arrival priority."""
    for seed in range(256):
        queue = EventQueue(rand_seed=seed)
        queue.schedule_activity(deepcopy(first))
        queue.schedule_activity(deepcopy(second))
        head = queue.get_activities(first.time)[0]
        if type(head) is type(first) and head == first:
            return seed
    raise AssertionError("Expected both arrival orders to be reachable")


def test_commands_are_immutable_and_deferred():
    market = _market()
    _rest(market, _order())
    cmd = _command()
    with pytest.raises(FrozenInstanceError):
        cmd.time = 2
    market.submit_command(cmd)
    assert _live(market)[0].quantity == 100
    assert not market._exchange_command_results
    _advance(market, 1)
    result = market._exchange_command_results[0]
    assert result.status == "APPLIED"
    assert result.cancelled_quantity == 100
    assert not _live(market)
    assert _audit(market)[_id()]["status"] == "CANCELLED"


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("quantity", [40, 100, 150])
@pytest.mark.parametrize("fill_first", [True, False])
def test_same_tick_cancel_fill_race(mode, side, quantity, fill_first):
    opposing = _order(agent=2, side=-side, quantity=quantity, tick=1)
    cmd = _command()
    seed = _seed_for(opposing, cmd) if fill_first else _seed_for(cmd, opposing)
    market = _market(seed, mode)
    _rest(market, _order(side=side))
    market.submit_command(cmd)
    market.add_orders([opposing])
    _advance(market, 1)
    result = market._exchange_command_results[0]
    filled = min(100, quantity) if fill_first else 0
    assert sum(execution["quantity"] for execution in market._executions) == filled
    assert result.cancelled_quantity == 100 - filled
    assert result.status == ("REJECTED" if filled == 100 else "APPLIED")
    if filled:
        assert market._executions[0]["event_seq"] < result.event_seq
    assert not _live(market)
    rows = _audit(market)
    assert rows[_id()]["executed_quantity"] == filled
    assert rows[_id()]["status"] == ("EXECUTED" if filled == 100 else "CANCELLED")
    if 0 < filled < 100:
        assert result.cancelled_order_ids != (_id(),)
        child = rows[result.cancelled_order_ids[0]]
        assert child["root_order_id"] == _id()


def test_cancel_root_after_multiple_partial_fills():
    market = _market()
    _rest(market, _order())
    for tick, quantity in ((1, 40), (2, 25)):
        _rest(market, _order(agent=2, ordinal=tick, side=-1, quantity=quantity, tick=tick))
    remainder = _live(market)[0]
    assert remainder.quantity == 35
    assert remainder.root_order_id == _id()
    assert remainder.parent_id != _id()
    market.submit_command(_command(tick=3))
    _advance(market, 3)
    result = market._exchange_command_results[0]
    assert result.cancelled_order_ids == (remainder.order_id,)
    assert result.cancelled_quantity == 35
    assert _audit(market)[_id()]["executed_quantity"] == 65


@pytest.mark.parametrize(
    "fields,status,reason,remaining,replacement",
    [
        ({"new_price": 99}, "APPLIED", "REPLACED", 0, 60),
        ({"new_total_quantity": 80}, "APPLIED", "REPLACED", 0, 40),
        ({"new_total_quantity": 130}, "APPLIED", "REPLACED", 0, 90),
        ({"new_total_quantity": 40}, "APPLIED", "REDUCED_TO_EXECUTED", 0, 0),
        ({"new_total_quantity": 39}, "REJECTED", "TOTAL_BELOW_EXECUTED", 60, 0),
        ({"new_total_quantity": 100}, "NO_OP", "UNCHANGED", 60, 0),
        ({"new_price": 100}, "NO_OP", "UNCHANGED", 60, 0),
    ],
)
def test_modify_after_partial_fill(fields, status, reason, remaining, replacement):
    market = _market()
    _rest(market, _order(valid_until=8))
    _rest(market, _order(agent=2, side=-1, quantity=40, tick=1))
    cmd = _command(ModifyOrder, tick=2, **fields)
    market.submit_command(cmd)
    _advance(market, 2)
    result = market._exchange_command_results[0]
    assert (result.status, result.reason) == (status, reason)
    assert result.replacement_quantity == replacement
    assert result.cancelled_quantity == (60 if status == "APPLIED" else 0)
    assert sum(o.quantity for o in _live(market) if o.root_order_id == _id()) == remaining
    rows = _audit(market)
    assert rows[_id()]["executed_quantity"] == 40
    if replacement:
        new = _live(market)[0]
        assert new.order_id == cmd.replacement_order_id
        assert new.root_order_id == cmd.replacement_order_id
        assert new.valid_until == 8
        assert new.quantity == replacement
        assert new.time == 2
        assert rows[new.order_id]["quantity"] == replacement
    else:
        assert cmd.replacement_order_id not in rows


@pytest.mark.parametrize("fill_first", [True, False])
@pytest.mark.parametrize("quantity", [40, 100])
def test_same_tick_modify_fill_race(fill_first, quantity):
    cmd = _command(ModifyOrder, new_total_quantity=80)
    incoming = _order(agent=2, side=-1, quantity=quantity, tick=1)
    seed = _seed_for(incoming, cmd) if fill_first else _seed_for(cmd, incoming)
    market = _market(seed)
    _rest(market, _order())
    market.add_orders([incoming])
    market.submit_command(cmd)
    _advance(market, 1)
    result = market._exchange_command_results[0]
    if fill_first:
        assert result.status == ("REJECTED" if quantity == 100 else "APPLIED")
        assert result.replacement_quantity == (40 if quantity == 40 else 0)
        assert market._executions[0]["event_seq"] < result.event_seq
    else:
        assert result.status == "APPLIED"
        assert result.replacement_quantity == 80
        assert market._executions[0]["event_seq"] > result.event_seq
    _audit(market)


def test_price_modification_can_execute_immediately_at_resting_price():
    market = _market()
    market.add_orders([_order(price=99), _order(agent=2, side=-1, price=101)])
    _advance(market, 0)
    cmd = _command(ModifyOrder, new_price=102)
    market.submit_command(cmd)
    _advance(market, 1)
    result = market._exchange_command_results[0]
    assert result.replacement_order_id == cmd.replacement_order_id
    execution = market._executions[0]
    assert execution["buy_order_id"] == cmd.replacement_order_id
    assert execution["price"] == 101
    assert execution["quantity"] == 100
    assert result.event_seq < execution["arrival_seq"] < execution["event_seq"]
    assert _audit(market)[_id()]["executed_quantity"] == 0


@pytest.mark.parametrize("modify_first", [True, False])
def test_competing_commands_do_not_resurrect_cancelled_root(modify_first):
    modify = _command(ModifyOrder, request="amend", new_price=99)
    cancel = _command()
    seed = _seed_for(modify, cancel) if modify_first else _seed_for(cancel, modify)
    market = _market(seed)
    _rest(market, _order())
    market.submit_command(cancel)
    market.submit_command(modify)
    _advance(market, 1)
    first, second = market._exchange_command_results
    assert (first.status, second.status) == ("APPLIED", "REJECTED")
    assert second.reason == "NO_LIVE_ROOT"
    if modify_first:
        assert _live(market)[0].order_id == modify.replacement_order_id
        market.submit_command(_command(tick=2, root_order_id=modify.replacement_order_id))
        _advance(market, 2)
        assert not _live(market)
    else:
        assert not _live(market)
    _audit(market)


def test_cancel_all_only_owns_current_resting_orders():
    market = _market()
    market.add_orders(
        [
            _order(price=99),
            _order(ordinal=1, side=-1, price=101),
            _order(agent=2, price=98),
            _order(ordinal=2, tick=3, price=97),
        ]
    )
    _advance(market, 0)
    market.submit_command(_command(CancelAllOrders))
    _advance(market, 1)
    assert market._exchange_command_results[0].cancelled_quantity == 200
    assert not _live(market)
    assert len(_live(market, 2)) == 1
    _audit(market)
    _advance(market, 2)
    _advance(market, 3)
    assert _live(market)[0].order_id == _id(1, 2)
    _audit(market)


@pytest.mark.parametrize("order_first", [True, False])
def test_cancel_all_and_submission_in_same_batch(order_first):
    order = _order(tick=1)
    cmd = _command(CancelAllOrders)
    seed = _seed_for(order, cmd) if order_first else _seed_for(cmd, order)
    market = _market(seed)
    market.add_orders([order])
    market.submit_command(cmd)
    _advance(market, 1)
    assert market._exchange_command_results[0].status == ("APPLIED" if order_first else "NO_OP")
    assert len(_live(market)) == (0 if order_first else 1)
    _audit(market)


@pytest.mark.parametrize("cls", [CancelOrder, ModifyOrder])
def test_stale_after_expiry(cls):
    market = _market()
    _rest(market, _order(valid_until=0))
    fields = {"new_price": 99} if cls is ModifyOrder else {}
    market.submit_command(_command(cls, **fields))
    _advance(market, 1)
    assert market._exchange_command_results[0].reason == "NO_LIVE_ROOT"
    assert not _live(market)
    _audit(market)


def test_wrong_owner_unknown_agent_and_not_yet_arrived_root():
    market = _market()
    _rest(market, _order())
    market.add_orders([_order(ordinal=1, tick=3)])
    market.submit_command(_command(agent=2))
    market.submit_command(_command(agent=90))
    market.submit_command(_command(request="future", root_order_id=_id(1, 1)))
    _advance(market, 1)
    results = {
        r.command.request_id: r for r in market._exchange_command_results if r.command.agent_id == 1
    }
    assert results["future"].reason == "NO_LIVE_ROOT"
    assert {r.reason for r in market._exchange_command_results} == {"UNKNOWN_AGENT", "NO_LIVE_ROOT"}
    assert len(_live(market)) == 1
    _advance(market, 2)
    _advance(market, 3)
    assert len(_live(market)) == 2
    _audit(market)


def test_replacement_id_already_reserved_by_submission_is_rejected():
    market = _market()
    _rest(market, _order())
    market.add_orders([_order(ordinal=10, tick=3)])
    market.submit_command(_command(ModifyOrder, new_price=99))
    _advance(market, 1)
    assert market._exchange_command_results[0].reason == "REPLACEMENT_ID_USED"
    assert _live(market)[0].order_id == _id()
    assert not market._order_cancellations
    _audit(market)


def test_queue_mixed_batch_permutations_concurrency_and_pickle():
    orders = [_order(agent=2, ordinal=i, tick=1) for i in range(30)]
    commands = [_command(request=f"cancel-{i}") for i in range(30)]
    events = orders + commands
    baseline = EventQueue(rand_seed=67)
    reference = EventQueue(rand_seed=67)
    concurrent = EventQueue(rand_seed=67)
    for order in orders:
        reference.schedule_activity(deepcopy(order))
    for event in events:
        baseline.schedule_activity(deepcopy(event))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(concurrent.schedule_activity, deepcopy(list(reversed(events)))))
    restored = pickle.loads(pickle.dumps(concurrent))
    expected = baseline.get_activities(1)
    assert concurrent.get_activities(1) == expected == restored.get_activities(1)
    assert baseline.debug_snapshot() == restored.debug_snapshot()
    assert [event.order_id for event in expected if isinstance(event, Order)] == [
        order.order_id for order in reference.get_activities(1)
    ]
    with pytest.raises(RuntimeError, match="sealed tick"):
        restored.schedule_command(commands[0])
    assert restored.get_activities(1) == []


def test_duplicate_command_identity_rejected_without_affecting_other_ticks():
    queue = EventQueue()
    queue.schedule_command(_command())
    with pytest.raises(ValueError, match="Duplicate"):
        queue.schedule_command(_command(ModifyOrder, new_price=99))
    queue.schedule_command(_command(tick=2))
    assert len(queue.get_activities(1)) == len(queue.get_activities(2)) == 1


@pytest.mark.parametrize("field,value", [("asset_id", 8), ("day", 1)])
def test_market_rejects_misrouted_commands(field, value):
    market = _market()
    with pytest.raises(ValueError, match="another market or day"):
        market.submit_command(replace(_command(), **{field: value}))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"new_price": 0},
        {"new_price": float("nan")},
        {"new_total_quantity": -1},
        {"new_total_quantity": 2**31},
        {"new_total_quantity": 1.5},
        {"new_price": 99, "replacement_order_id": _id()},
        {"new_price": 99, "replacement_order_id": _id(2, 10)},
    ],
)
def test_invalid_modifications_fail_at_creation(fields):
    with pytest.raises(ValueError):
        _command(ModifyOrder, **fields)


def test_reconciliation_detects_missing_command_acknowledgement():
    market = _market()
    market.submit_command(_command())
    _advance(market, 1)
    _audit(market)
    market._exchange_command_results.clear()
    checks = reconcile_order_flow(market, day=0)
    assert not checks["eod_chk_seq"][0]["passed"]


@pytest.mark.parametrize("order_first", [True, False])
@pytest.mark.parametrize("cls", [CancelOrder, ModifyOrder])
def test_control_can_arrive_before_target_submission(order_first, cls):
    order = _order(tick=1)
    fields = {"new_price": 99} if cls is ModifyOrder else {}
    cmd = _command(cls, **fields)
    seed = _seed_for(order, cmd) if order_first else _seed_for(cmd, order)
    market = _market(seed)
    market.add_orders([order])
    market.submit_command(cmd)
    _advance(market, 1)
    result = market._exchange_command_results[0]
    if order_first:
        assert result.status == "APPLIED"
        assert all(o.root_order_id != _id() for o in _live(market))
    else:
        assert result.status == "REJECTED"
        assert _live(market)[0].order_id == _id()
    _audit(market)


def test_multiple_amendments_preserve_each_roots_conservation():
    market = _market()
    _rest(market, _order())
    _rest(market, _order(agent=2, side=-1, quantity=40, tick=1))
    first = _command(ModifyOrder, tick=2, new_total_quantity=90)
    market.submit_command(first)
    _advance(market, 2)
    _rest(market, _order(agent=2, ordinal=1, side=-1, quantity=10, tick=3))
    second = _command(
        ModifyOrder,
        tick=4,
        root_order_id=first.replacement_order_id,
        replacement_order_id=_id(1, 11),
        new_total_quantity=30,
    )
    market.submit_command(second)
    _advance(market, 4)
    assert _live(market)[0].quantity == 20
    assert [r.replacement_quantity for r in market._exchange_command_results] == [50, 20]
    rows = _audit(market)
    assert rows[_id()]["executed_quantity"] == 40
    assert rows[first.replacement_order_id]["executed_quantity"] == 10
    assert rows[second.replacement_order_id]["executed_quantity"] == 0


def test_adding_command_preserves_existing_command_and_order_priorities():
    order = _order(tick=1)
    commands = [_command(request=f"request-{i}") for i in range(20)]
    extra = _command(request="additional")
    baseline = EventQueue(rand_seed=67)
    expanded = EventQueue(rand_seed=67)
    for event in [order, *commands]:
        baseline.schedule_activity(deepcopy(event))
    for event in [extra, *reversed(commands), order]:
        expanded.schedule_activity(deepcopy(event))
    expected = baseline.get_activities(1)
    actual = [event for event in expanded.get_activities(1) if event != extra]
    assert actual == expected


def test_mixed_event_comparison_does_not_assume_order_id():
    order = _order(tick=1)
    cmd = _command()
    assert order != cmd
    assert cmd != order
    assert cmd in [order, cmd]
