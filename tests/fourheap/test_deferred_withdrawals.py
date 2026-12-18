"""Decision-time withdrawals and hedge replacements against the real exchange."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger

from marketsim.agent.helpers.rng import logical_tick
from marketsim.agent.option_market_maker_zoh import OptionMMZOHAgent
from marketsim.market.fourheap.event_queue import EventQueue
from marketsim.market.fourheap.exchange_events import CancelAllOrders
from marketsim.market.fourheap.order import Order
from marketsim.market.instruments.security import Security
from marketsim.market.order_flow_reconciliation import reconcile_order_flow
from marketsim.market.price import Price
from marketsim.portfolio.account import Portfolio
from marketsim.utils.distributed_ids import MarketChildIds, OwnedOrderIds


def _order(agent=1, ordinal=0, side=1, quantity=100, tick=0, price=100, valid_until=None):
    return Order(
        order_id=((agent + 1) << 40) | ordinal,
        agent_id=agent,
        asset_id=7,
        day=0,
        time=tick,
        order_type=side,
        quantity=quantity,
        price=Price(price),
        valid_until=valid_until,
    )


def _market(seed=1):
    market = object.__new__(Security)
    market.asset_id = 7
    market.current_day = 0
    market.status = "active"
    market.is_tradable = True
    market.name = "Test"
    market.market_type = "continuous"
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


def _withdrawal(**fields):
    return CancelAllOrders(
        agent_id=1,
        asset_id=7,
        day=0,
        time=1,
        request_id="withdraw-old-quotes",
        **fields,
    )


def _seed_for(first, second):
    for seed in range(256):
        queue = EventQueue(rand_seed=seed)
        queue.schedule_activity(deepcopy(first))
        queue.schedule_activity(deepcopy(second))
        head = queue.get_activities(first.time)[0]
        if type(head) is type(first) and head == first:
            return seed
    raise AssertionError("Expected both arrival orders to be reachable")


def test_withdrawal_uses_dispatch_clock_and_preserves_information_until_execution():
    market = _market()
    original = _order()
    _rest(market, original)
    views = []

    def withdraw(current_time):
        market.withdraw_all(agent_id=1)
        views.append(market.order_book.get_best_bid())

    def observe(current_time):
        views.append(market.order_book.get_best_bid())

    for action in (withdraw, observe):
        with logical_tick(day=0, tick=1):
            action(current_time=1)
    assert views == [Price(100), Price(100)]
    assert _live(market) == [original]
    assert not market._order_cancellations
    assert not market._exchange_command_results
    _advance(market, 1)
    assert not _live(market)
    (result,) = market._exchange_command_results
    assert result.command == _withdrawal(resting_before_tick=1)
    assert result.cancelled_quantity == 100
    row = _audit(market)[original.order_id]
    assert row["cancel_time"] == 1
    assert row["cancel_reason"] == "AGENT_WITHDRAWAL"


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("order_first", [True, False])
def test_same_tick_new_quote_survives_old_quote_withdrawal(side, order_first):
    command = _withdrawal(resting_before_tick=1)
    fresh = _order(ordinal=1, side=side, quantity=10, tick=1)
    seed = _seed_for(fresh, command) if order_first else _seed_for(command, fresh)
    market = _market(seed)
    old = _order(side=side)
    _rest(market, old)
    market.withdraw_all(agent_id=1, current_time=1)
    market.add_orders([fresh])
    assert _live(market) == [old]
    _advance(market, 1)
    assert _live(market) == [fresh]
    assert market._exchange_command_results[0].cancelled_order_ids == (old.order_id,)
    rows = _audit(market)
    assert rows[old.order_id]["status"] == "CANCELLED"
    assert rows[fresh.order_id]["status"] == "UNMATCHED"


@pytest.mark.parametrize("quantity", [40, 100, 150])
@pytest.mark.parametrize("fill_first", [True, False])
def test_withdrawal_races_with_counterparty_and_resolves_partial_child(quantity, fill_first):
    command = _withdrawal(resting_before_tick=1)
    incoming = _order(agent=2, side=-1, quantity=quantity, tick=1)
    seed = _seed_for(incoming, command) if fill_first else _seed_for(command, incoming)
    market = _market(seed)
    old = _order()
    _rest(market, old)
    market.withdraw_all(agent_id=1, current_time=1)
    market.add_orders([incoming])
    _advance(market, 1)
    expected_fill = min(quantity, 100) if fill_first else 0
    (result,) = market._exchange_command_results
    assert result.cancelled_quantity == 100 - expected_fill
    assert result.status == ("APPLIED" if expected_fill < 100 else "NO_OP")
    assert not _live(market)
    rows = _audit(market)
    assert rows[old.order_id]["executed_quantity"] == expected_fill
    if 0 < expected_fill < 100:
        (cancelled_id,) = result.cancelled_order_ids
        assert cancelled_id != old.order_id
        assert rows[cancelled_id]["root_order_id"] == old.order_id


def test_own_observation_is_detached_and_does_not_expose_other_owners():
    market = _market()
    old = _order()
    _rest(market, old)
    own = _order(ordinal=1, tick=3, quantity=7)
    other = _order(agent=2, tick=3, quantity=12)
    market.add_orders([own, other])
    resting, pending = market.own_open_orders(agent_id=1, current_time=1)
    assert resting.order_id == old.order_id and not resting.awaiting_arrival
    assert pending.order_id == own.order_id and pending.awaiting_arrival
    with pytest.raises(FrozenInstanceError):
        pending.quantity = 999
    own.quantity = 8
    assert pending.quantity == 7
    # Restore original size so the immutable submission remains consistent.
    own.quantity = 7
    market.withdraw_all(agent_id=1, current_time=1)
    _advance(market, 1)
    assert market.event_queue.scheduled_activities[3] == [own, other]
    _advance(market, 2)
    _advance(market, 3)
    assert _live(market) == [own]
    assert _live(market, 2) == [other]
    _audit(market)


def test_expiring_order_has_expiry_reason_not_agent_withdrawal():
    market = _market()
    old = _order(valid_until=0)
    _rest(market, old)
    market.withdraw_all(agent_id=1, current_time=1)
    _advance(market, 1)
    assert market._exchange_command_results[0].status == "NO_OP"
    assert _audit(market)[old.order_id]["cancel_reason"] == "VALIDITY_EXPIRED"


def test_withdrawal_requires_valid_tick_and_rejects_late_submission():
    market = _market()
    with pytest.raises(RuntimeError, match="requires logical dispatch"):
        market.withdraw_all(agent_id=1)
    with logical_tick(day=1, tick=0), pytest.raises(ValueError, match="logical tick"):
        market.withdraw_all(agent_id=1)
    with logical_tick(day=0, tick=0), pytest.raises(ValueError, match="logical tick"):
        market.withdraw_all(agent_id=1, current_time=1)
    _advance(market, 0)
    with pytest.raises(RuntimeError, match="sealed tick"):
        market.withdraw_all(agent_id=1, current_time=0)


@pytest.mark.parametrize("cutoff", [-1, 2, True, 0.5])
def test_invalid_withdrawal_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        _withdrawal(resting_before_tick=cutoff)


def test_cancel_scope_is_immutable_and_canonical():
    root = _order().order_id
    other_root = _order(ordinal=1).order_id
    cmd = _withdrawal(root_order_ids=(other_root, root, root))
    assert cmd.root_order_ids == (root, other_root)
    with pytest.raises(TypeError, match="immutable tuple"):
        _withdrawal(root_order_ids=[root])
    with pytest.raises(ValueError, match="root order ID"):
        _withdrawal(root_order_ids=(1 << 62,))
    with pytest.raises(ValueError, match="reason"):
        _withdrawal(reason="UNSUPPORTED")


@pytest.mark.parametrize("fill_first", [True, False])
@pytest.mark.parametrize("quantity", [2, 5])
def test_hedge_reversal_recalculates_using_fills_before_cancellation(quantity, fill_first):
    hedger = object.__new__(OptionMMZOHAgent)
    hedger.portfolio = Portfolio(agent_id=1, instrument_classes={})
    hedger.agent_id = 1
    hedger.current_day = 0
    hedger.logger = Mock()
    hedger.order_ids = OwnedOrderIds(owner_id=1)
    original = _order(side=-1, quantity=5)
    assert hedger.next_order_id() == original.order_id
    cmd = CancelAllOrders(
        agent_id=1,
        asset_id=7,
        day=0,
        time=1,
        request_id="hedge-replace",
        root_order_ids=(original.order_id,),
        reason="STRATEGY_REPLACED",
    )
    incoming = _order(agent=2, side=1, quantity=quantity, tick=1)
    seed = _seed_for(incoming, cmd) if fill_first else _seed_for(cmd, incoming)
    market = _market(seed)
    _rest(market, original)
    underlying = SimpleNamespace(asset_id=8, is_tradable=False, short_name="INDEX")
    market.underlying = underlying
    market.expiration = 10
    market.multiplier = 20
    hedger.underlying_markets = {8: underlying}
    hedger.hedge_futures = {7: market}
    hedger.futures_position = {7: 0}
    hedger.greeks_agg = {8: {"delta": -100}}
    hedger.hedge(current_time=1)
    assert _live(market) == [original]
    assert not market.event_queue.scheduled_activities
    market.add_orders([incoming])
    legs = _advance(market, 1)
    # Mirror the simulator's settlement boundary using actual matched legs.
    for leg in legs:
        if leg.order.agent_id == hedger.agent_id:
            hedger.futures_position[7] += leg.order.order_type * leg.volume
    filled = quantity if fill_first else 0
    assert hedger.futures_position[7] == -filled
    (result,) = market._exchange_command_results
    assert result.cancelled_quantity == 5 - filled
    hedger.hedge(current_time=2)
    (new,) = market.event_queue.scheduled_activities[2]
    assert (new.order_type, new.quantity) == (1, 5 + filled)
    _audit(market)


def test_decision_invocation_order_does_not_change_withdrawing_agents_results():
    def run(reverse):
        market = _market(seed=67)
        market.add_orders([_order(agent=1), _order(agent=2, side=-1, price=101)])
        _advance(market, 0)
        observations = {}

        def decide(agent_id):
            def action(current_time):
                market.withdraw_all(agent_id=agent_id)
                observations[agent_id] = (
                    market.order_book.get_best_bid(),
                    market.order_book.get_best_ask(),
                )
                market.add_orders(
                    [
                        _order(
                            agent=agent_id,
                            ordinal=1,
                            side=1 if agent_id == 1 else -1,
                            tick=current_time,
                        )
                    ]
                )

            return action

        for agent_id in (2, 1) if reverse else (1, 2):
            with logical_tick(day=0, tick=1):
                decide(agent_id)(current_time=1)
        assert observations == {1: (Price(100), Price(101)), 2: (Price(100), Price(101))}
        _advance(market, 1)
        return (
            observations,
            market._order_arrivals,
            market._executions,
            market._exchange_command_results,
            _audit(market),
            market.traded_prices,
        )

    assert run(False) == run(True)
