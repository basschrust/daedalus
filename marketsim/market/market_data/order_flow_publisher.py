"""Publish anonymous completed order flow from existing exchange audit records.

No EventQueue inspection, no future submissions, no new daily audit ledger.
This is a public order-level feed, independent of any particular strategy.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from itertools import islice

from marketsim.market.market_data.order_flow_view import (
    OrderFlowCancellation,
    OrderFlowFill,
    OrderFlowOrder,
    OrderFlowView,
)
from marketsim.utils.tick_phases import TickContext, TickPhase


class OrderFlowPublisher:
    @classmethod
    def capture_subscriptions(
        cls,
        agent,
        markets,
        market_views,
        *,
        asset_ids,
        day: int,
        tick: int,
        lookback: int,
    ) -> tuple[OrderFlowView, ...]:
        context = TickContext.require_owner(agent.agent_id, tick=tick)
        if context is None or context.day != day:
            raise RuntimeError("Order flow subscriptions require an authenticated decision")
        result = []
        for asset_id in agent.markets:
            if asset_id not in asset_ids:
                continue
            view = market_views[asset_id]
            if (view.asset_id, view.day, view.tick) != (
                asset_id,
                day,
                tick,
            ) or not view.is_tradable:
                raise RuntimeError("Order flow requires a current authorized MarketView")
            result.append(cls.capture(markets[asset_id], day=day, tick=tick, lookback=lookback))
        return tuple(result)

    @classmethod
    def capture(cls, market, *, day: int, tick: int, lookback: int) -> OrderFlowView:
        context = TickContext.require(TickPhase.DECISION, tick=tick)
        if context is not None and context.day != day:
            raise RuntimeError("Order flow day disagrees with the decision")
        if market.current_day != day or tick < 0:
            raise ValueError("Invalid order flow session or tick")
        if type(lookback) is not int or lookback <= 0:
            raise ValueError("Order flow lookback must be a positive execution count")
        # Shared public observations: one immutable instance per market/tick/
        # lookback, even if an earlier actor has already submitted instructions.
        # Never cache historical queries made by standalone test callers.
        if context is None:
            return cls._capture(market, day=day, tick=tick, lookback=lookback)
        cache_day, cache_tick, views = getattr(market, "_public_order_flow_cache", (None, None, {}))
        if (cache_day, cache_tick) != (day, tick):
            views = {}
            market._public_order_flow_cache = (day, tick, views)
        if lookback not in views:
            index = getattr(market, "_completed_order_flow_index", None)
            if index is None or index.day != day:
                index = CompletedOrderFlowIndex(day=day)
                market._completed_order_flow_index = index
            views[lookback] = index.capture(market=market, tick=tick, lookback=lookback)
        return views[lookback]

    @staticmethod
    def _root(market, order_id: int) -> int:
        record = market._submitted_order_records.get(order_id)
        if record is None:
            record = market._order_remainders[order_id]
        return record["root_order_id"]

    @classmethod
    def _capture(cls, market, *, day: int, tick: int, lookback: int) -> OrderFlowView:
        executions = market._executions
        # Audit rows are append-only and chronological within the session.
        end = bisect_left(executions, tick, key=lambda row: row["time_tick"])
        records = market._submitted_order_records
        recent = executions[max(0, end - lookback) : end]
        # Extend the last L matches back to their earliest ACTUAL root arrival.
        # A scheduled arrival time in the submission registry is not evidence
        # that an instruction has reached the exchange.
        recent_roots = {
            cls._root(market, row[f"{side}_order_id"]) for row in recent for side in ("buy", "sell")
        }
        arrivals = market._order_arrivals
        last = bisect_left(arrivals, (tick,))
        start_tick = 0
        if recent_roots:
            for index in range(last - 1, -1, -1):
                arrival_tick, _, order_id = arrivals[index]
                if order_id in recent_roots:
                    recent_roots.remove(order_id)
                    start_tick = arrival_tick
                    if not recent_roots:
                        break
            if recent_roots:
                raise RuntimeError("Completed execution has no historical root arrival")
        first = bisect_left(arrivals, (start_tick,))
        visible = arrivals[first:last]
        roots = {order_id for _, _, order_id in visible}
        fills = defaultdict(list)
        cancellations = defaultdict(list)
        start = bisect_left(executions, start_tick, key=lambda row: row["time_tick"])
        for row in executions[start:end]:
            fill = OrderFlowFill(
                int(row["time_tick"]), Decimal(str(row["price"])), int(row["quantity"])
            )
            for side in ("buy", "sell"):
                root = cls._root(market, row[f"{side}_order_id"])
                if root in roots:
                    fills[root].append(fill)
        # Expiry/cancellation records created during the decision tick are
        # excluded, even if PREPARATION has already changed the public book.
        for order_id, (_, cancel_tick, quantity) in market._order_cancellations.items():
            if cancel_tick is None or not start_tick <= cancel_tick < tick:
                continue
            root = cls._root(market, order_id)
            if root in roots:
                cancellations[root].append(OrderFlowCancellation(int(cancel_tick), int(quantity)))
        orders = []
        # A dense arrival ordinal avoids exposing even the gaps in the private
        # exchange event counter (which also includes unsuccessful commands).
        for sequence, (arrival_tick, _, order_id) in enumerate(visible, start=first + 1):
            record = records[order_id]
            order = OrderFlowOrder(
                sequence,
                int(arrival_tick),
                int(record["order_type"]),
                Decimal(str(record["price"])),
                int(record["quantity"]),
                tuple(fills[order_id]),
                tuple(cancellations[order_id]),
            )
            if order.remaining_quantity < 0:
                raise RuntimeError("Order flow audit exceeds original arrival quantity")
            orders.append(order)
        return OrderFlowView(market.asset_id, day, tick, start_tick, end, tuple(orders))


class CompletedOrderFlowIndex:
    """Derived session-local index of completed exchange audit rows.

    Only completed ticks are consumed. Untouched anonymous orders retain
    their immutable object identity, allowing the delta encoder to skip
    numerical comparisons without introducing an approximate equality rule.
    This index is never authoritative and is excluded from checkpoints.
    """

    def __init__(self, *, day: int) -> None:
        self.day = day
        self._tick = -1
        self._orders: list[OrderFlowOrder] = []
        self._indices: dict[int, int] = {}
        self._execution_roots: list[tuple[int, int]] = []
        self._cancellations = 0

    def _advance(self, *, market, tick: int) -> None:
        arrivals = market._order_arrivals
        executions = market._executions
        records = market._submitted_order_records
        last = bisect_left(arrivals, (tick,))
        end = bisect_left(executions, tick, key=lambda row: row["time_tick"])
        for arrival_tick, _, order_id in arrivals[len(self._orders) : last]:
            record = records[order_id]
            index = len(self._orders)
            self._indices[order_id] = index
            self._orders.append(
                OrderFlowOrder(
                    sequence=index + 1,
                    tick=int(arrival_tick),
                    order_type=int(record["order_type"]),
                    price=Decimal(str(record["price"])),
                    quantity=int(record["quantity"]),
                )
            )
        fills: dict[int, list[OrderFlowFill]] = defaultdict(list)
        cancellations: dict[int, list[OrderFlowCancellation]] = defaultdict(list)
        for row in executions[len(self._execution_roots) : end]:
            fill = OrderFlowFill(
                int(row["time_tick"]), Decimal(str(row["price"])), int(row["quantity"])
            )
            buy = self._indices[OrderFlowPublisher._root(market, row["buy_order_id"])]
            sell = self._indices[OrderFlowPublisher._root(market, row["sell_order_id"])]
            self._execution_roots.append((buy, sell))
            fills[buy].append(fill)
            fills[sell].append(fill)

        # The exchange inserts cancellation records only once (setdefault),
        # in audit order. Visit the newly inserted tail, retaining current-
        # tick preparation expirations for the next completed observation.
        audit = market._order_cancellations
        new_ids = list(islice(reversed(audit), len(audit) - self._cancellations))
        for order_id in reversed(new_ids):
            _, cancel_tick, quantity = audit[order_id]
            if cancel_tick is not None and cancel_tick >= tick:
                break
            self._cancellations += 1
            if cancel_tick is None:
                continue
            root = OrderFlowPublisher._root(market, order_id)
            index = self._indices.get(root)
            if index is not None:
                cancellations[index].append(OrderFlowCancellation(int(cancel_tick), int(quantity)))
        for index in fills.keys() | cancellations.keys():
            old = self._orders[index]
            order = replace(
                old,
                fills=old.fills + tuple(fills.get(index, ())),
                cancellations=old.cancellations + tuple(cancellations.get(index, ())),
            )
            if order.remaining_quantity < 0:
                raise RuntimeError("Order flow audit exceeds original arrival quantity")
            self._orders[index] = order
        self._tick = tick

    def capture(self, *, market, tick: int, lookback: int) -> OrderFlowView:
        if tick < self._tick:
            # Abnormal/historical queries are not allowed to rewind the cache.
            return OrderFlowPublisher._capture(market, day=self.day, tick=tick, lookback=lookback)
        if tick > self._tick:
            self._advance(market=market, tick=tick)
        start_tick = 0
        if self._execution_roots:
            earliest = min(min(pair) for pair in self._execution_roots[-lookback:])
            start_tick = self._orders[earliest].tick
        start = bisect_left(self._orders, start_tick, key=lambda order: order.tick)
        return OrderFlowView(
            market.asset_id,
            self.day,
            tick,
            start_tick,
            len(self._execution_roots),
            tuple(self._orders[start:]),
        )
