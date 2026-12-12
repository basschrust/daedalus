"""Read-only end-of-day order-flow reconciliation.

Canonical matches, legacy participant legs, order lineage, the active book,
and tick candles are independent accounting perspectives. This module checks
that they agree; it never inserts, cancels, or otherwise changes an order.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from math import isclose
from typing import Any


def _price(value: Any) -> Decimal:
    return Decimal(str(value))


def _counterparty_key(
    *,
    side: int,
    order_id: int,
    counterparty_id: int,
    agent_id: int,
    tick: int,
    quantity: int,
    price: Any,
) -> tuple:
    return (
        int(side),
        int(order_id),
        int(counterparty_id) if counterparty_id is not None else -1,
        int(agent_id),
        int(tick),
        int(quantity),
        _price(price),
    )


def reconcile_order_flow(market: Any, *, day: int) -> list[dict]:
    """Return seven pre-persistence check rows (the eighth checks DB IDs).

    Each failure includes a short diagnostic, for durable EoD storage. Missing
    or inconsistent data is a FAILED check, not an implicitly successful one.
    """
    rows = market._build_order_audit_rows()
    by_id = {int(r["order_id"]): r for r in rows}
    executions = list(market._executions)
    legs = list(market.matched_orders)
    results: list[dict] = []

    def record(name: str, issues: list[str], ok_detail: str = "OK") -> None:
        details = "; ".join(issues[:5]) if issues else ok_detail
        if len(issues) > 5:
            details += f"; +{len(issues) - 5} more"
        results.append(
            {
                "day": day,
                "asset_id": market.asset_id,
                "check_name": name,
                "passed": not issues,
                "details": details[:1900],
            }
        )

    # 1. Both participants of each canonical match are present exactly once
    # in the legacy two-leg ledger, with correct side/agent/price/volume.
    issues: list[str] = []
    expected: Counter[tuple] = Counter()
    actual: Counter[tuple] = Counter()
    for e in executions:
        b, s = int(e["buy_order_id"]), int(e["sell_order_id"])
        q = int(e["quantity"])
        if b == s or q <= 0 or e["aggressor_side"] not in {"BUY", "SELL"}:
            issues.append(f"event_seq={e['event_seq']}: invalid sides/quantity")
        for side, oid, cp, agent in (
            (1, b, s, e["buy_agent_id"]),
            (-1, s, b, e["sell_agent_id"]),
        ):
            order = by_id.get(oid)
            if order is None:
                issues.append(f"event_seq={e['event_seq']}: unknown order_id={oid}")
            elif int(order["order_type"]) != side or int(order["agent_id"]) != int(agent):
                issues.append(f"event_seq={e['event_seq']}: wrong side/agent order_id={oid}")
            expected[
                _counterparty_key(
                    side=side,
                    order_id=oid,
                    counterparty_id=cp,
                    agent_id=agent,
                    tick=e["time_tick"],
                    quantity=q,
                    price=e["price"],
                )
            ] += 1
    for leg in legs:
        o = leg.order
        actual[
            _counterparty_key(
                side=o.order_type,
                order_id=o.order_id,
                counterparty_id=o.matched_with,
                agent_id=o.agent_id,
                tick=leg.time,
                quantity=leg.volume,
                price=leg.price,
            )
        ] += 1
    missing, extra = expected - actual, actual - expected
    if missing:
        issues.append(
            f"missing participant legs={sum(missing.values())}, sample={next(iter(missing))}"
        )
    if extra:
        issues.append(
            f"unexpected participant legs={sum(extra.values())}, sample={next(iter(extra))}"
        )
    record("execution_counterparties", issues, f"{len(executions)} matches, {len(legs)} legs")

    # 2. Buy/sell leg volumes each reconcile to canonical market volume.
    buy_volume = sum(int(leg.volume) for leg in legs if leg.order.order_type == 1)
    sell_volume = sum(int(leg.volume) for leg in legs if leg.order.order_type == -1)
    canonical_volume = sum(int(e["quantity"]) for e in executions)
    record(
        "volume_conservation",
        []
        if buy_volume == sell_volume == canonical_volume
        else [f"buy={buy_volume}, sell={sell_volume}, canonical={canonical_volume}"],
        f"buy=sell=canonical={canonical_volume}",
    )

    # 3. No order (including a remainder subtree) can execute beyond the
    # quantity submitted for that order. Also ensure lineage consistency.
    issues = []
    if len(by_id) != len(rows):
        issues.append("duplicate order_id in market_orders snapshots")
    for r in rows:
        oid = int(r["order_id"])
        qty = int(r["quantity"])
        filled = int(r["executed_quantity"])
        root = int(r["root_order_id"])
        if qty <= 0 or filled < 0 or filled > qty:
            issues.append(f"order={oid} quantity={qty} executed={filled}")
        if root not in by_id:
            issues.append(f"order={oid} missing root={root}")
        elif by_id[root]["parent_id"] is not None:
            issues.append(f"order={oid} root={root} is not an original order")
        parent = r["parent_id"]
        if parent is not None:
            if parent not in by_id:
                issues.append(f"order={oid} missing parent={parent}")
            elif int(by_id[parent]["root_order_id"]) != root:
                issues.append(f"order={oid} parent/root mismatch")
    record("order_quantity_bounds", issues, f"{len(rows)} order/remainder records")

    # 4. Independent quantity sources: root submissions, canonical fills,
    # actual cancellation quantities, active LOB orders, pending arrivals.
    filled_by_root: dict[int, int] = defaultdict(int)
    for e in executions:
        for oid in (int(e["buy_order_id"]), int(e["sell_order_id"])):
            if oid in by_id:
                filled_by_root[int(by_id[oid]["root_order_id"])] += int(e["quantity"])
    cancelled_by_root: dict[int, int] = defaultdict(int)
    issues = []
    for oid, cancellation in getattr(market, "_order_cancellations", {}).items():
        if oid not in by_id:
            issues.append(f"cancelled unknown order={oid}")
            continue
        if len(cancellation) < 3:
            issues.append(f"order={oid} cancellation quantity was not captured")
            continue
        q = int(cancellation[2])
        if q <= 0:
            issues.append(f"order={oid} cancelled nonpositive quantity={q}")
        cancelled_by_root[int(by_id[oid]["root_order_id"])] += q
    outstanding_by_root: dict[int, int] = defaultdict(int)
    seen_active: set[int] = set()
    for heap in (market.order_book.buy_unmatched, market.order_book.sell_unmatched):
        for oid, order in heap.order_dict.items():
            if oid in seen_active:
                issues.append(f"order={oid} appears twice in live LOB")
            seen_active.add(oid)
            if oid not in by_id:
                issues.append(f"LOB has unknown order={oid}")
            else:
                outstanding_by_root[int(by_id[oid]["root_order_id"])] += int(order.quantity)
    for pending in market.event_queue.scheduled_activities.values():
        for order in pending:
            oid = order.order_id
            if oid in seen_active:
                issues.append(f"order={oid} is both queued and booked")
            seen_active.add(oid)
            if oid not in by_id:
                issues.append(f"pending unknown order={oid}")
            else:
                outstanding_by_root[int(by_id[oid]["root_order_id"])] += int(order.quantity)
    for r in rows:
        if r["parent_id"] is not None:
            continue
        root = int(r["order_id"])
        submitted = int(r["quantity"])
        fills = filled_by_root[root]
        cancelled = cancelled_by_root[root]
        live = outstanding_by_root[root]
        if submitted != fills + cancelled + live:
            issues.append(
                f"root={root}: submitted={submitted}, executed={fills}, "
                f"cancelled={cancelled}, outstanding={live}"
            )
    record("root_quantity_conservation", issues, f"{len(market.submitted_orders)} submissions")

    # 5. VWAP in order summary comes from the LEGACY participant legs; check
    # against canonical matches independently, including descendant fills.
    issues = []
    fill_qty: dict[int, int] = defaultdict(int)
    notionals: dict[int, Decimal] = defaultdict(Decimal)
    for e in executions:
        for oid in (int(e["buy_order_id"]), int(e["sell_order_id"])):
            seen: set[int] = set()
            while oid in by_id and oid not in seen:
                seen.add(oid)
                fill_qty[oid] += int(e["quantity"])
                notionals[oid] += _price(e["price"]) * int(e["quantity"])
                oid = by_id[oid]["parent_id"]
    for r in rows:
        oid = int(r["order_id"])
        q = fill_qty[oid]
        actual_q = int(r["executed_quantity"])
        avg = r.get("executed_price")
        if q != actual_q:
            issues.append(f"order={oid} canonical fills={q}, order fills={actual_q}")
        if q:
            calculated = float(notionals[oid] / q)
            if avg is None or not isclose(float(avg), calculated, rel_tol=1e-10, abs_tol=1e-8):
                issues.append(f"order={oid} VWAP stored={avg} computed={calculated}")
        elif avg is not None:
            issues.append(f"order={oid} has VWAP without fills: {avg}")
    record(
        "order_vwap",
        issues,
        f"{sum(bool(fill_qty[int(r['order_id'])]) for r in rows)} priced orders",
    )

    # 6. Explicit arrivals + executions form a contiguous exchange timeline.
    issues = []
    arrivals = list(getattr(market, "_order_arrivals", []))
    arrival_seq = {}
    timeline = []
    for tick, seq, oid in arrivals:
        if seq in arrival_seq:
            issues.append(f"duplicate arrival event_seq={seq}")
        arrival_seq[seq] = (tick, oid)
        timeline.append((seq, tick, "arrival"))
    for e in executions:
        seq = int(e["event_seq"])
        tick = int(e["time_tick"])
        arrival = e["arrival_seq"]
        timeline.append((seq, tick, "execution"))
        if arrival not in arrival_seq:
            issues.append(f"execution event_seq={seq} missing arrival_seq={arrival}")
        else:
            a_tick, a_oid = arrival_seq[arrival]
            aggressor_oid = (
                e["buy_order_id"] if e["aggressor_side"] == "BUY" else e["sell_order_id"]
            )
            if a_tick != tick or arrival >= seq:
                issues.append(f"execution seq={seq} invalid arrival tick/ordering")
            if a_oid not in by_id or aggressor_oid not in by_id:
                issues.append(f"execution seq={seq} unresolvable aggressor lineage")
            elif by_id[a_oid]["root_order_id"] != by_id[aggressor_oid]["root_order_id"]:
                issues.append(f"execution seq={seq} aggressor != arriving order root")
    sequence = [seq for seq, _, _ in timeline]
    if sorted(sequence) != list(range(1, market._exchange_event_seq + 1)):
        issues.append(
            f"event sequence not complete/unique: observed={len(sequence)}, "
            f"last={market._exchange_event_seq}"
        )
    ticks = [tick for _, tick, _ in sorted(timeline)]
    if ticks != sorted(ticks):
        issues.append("exchange tick order reversed within event_seq timeline")
    record("event_sequence", issues, f"{len(arrivals)} arrivals, {len(executions)} executions")

    # 7. Exact per-tick market candle volume from single-row executions.
    issues = []
    tick_volumes: dict[int, int] = defaultdict(int)
    for e in executions:
        tick_volumes[int(e["time_tick"])] += int(e["quantity"])
    recorded = {int(tick): int(candle["volume"]) for tick, candle in market.traded_prices.items()}
    for tick in sorted(set(tick_volumes) | set(recorded)):
        if tick_volumes[tick] != recorded.get(tick, 0):
            issues.append(
                f"tick={tick} executions={tick_volumes[tick]}, "
                f"market_prices={recorded.get(tick, 0)}"
            )
    record("market_volume", issues, f"total={sum(tick_volumes.values())}")
    return results
