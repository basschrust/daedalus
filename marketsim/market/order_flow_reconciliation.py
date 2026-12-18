"""Read-only structured order-flow reconciliation performed at end of day.

Each check emits typed facts, never measurements encoded in a text message.
The canonical matches, legacy participant legs, order snapshots, live book and
candles are checked independently without changing matching behavior.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from math import isclose
from typing import Any

from marketsim.database.order_flow_check_schema import CHECK_SPECS, columns


def _price(value: Any) -> Decimal:
    return Decimal(str(value))


def _counterparty_key(
    *,
    side: int,
    order_id: int,
    counterparty_id: int | None,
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


def reconcile_order_flow(
    market: Any, *, day: int, order_rows: list[dict] | None = None
) -> dict[str, list[dict]]:
    """Compute seven independent EoD checks; ID check follows DB persistence.

    Facts are grouped by physical check table. The status dashboard is derived
    in SQL, avoiding a second or potentially inconsistent summary table.
    """
    results: dict[str, list[dict]] = {name: [] for name in CHECK_SPECS}
    # The caller can reuse this snapshot for market_orders persistence,
    # avoiding a second traversal of parent chains and matched trade legs.
    rows = order_rows if order_rows is not None else market._build_order_audit_rows()
    by_id = {int(row["order_id"]): row for row in rows}
    order_counts = Counter(int(row["order_id"]) for row in rows)
    executions = list(market._executions)
    legs = list(market.matched_orders)

    def emit(table: str, *, passed: bool, **metrics) -> None:
        row = {"day": day, "asset_id": market.asset_id, "passed": bool(passed), **metrics}
        required = set(columns(table))
        if set(row) != required:
            raise ValueError(f"Invalid reconciliation fields for {table}: {set(row) ^ required}")
        results[table].append(row)

    # 1. Exact two-leg reconciliation using each order's identity, side,
    # counterparty, agent, quantity, tick and execution price.
    expected: Counter[tuple] = Counter()
    actual: Counter[tuple] = Counter()
    invalid_sides = 0
    first_bad_seq = None
    for e in executions:
        b, s, q = int(e["buy_order_id"]), int(e["sell_order_id"]), int(e["quantity"])
        invalid = b == s or q <= 0 or e["aggressor_side"] not in {"BUY", "SELL"}
        for side, oid, cp, agent in (
            (1, b, s, e["buy_agent_id"]),
            (-1, s, b, e["sell_agent_id"]),
        ):
            order = by_id.get(oid)
            if (
                order is None
                or int(order["order_type"]) != side
                or int(order["agent_id"]) != int(agent)
            ):
                invalid = True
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
        if invalid:
            invalid_sides += 1
            if first_bad_seq is None:
                first_bad_seq = int(e["event_seq"])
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
    missing = sum((expected - actual).values())
    extra = sum((actual - expected).values())
    emit(
        "eod_chk_legs",
        passed=not (invalid_sides or missing or extra),
        executions=len(executions),
        expected_legs=2 * len(executions),
        actual_legs=len(legs),
        missing_legs=missing,
        extra_legs=extra,
        invalid_sides=invalid_sides,
        bad_event_seq=first_bad_seq,
    )

    # 2. Compare independently recorded participant and canonical volumes.
    buy_volume = sum(int(leg.volume) for leg in legs if leg.order.order_type == 1)
    sell_volume = sum(int(leg.volume) for leg in legs if leg.order.order_type == -1)
    exec_volume = sum(int(e["quantity"]) for e in executions)
    emit(
        "eod_chk_vol",
        passed=buy_volume == sell_volume == exec_volume,
        buy_vol=buy_volume,
        sell_vol=sell_volume,
        exec_vol=exec_volume,
        buy_diff=buy_volume - exec_volume,
        sell_diff=sell_volume - exec_volume,
        imbalance=buy_volume - sell_volume,
    )

    # 3. Check every original and internally generated remainder. A parent
    # subtotal must include fills from descendants, as in market_orders.
    for oid, row in by_id.items():
        qty, filled = int(row["quantity"]), int(row["executed_quantity"])
        root, parent = int(row["root_order_id"]), row["parent_id"]
        lineage_ok = root in by_id and by_id[root]["parent_id"] is None
        if parent is not None:
            lineage_ok = (
                lineage_ok and parent in by_id and int(by_id[parent]["root_order_id"]) == root
            )
        lineage_ok = lineage_ok and order_counts[oid] == 1
        emit(
            "eod_chk_qty",
            passed=qty > 0 and 0 <= filled <= qty and lineage_ok,
            order_id=oid,
            root_order_id=root,
            parent_id=parent,
            order_qty=qty,
            executed_qty=filled,
            excess_qty=max(0, filled - qty),
            lineage_ok=lineage_ok,
        )

    # 4. Root conservation from four independent sources. Observe live book
    # and future queue rather than inventing the outstanding quantity.
    filled_by_root: dict[int, int] = defaultdict(int)
    for e in executions:
        for oid in (int(e["buy_order_id"]), int(e["sell_order_id"])):
            if oid in by_id:
                filled_by_root[int(by_id[oid]["root_order_id"])] += int(e["quantity"])
    cancelled_by_root: dict[int, int] = defaultdict(int)
    invalid_cancel_by_root: dict[int, int] = defaultdict(int)
    unknown_cancellation = 0
    for oid, cancellation in getattr(market, "_order_cancellations", {}).items():
        if oid not in by_id:
            unknown_cancellation += 1
            continue
        root = int(by_id[oid]["root_order_id"])
        if len(cancellation) < 3 or int(cancellation[2]) <= 0:
            invalid_cancel_by_root[root] += 1
            continue
        cancelled_by_root[root] += int(cancellation[2])
    outstanding_by_root: dict[int, int] = defaultdict(int)
    seen_active: set[int] = set()
    invalid_book_by_root: dict[int, int] = defaultdict(int)
    unknown_outstanding = 0

    def account(order: Any) -> None:
        nonlocal unknown_outstanding
        oid = int(order.order_id)
        if oid not in by_id:
            unknown_outstanding += 1
        elif oid in seen_active:
            invalid_book_by_root[int(by_id[oid]["root_order_id"])] += 1
        seen_active.add(oid)
        if oid in by_id:
            outstanding_by_root[int(by_id[oid]["root_order_id"])] += int(order.quantity)

    for heap in (market.order_book.buy_unmatched, market.order_book.sell_unmatched):
        for order in heap.order_dict.values():
            account(order)
    for scheduled in market.event_queue.scheduled_activities.values():
        for order in scheduled:
            account(order)
    original_orders = [r for r in by_id.values() if r["parent_id"] is None]
    for r in original_orders:
        root = int(r["order_id"])
        submitted = int(r["quantity"])
        filled = filled_by_root[root]
        cancelled = cancelled_by_root[root]
        live = outstanding_by_root[root]
        diff = submitted - filled - cancelled - live
        emit(
            "eod_chk_balance",
            passed=(
                diff == 0
                and not invalid_cancel_by_root[root]
                and not invalid_book_by_root[root]
                and all(v >= 0 for v in (filled, cancelled, live))
            ),
            root_order_id=root,
            submitted_qty=submitted,
            executed_qty=filled,
            cancelled_qty=cancelled,
            outstanding_qty=live,
            difference=diff,
            invalid_cancel_events=invalid_cancel_by_root[root],
            invalid_book_orders=invalid_book_by_root[root],
        )
    if unknown_cancellation or unknown_outstanding:
        # Orphan cancellations/book orders must never disappear into a PASS.
        # -1 is a sentinel root ID for events with no resolvable root.
        emit(
            "eod_chk_balance",
            passed=False,
            root_order_id=-1,
            submitted_qty=0,
            executed_qty=0,
            cancelled_qty=0,
            outstanding_qty=0,
            difference=0,
            invalid_cancel_events=unknown_cancellation,
            invalid_book_orders=unknown_outstanding,
        )

    # 5. Derive canonical VWAP independently of stored order-level VWAP.
    fill_qty: dict[int, int] = defaultdict(int)
    notionals: dict[int, Decimal] = defaultdict(Decimal)
    for e in executions:
        for order_id in (int(e["buy_order_id"]), int(e["sell_order_id"])):
            seen: set[int] = set()
            while order_id in by_id and order_id not in seen:
                seen.add(order_id)
                q = int(e["quantity"])
                fill_qty[order_id] += q
                notionals[order_id] += _price(e["price"]) * q
                order_id = by_id[order_id]["parent_id"]
    for oid, row in by_id.items():
        q = fill_qty[oid]
        recorded = row.get("executed_price")
        stored = float(recorded) if recorded is not None else None
        calc = float(notionals[oid] / q) if q else None
        diff = stored - calc if stored is not None and calc is not None else None
        ok_price = (
            stored is None and calc is None
            if q == 0
            else stored is not None and isclose(stored, calc, rel_tol=1e-10, abs_tol=1e-8)
        )
        emit(
            "eod_chk_vwap",
            passed=q == int(row["executed_quantity"]) and ok_price,
            order_id=oid,
            root_order_id=int(row["root_order_id"]),
            executed_qty=q,
            stored_vwap=stored,
            calc_vwap=calc,
            price_diff=diff,
            abs_diff=abs(diff) if diff is not None else None,
        )

    # 6. The exchange timeline includes every processed command (even a
    # rejection/no-op), order arrival and execution. Legacy direct withdrawals
    # and validity expiry retain their existing audit semantics.
    arrivals = list(getattr(market, "_order_arrivals", []))
    arrival_seq: dict[int, tuple[int, int]] = {}
    timeline: list[tuple[int, int]] = []
    duplicates = 0
    bad_arrivals = 0
    for tick, seq, oid in arrivals:
        if seq in arrival_seq:
            duplicates += 1
        arrival_seq[seq] = (tick, oid)
        timeline.append((seq, tick))
    for e in executions:
        seq, tick, arrival = int(e["event_seq"]), int(e["time_tick"]), e["arrival_seq"]
        timeline.append((seq, tick))
        if arrival not in arrival_seq:
            bad_arrivals += 1
            continue
        arrived_tick, arrived_oid = arrival_seq[arrival]
        aggressor = e["buy_order_id"] if e["aggressor_side"] == "BUY" else e["sell_order_id"]
        if (
            arrived_tick != tick
            or arrival >= seq
            or arrived_oid not in by_id
            or aggressor not in by_id
        ):
            bad_arrivals += 1
        elif by_id[arrived_oid]["root_order_id"] != by_id[aggressor]["root_order_id"]:
            bad_arrivals += 1
    for result in getattr(market, "_exchange_command_results", ()):
        command = result.command
        if (
            type(result.event_seq) is not int
            or command.day != day
            or command.asset_id != market.asset_id
            or result.status not in {"APPLIED", "REJECTED", "NO_OP"}
        ):
            bad_arrivals += 1
            continue
        timeline.append((result.event_seq, command.time))
    sequences = [seq for seq, _ in timeline]
    duplicate_total = sum(n - 1 for n in Counter(sequences).values() if n > 1)
    expected_last = int(market._exchange_event_seq)
    valid_sequences = {seq for seq in sequences if 1 <= seq <= expected_last}
    missing_count = max(0, expected_last - len(valid_sequences))
    invalid_seq = len(sequences) - sum(1 <= seq <= expected_last for seq in sequences)
    sorted_ticks = [tick for _, tick in sorted(timeline)]
    time_reversals = sum(a > b for a, b in zip(sorted_ticks, sorted_ticks[1:]))
    emit(
        "eod_chk_seq",
        passed=not (
            duplicates
            or duplicate_total
            or missing_count
            or invalid_seq
            or bad_arrivals
            or time_reversals
            or len(timeline) != expected_last
        ),
        arrivals=len(arrivals),
        executions=len(executions),
        events=len(timeline),
        last_seq=expected_last,
        missing_seq=missing_count + invalid_seq,
        duplicate_seq=duplicate_total,
        bad_arrivals=bad_arrivals,
        time_reversals=time_reversals,
        out_of_range_seq=invalid_seq,
    )

    # 7. Exact per-tick candle volume equals one canonical traded quantity.
    by_tick: dict[int, int] = defaultdict(int)
    counts: dict[int, int] = defaultdict(int)
    for e in executions:
        tick = int(e["time_tick"])
        by_tick[tick] += int(e["quantity"])
        counts[tick] += 1
    candle_volume = {
        int(tick): int(candle["volume"]) for tick, candle in market.traded_prices.items()
    }
    for tick in sorted(set(by_tick) | set(candle_volume)):
        executed, candle = by_tick[tick], candle_volume.get(tick, 0)
        emit(
            "eod_chk_ticks",
            passed=executed == candle,
            time_tick=tick,
            execution_count=counts[tick],
            exec_vol=executed,
            candle_vol=candle,
            difference=executed - candle,
        )
    return results


def summarize_failures(checks: dict[str, list[dict]]) -> list[str]:
    """Compact errors suitable for the existing fail-fast EoD exception."""
    failures = []
    for table, rows in checks.items():
        failed = [row for row in rows if not row["passed"]]
        if failed:
            samples = []
            for row in failed[:3]:
                identifier = next(
                    (
                        f"{key}={row[key]}"
                        for key in ("order_id", "root_order_id", "time_tick", "bad_event_seq")
                        if row.get(key) is not None
                    ),
                    "asset/day summary",
                )
                samples.append(identifier)
            failures.append(
                f"{table}: {len(failed)} failed of {len(rows)} (examples: {', '.join(samples)})"
            )
    return failures
