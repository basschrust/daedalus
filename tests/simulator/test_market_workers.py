"""Worker-owned expiry, replacement, split lineage, and failure barriers."""

import csv
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from marketsim.market.execution.audit import ExchangeAudit
from marketsim.market.execution.matching import (
    MarketBatch,
    MatchingBook,
    MatchResult,
    PythonMatchingBackend,
)
from marketsim.market.execution.remote_book import RemoteBook
from marketsim.market.fourheap import Order
from marketsim.market.fourheap.exchange_events import CancelOrder, ModifyOrder
from marketsim.market.price import Price
from marketsim.simulator.market_executor import (
    MarketExecutor,
    MarketReply,
    MarketSeed,
    MarketTask,
    Operation,
)
from marketsim.simulator.simulator import Simulator
from marketsim.utils.phase_timings import PhaseTimings
from marketsim.utils.tick_phases import TickContext, TickController


def scenario(*, root: Path) -> Simulator:
    return Simulator(
        sim_time=4,
        days=1,
        seed=67,
        output_dir=root,
        lob_plot_interval=100,
        markets={
            "A": {"reference_price": 100, "market_type": "continuous"},
            "B": {"reference_price": 100, "market_type": "discrete"},
        },
        agents={
            "passive": {
                "agent_class": "PassiveAgent",
                "number": 2,
                "config": {"initial_cash": {"PLN": 1000000}},
            }
        },
    )


def command_scenario(*, root: Path, workers: int, monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(workers))
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    sim = scenario(root=root)
    ids: dict[tuple[int, str], int] = {}
    snapshots: list = []

    def dispatch(*, controller: TickController, observations, tick: int, public_views) -> None:
        for market in sim.markets.values():
            identity = market.asset_id
            buyer, seller = market.agents
            if tick == 0:
                for name, owner, side, quantity, price, arrival, validity in (
                    ("root", buyer, 1, 10, 100, 0, 3),
                    ("fill", seller, -1, 4, 100, 0, 3),
                    ("expiry", seller, -1, 2, 130, 0, 0),
                    ("future", buyer, 1, 2, 80, 2, 2),
                ):
                    with controller.actor(owner):
                        order_id = sim.agents[owner].next_order_id()
                        ids[identity, name] = order_id
                        market.add_orders(
                            [
                                Order(
                                    asset_id=identity,
                                    agent_id=owner,
                                    order_id=order_id,
                                    day=sim.day,
                                    time=arrival,
                                    order_type=side,
                                    quantity=quantity,
                                    price=Price(price),
                                    valid_until=validity,
                                )
                            ]
                        )
            elif tick == 1:
                assert public_views[identity].order_book.best_ask != Price(130)
                assert market._order_cancellations[ids[identity, "expiry"]][0] == "VALIDITY_EXPIRED"
                with controller.actor(buyer):
                    visible = market.own_open_orders(agent_id=buyer, current_time=tick)
                    assert any(order.awaiting_arrival for order in visible)
                    replacement = sim.agents[buyer].next_order_id()
                    ids[identity, "replacement"] = replacement
                    market.submit_command(
                        ModifyOrder(
                            asset_id=identity,
                            agent_id=buyer,
                            day=sim.day,
                            time=tick,
                            request_id="replace",
                            root_order_id=ids[identity, "root"],
                            replacement_order_id=replacement,
                            new_total_quantity=9,
                            new_price=Price(99),
                        )
                    )
            elif tick == 2:
                with controller.actor(buyer):
                    market.submit_command(
                        CancelOrder(
                            asset_id=identity,
                            agent_id=buyer,
                            day=sim.day,
                            time=tick,
                            request_id="cancel",
                            root_order_id=ids[identity, "replacement"],
                        )
                    )
            elif tick == 3:
                assert market._order_cancellations[ids[identity, "future"]][0] == "VALIDITY_EXPIRED"

    monkeypatch.setattr(sim, "_dispatch_decisions", dispatch)
    try:
        sim.sod(day=0)
        for tick in range(sim.sim_time):
            sim.step()
            snapshots.append(
                {
                    market.asset_id: {
                        "audit": asdict(market._audit),
                        "ordering": market.event_queue.debug_snapshot(),
                        "resting": [
                            vars(order).copy() for order in market.order_book.resting_orders()
                        ],
                        "midprices": dict(market.order_book.midprices),
                        "child_ids": market.child_ids.snapshot(),
                        "bid_ask": market.bid_ask_history.copy(),
                    }
                    for market in sim.markets.values()
                }
            )
        sim.eod(day=0)
        assert all(
            market["audit"]["remainders"] and len(market["audit"]["command_results"]) == 2
            for market in snapshots[-1].values()
        )
        snapshots.append((root / "accounting_reconciliation.csv").read_bytes())
        return snapshots
    finally:
        sim._close_workers()
        sim.repository.connection.close()


def test_expiry_delayed_arrival_partial_fill_and_modify_match_every_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    assert command_scenario(root=tmp_path / "serial", workers=1, monkeypatch=monkeypatch) == (
        command_scenario(root=tmp_path / "parallel", workers=2, monkeypatch=monkeypatch)
    )
    assert not (tmp_path / "serial" / PhaseTimings.MARKET_IPC_FILENAME).exists()
    with (tmp_path / "parallel" / PhaseTimings.MARKET_IPC_FILENAME).open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = {row["stage"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"preparation", "execution"}
    for row in rows.values():
        assert int(row["barriers"]) == 4
        assert int(row["requests"]) == int(row["responses"]) == 8
        assert int(row["market_replies"]) == 8
        assert int(row["request_bytes"]) > 0 and int(row["response_bytes"]) > 0
        assert int(row["upsert_records"]) <= int(row["full_order_records"])
    assert int(rows["execution"]["upsert_records"]) > 0
    assert int(rows["execution"]["removed_ids"]) > 0
    assert int(rows["preparation"]["unchanged_replies"]) > 0


class FailingBackend(PythonMatchingBackend):
    def match(
        self, *, batch: MarketBatch, book: MatchingBook, audit: ExchangeAudit, timings: PhaseTimings
    ) -> MatchResult:
        raise RuntimeError("intentional worker matching failure")


def test_worker_failure_prevents_publication_and_closes_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "2")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    sim = scenario(root=tmp_path)
    try:
        market = next(iter(sim.markets.values()))
        market._matching_backend = FailingBackend()
        sim.sod(day=0)
        with pytest.raises(RuntimeError, match="intentional worker matching failure"):
            sim.step()
        assert sim._session_state == "failed"
        assert sim._market_execution_executor is None
        assert sim.current_time == 0
        assert TickContext.current() is None
        assert all(m._published_mark_clock != (0, 0) for m in sim.markets.values())
        with pytest.raises(RuntimeError, match="ready session"):
            sim.step()
    finally:
        sim._close_workers()
        sim.repository.connection.close()


@pytest.mark.parametrize("value", ["0", "-1", "foo", "1.5"])
def test_worker_count_requires_positive_integer(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", value)
    with pytest.raises(ValueError, match="positive integer"):
        MarketExecutor.configured_workers()


@pytest.mark.parametrize("operation", ["prepare", "match"])
def test_invalid_replica_delta_rejects_whole_market_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: Operation
) -> None:
    monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", "2")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    original = MarketExecutor._request

    def corrupt(
        executor: MarketExecutor,
        *,
        day: int,
        tick: int,
        operation: Operation,
        tasks: dict[int, MarketTask],
        timings: PhaseTimings,
        seeds: dict[int, MarketSeed] | None = None,
    ) -> dict[int, MarketReply]:
        result = original(
            executor,
            day=day,
            tick=tick,
            operation=operation,
            tasks=tasks,
            timings=timings,
            seeds=seeds,
        )
        if operation == bad_operation:
            identity = max(result)
            reply = result[identity]
            result[identity] = replace(
                reply, book=replace(reply.book, order_count=reply.book.order_count + 1)
            )
        return result

    bad_operation = operation
    monkeypatch.setattr(MarketExecutor, "_request", corrupt)
    sim = scenario(root=tmp_path)
    try:
        sim.sod(day=0)
        with pytest.raises(ValueError, match="count"):
            sim.step()
        assert sim._session_state == "failed"
        assert sim._market_execution_executor is None
        assert sim.current_time == 0
        assert all(m._published_mark_clock != (0, 0) for m in sim.markets.values())
        for market in sim.markets.values():
            if operation == "prepare":
                assert not isinstance(market.order_book, RemoteBook)
            else:
                assert isinstance(market.order_book, RemoteBook)
                assert market.order_book._next_phase == "match"
                assert not list(market.order_book.resting_orders())
    finally:
        sim._close_workers()
        sim.repository.connection.close()
