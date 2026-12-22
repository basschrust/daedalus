"""100 -> 101 actor order/command priority invariance in real market workers."""

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import pytest

from marketsim.market.fourheap import Order
from marketsim.market.fourheap.event_queue import EventQueue, QueueOrdering, SealedArrivals
from marketsim.market.fourheap.exchange_events import CancelAllOrders
from marketsim.market.market_data import MarketView
from marketsim.market.market_data.observation_service import ObservationService
from marketsim.market.price import Price
from marketsim.simulator.simulator import Simulator
from marketsim.utils.distributed_ids import order_owner
from marketsim.utils.tick_phases import TickController


class ScriptedArrivalScenario:
    """Real managed exchanges; scripted offers keep common event IDs fixed."""

    def __init__(
        self, *, root: Path, extra: Literal["none", "passive", "active"], reverse: bool
    ) -> None:
        self.extra = extra
        self.reverse = reverse
        self.root = root
        group = {
            "agent_class": "PassiveAgent",
            "number": 100,
            "config": {"initial_cash": {"PLN": 1000000}},
        }
        groups = {"base": group}
        if extra != "none":
            groups["extra"] = {**group, "number": 1}
        self.sim = Simulator(
            sim_time=2,
            days=1,
            seed=67,
            output_dir=root,
            lob_plot_interval=100,
            markets={
                "A": {"reference_price": 100, "market_type": "continuous"},
                "B": {"reference_price": 100, "market_type": "discrete"},
                "C": {"reference_price": 100, "market_type": "continuous"},
            },
            agents=groups,
        )
        assert tuple(self.sim.agents) == tuple(range(100 + (extra != "none")))

    def dispatch(
        self,
        *,
        controller: TickController,
        observations: ObservationService,
        tick: int,
        public_views: Mapping[int, MarketView],
    ) -> None:
        for market in self.sim.markets.values():
            participants = tuple(market.agents)
            if self.reverse:
                participants = participants[::-1]
            for agent_id in participants:
                if agent_id == 100 and self.extra != "active":
                    continue
                with controller.actor(agent_id):
                    market.add_orders(
                        [
                            Order(
                                asset_id=market.asset_id,
                                agent_id=agent_id,
                                order_id=self.sim.agents[agent_id].next_order_id(),
                                day=self.sim.day,
                                time=tick,
                                order_type=1 if agent_id % 2 == 0 else -1,
                                quantity=1 + agent_id % 3,
                                price=Price(100),
                                valid_until=tick + 1,
                            )
                        ]
                    )
                    market.submit_command(
                        CancelAllOrders(
                            asset_id=market.asset_id,
                            agent_id=agent_id,
                            day=self.sim.day,
                            time=tick,
                            request_id="withdraw-old",
                            resting_before_tick=tick,
                        )
                    )

    @staticmethod
    def reject_coordinator_sort(*, arrivals: SealedArrivals) -> tuple[list, QueueOrdering]:
        raise AssertionError(f"Coordinator unexpectedly sorted market {arrivals.asset_id}")

    def run(self, *, workers: int, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
        monkeypatch.setattr(self.sim, "_dispatch_decisions", self.dispatch)
        snapshots = []
        try:
            self.sim.sod(day=0)
            with monkeypatch.context() as local:
                if workers > 1:
                    # Spawn does not inherit this patch. Successful execution
                    # proves the production coordinator never sorts a traded batch.
                    local.setattr(
                        EventQueue, "order_sealed", staticmethod(self.reject_coordinator_sort)
                    )
                for _ in range(self.sim.sim_time):
                    self.sim.step()
                    snapshots.append(
                        {
                            market.asset_id: {
                                "ordering": market.event_queue.debug_snapshot(),
                                "audit": asdict(market._audit),
                                "resting": [
                                    vars(order).copy()
                                    for order in market.order_book.resting_orders()
                                ],
                                "midprices": dict(market.order_book.midprices),
                                "child_ids": market.child_ids.snapshot(),
                                "prices": dict(market.traded_prices),
                            }
                            for market in self.sim.markets.values()
                        }
                    )
            self.sim.eod(day=0)
            assert all(m["audit"]["executions"] for m in snapshots[-1].values())
            if workers > 1:
                rows = {r["stage"]: r for r in self.sim._phase_timings.rows()}
                assert rows["execution.market_worker.ordering"]["calls"] == 6
                assert rows["execution.market_worker.ordering_receipts"]["calls"] == 2
            return snapshots
        finally:
            self.sim._close_workers()
            self.sim.close_loggers()
            self.sim.repository.connection.close()


def test_100_to_101_agents_keep_common_priorities_across_worker_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", "1")
    monkeypatch.setenv("DAEDALUS_PROFILE_PHASES", "true")
    monkeypatch.setenv("RECONCILE_ACCOUNTING", "true")
    outcomes = {}
    for name, workers, extra, reverse in (
        ("serial", 1, "none", False),
        ("parallel", 3, "none", True),
        ("passive", 2, "passive", True),
        ("active", 3, "active", True),
    ):
        monkeypatch.setenv("DAEDALUS_MARKET_WORKERS", str(workers))
        scenario = ScriptedArrivalScenario(root=tmp_path / name, extra=extra, reverse=reverse)
        outcomes[name] = scenario.run(workers=workers, monkeypatch=monkeypatch)

    # Reversed decision insertion order affects submitted_orders list ordering
    # (the private audit of acceptance), not the sealed matching order. Sort
    # only those submission snapshots for comparison; preserve execution,
    # arrival and command sequences, remainders, and the complete book.
    def comparable(*, snapshots: list[dict]) -> list[dict]:
        for tick in snapshots:
            for market in tick.values():
                market["audit"]["submitted_orders"].sort(key=lambda row: row["order_id"])
        return snapshots

    assert comparable(snapshots=outcomes["serial"]) == comparable(snapshots=outcomes["parallel"])
    assert comparable(snapshots=outcomes["serial"]) == comparable(snapshots=outcomes["passive"])

    # An active added agent changes aggregate order flow, not the relative
    # priority of the same original 100 agents' instructions. Compare mixed
    # commands and orders, not absolute seq_num (which must shift).
    for baseline_tick, active_tick in zip(outcomes["serial"], outcomes["active"], strict=True):
        for identity, baseline in baseline_tick.items():
            expected = baseline["ordering"]
            actual = active_tick[identity]["ordering"]
            assert actual["seed"] == expected["seed"]
            assert len(actual["shuffled_ids"]) == 101
            assert len(expected["shuffled_ids"]) == 100
            original_events = tuple(
                (kind, event_identity)
                for kind, event_identity in actual["shuffled_events"]
                if (order_owner(event_identity) if kind == "Order" else event_identity[0]) < 100
            )
            assert original_events == expected["shuffled_events"]
            assert (
                tuple(
                    order_id for order_id in actual["shuffled_ids"] if order_owner(order_id) < 100
                )
                == expected["shuffled_ids"]
            )
            assert (
                tuple(
                    order_id for order_id in actual["canonical_ids"] if order_owner(order_id) < 100
                )
                == expected["canonical_ids"]
            )
