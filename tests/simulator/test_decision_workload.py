"""Workload planning without process timing, platform or strategy dependencies."""

import pytest

from marketsim.simulator.decision_workload import (
    DecisionWorkloadPlanner,
    DecisionWorkloadSchedule,
)


@pytest.mark.parametrize("workers", [1, 2, 3, 4, 5, 7, 17, 100])
def test_arbitrary_worker_counts_and_indivisible_costs(workers: int) -> None:
    costs = {identity: (identity % 4 + 1) ** 3 for identity in range(17)}
    schedule = DecisionWorkloadPlanner.plan(costs=costs, workers=workers)
    assert len(schedule.shards) == min(workers, len(costs))
    assert all(schedule.shards)
    assert sorted(identity for shard in schedule.shards for identity in shard) == list(costs)
    assert sum(schedule.loads) == sum(costs.values())
    assert schedule.loads == tuple(
        sum(costs[identity] for identity in shard) for shard in schedule.shards
    )
    assert schedule.dispatch_order == tuple(
        sorted(range(len(schedule.shards)), key=lambda index: (-schedule.loads[index], index))
    )
    # Deterministic for the same estimates, independent of any random stream.
    assert schedule == DecisionWorkloadPlanner.plan(costs=costs, workers=workers)


def test_empty_and_single_actor() -> None:
    assert DecisionWorkloadPlanner.plan(costs={}, workers=4) == DecisionWorkloadSchedule(
        shards=(), loads=(), dispatch_order=()
    )
    assert DecisionWorkloadPlanner.plan(costs={5: 9}, workers=4) == DecisionWorkloadSchedule(
        shards=((5,),), loads=(9,), dispatch_order=(0,)
    )


def test_ties_and_registration_order() -> None:
    schedule = DecisionWorkloadPlanner.plan(costs={5: 2, 2: 2, 4: 2, 1: 2}, workers=2)
    assert schedule.shards == ((4, 1), (5, 2))
    assert schedule.loads == (4, 4)
    assert schedule.dispatch_order == (0, 1)


def test_skewed_strategy_mix_reduces_largest_shard() -> None:
    # The expensive agents would all land on one round-robin worker.
    costs = {identity: 100 if identity % 4 == 0 else 1 for identity in range(16)}
    schedule = DecisionWorkloadPlanner.plan(costs=costs, workers=4)
    assert schedule.loads == (103, 103, 103, 103)
    assert all(sum(costs[identity] == 100 for identity in shard) == 1 for shard in schedule.shards)


def test_largest_estimated_work_dispatched_first() -> None:
    # Reuse an existing balanced-enough assignment even when the last process
    # now has the longest expected computation.
    previous = DecisionWorkloadSchedule(shards=((1,), (2,)), loads=(1, 1), dispatch_order=(0, 1))
    schedule = DecisionWorkloadPlanner.plan(costs={1: 50, 2: 51}, workers=2, previous=previous)
    assert schedule.shards == previous.shards
    assert schedule.loads == (50, 51)
    assert schedule.dispatch_order == (1, 0)


def test_adapts_to_previously_unknown_per_agent_costs() -> None:
    costs = dict.fromkeys(range(8), DecisionWorkloadPlanner.DEFAULT_HINT)
    previous = DecisionWorkloadPlanner.plan(costs=costs, workers=3)
    first, second = previous.shards[0][:2]
    measured = {identity: 1000 if identity in (first, second) else 1 for identity in costs}
    schedule = DecisionWorkloadPlanner.plan(costs=measured, workers=3, previous=previous)
    assert schedule.shards != previous.shards
    assert max(schedule.loads) == 1000
    assert max(schedule.loads) < sum(measured[identity] for identity in previous.shards[0])


def test_small_predicted_gain_does_not_move_actors() -> None:
    previous = DecisionWorkloadSchedule(
        shards=((1, 2), (3, 4)), loads=(100, 100), dispatch_order=(0, 1)
    )
    schedule = DecisionWorkloadPlanner.plan(
        costs={1: 51, 2: 51, 3: 50, 4: 50}, workers=2, previous=previous
    )
    assert schedule.shards == previous.shards
    assert schedule.loads == (102, 100)


@pytest.mark.parametrize("workers", [0, -1, True, 2.5])
def test_invalid_worker_count(workers: int) -> None:
    with pytest.raises(ValueError, match="Worker count"):
        DecisionWorkloadPlanner.plan(costs={1: 1}, workers=workers)


@pytest.mark.parametrize("cost", [0, -1, True, 1.5])
def test_invalid_cost(cost: int) -> None:
    with pytest.raises(ValueError, match="estimates"):
        DecisionWorkloadPlanner.plan(costs={1: cost}, workers=2)


def test_incompatible_previous_membership() -> None:
    previous = DecisionWorkloadPlanner.plan(costs={1: 1, 2: 2}, workers=2)
    with pytest.raises(ValueError, match="incompatible membership"):
        DecisionWorkloadPlanner.plan(costs={1: 1, 3: 2}, workers=2, previous=previous)
