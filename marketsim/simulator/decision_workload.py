"""Generic workload planning for decision workers; no strategy dependencies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True, slots=True)
class DecisionWorkloadSchedule:
    """Process-indexed membership and independent request dispatch priority."""

    shards: tuple[tuple[int, ...], ...]
    loads: tuple[int, ...]
    dispatch_order: tuple[int, ...]


class DecisionWorkloadPlanner:
    """Largest-processing-time-first assignment of indivisible agent tasks.

    All weights are relative positive integers. The planner is independent of
    agent classes, RNGs, markets and process timing APIs.
    """

    DEFAULT_HINT = 10
    # Avoid moving agents on a noisy estimate if the current partition is
    # already within 5% of the candidate's predicted makespan.
    MINIMUM_GAIN_PERCENT = 5

    @staticmethod
    def plan(
        *,
        costs: Mapping[int, int],
        workers: int,
        previous: DecisionWorkloadSchedule | None = None,
    ) -> DecisionWorkloadSchedule:
        if type(workers) is not int or workers < 1:
            raise ValueError("Worker count must be a positive integer")
        if any(type(cost) is not int or cost < 1 for cost in costs.values()):
            raise ValueError("Decision workload estimates must be positive integers")
        count = min(workers, len(costs))
        if not count:
            return DecisionWorkloadSchedule(shards=(), loads=(), dispatch_order=())

        # Assign descending work, using logical ID and worker index for ties.
        # The heap also ensures every available worker receives at least one task.
        heap = [(0, worker_id) for worker_id in range(count)]
        assignments: dict[int, int] = {}
        for agent_id in sorted(costs, key=lambda identity: (-costs[identity], identity)):
            load, worker_id = heappop(heap)
            assignments[agent_id] = worker_id
            heappush(heap, (load + costs[agent_id], worker_id))

        # Intra-shard execution retains authoritative registration order.
        groups: list[list[int]] = [[] for _ in range(count)]
        for agent_id in costs:
            groups[assignments[agent_id]].append(agent_id)
        shards = tuple(tuple(group) for group in groups)
        loads = tuple(sum(costs[identity] for identity in shard) for shard in shards)

        if previous is not None:
            members = [identity for shard in previous.shards for identity in shard]
            if (
                len(previous.shards) != count
                or len(members) != len(costs)
                or set(members) != set(costs)
                or any(not shard for shard in previous.shards)
            ):
                raise ValueError("Previous workload schedule has incompatible membership")
            current_loads = tuple(
                sum(costs[identity] for identity in shard) for shard in previous.shards
            )
            # Reuse the partition if the predicted improvement is small or
            # negative. Dispatch priority can still use the newest estimates.
            if (max(current_loads) - max(loads)) * 100 < (
                max(current_loads) * DecisionWorkloadPlanner.MINIMUM_GAIN_PERCENT
            ):
                shards, loads = previous.shards, current_loads

        # The sender is sequential but the workers are not. Start the most
        # expensive expected computation first, independently of worker index.
        dispatch_order = tuple(sorted(range(count), key=lambda index: (-loads[index], index)))
        return DecisionWorkloadSchedule(shards=shards, loads=loads, dispatch_order=dispatch_order)
