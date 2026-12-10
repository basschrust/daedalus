"""Order-arrival scheduling with isolated, reproducible queue randomization.

Production queues are assigned a scenario/market/day seed by Simulator.sod()
after Security.sod() creates them, before order processing starts. An unseeded
standalone queue uses a deterministic placeholder rather than global RNG state
or OS entropy; pass rand_seed explicitly for distinct standalone streams.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from marketsim.market.fourheap.order import Order


class EventQueue:
    def __init__(self, rand_seed: int | None = None):
        # Never consume or depend on the process-global random generator.
        # Simulator.sod() supplies the derived market/day seed before trading.
        self.rand = random.Random(0 if rand_seed is None else rand_seed)
        self.scheduled_activities = defaultdict(list)

    def schedule_activity(self, order: Order):
        t = order.time
        self.scheduled_activities[t].append(order)

    def step(self) -> List[Order]:
        raise

    def get_activities(self, current_time: int) -> list[Order]:
        activities = self.scheduled_activities.pop(current_time, [])
        self.rand.shuffle(activities)
        return activities
