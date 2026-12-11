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

    @staticmethod
    def _canonical_order_key(order: Order) -> tuple:
        """Stable pre-shuffle ordering, independent of concurrent queue append order.

        Stable economic/order attributes precede order_id. Identical orders
        still need a deterministic producer-assigned ID in future parallel runs.
        """
        # Lightweight event stubs used by older queue tests have time/number
        # only; production Order instances supply every economic field.
        valid_until = getattr(order, "valid_until", None)
        parent_id = getattr(order, "parent_id", None)
        return (
            int(getattr(order, "day", 0)),
            int(order.time),
            int(getattr(order, "agent_id", -1)),
            int(getattr(order, "asset_id", -1)),
            int(getattr(order, "order_type", 0)),
            getattr(order, "price", 0),
            int(getattr(order, "quantity", 0)),
            -1 if valid_until is None else int(valid_until),
            -1 if parent_id is None else int(parent_id),
            int(getattr(order, "order_id", getattr(order, "number", 0))),
        )

    def get_activities(self, current_time: int) -> list[Order]:
        activities = self.scheduled_activities.pop(current_time, [])
        activities.sort(key=self._canonical_order_key)
        self.rand.shuffle(activities)
        return activities
