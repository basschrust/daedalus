"""Compact, asset-specific diminishing marginal inventory valuations.

Each asset uses one persistent private offset and a smooth declining curve.
Memory is O(number of traded assets), never O(q_max * number of assets).
"""

from __future__ import annotations

import math

import numpy as np

from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.utils.seed import stream_rng


class PrivateValues:
    def __init__(
        self,
        q_max: int,
        val_var: float = 5e6,
        *,
        rng: np.random.Generator | None = None,
        stream_seed: int | None = None,
    ):
        if q_max <= 0 or not math.isfinite(float(val_var)) or val_var < 0:
            raise ValueError("q_max must be positive and val_var nonnegative and finite")
        self.rng = rng
        # When registered with Simulator, this is a stable agent-specific seed.
        # Each asset's offset is then independent of the order of asset access.
        self.stream_seed = stream_seed
        self.q_max = int(q_max)
        self.sigma = math.sqrt(float(val_var))
        self.width = max(1.0, self.q_max / 4.0)
        # The default key preserves the original two-argument, single-asset API.
        self._offsets: dict[int | None, float] = {}

    def _offset(self, asset_id: int | None) -> float:
        if asset_id not in self._offsets:
            stream_seed = getattr(self, "stream_seed", None)
            if stream_seed is not None:
                self._offsets[asset_id] = float(
                    stream_rng(stream_seed, "private_value_asset", str(asset_id)).normal(
                        0.0, self.sigma / 4.0
                    )
                )
            else:
                # Legacy standalone fixtures; production always supplies a seed.
                self._offsets[asset_id] = float(
                    (self.rng.normal if self.rng is not None else np.random.normal)(
                        0.0, self.sigma / 4.0
                    )
                )
        return self._offsets[asset_id]

    @staticmethod
    def _log_cosh(value: float) -> float:
        x = abs(value)
        return x + math.log1p(math.exp(-2.0 * x)) - math.log(2.0)

    def _total(self, position: float, asset_id: int | None) -> float:
        """Integral of marginal private value from zero to position."""
        return self._offset(asset_id) * position - self.sigma * self.width * self._log_cosh(
            position / self.width
        )

    def value_for_order(
        self,
        position: int,
        order_type: int,
        quantity: int,
        *,
        asset_id: int | None = None,
    ) -> float:
        """Average marginal inventory value across the full proposed order.

        BUY integrates (position, position + quantity); SELL integrates
        (position - quantity, position).  Returns a value in price units.
        """
        if quantity <= 0:
            raise ValueError("Order quantity must be positive")
        if order_type == BUY:
            return (
                self._total(position + quantity, asset_id) - self._total(position, asset_id)
            ) / quantity
        if order_type == SELL:
            return (
                self._total(position, asset_id) - self._total(position - quantity, asset_id)
            ) / quantity
        raise ValueError("Unknown order type")

    def value_for_exchange(
        self,
        position: int,
        order_type: int,
        *,
        asset_id: int | None = None,
    ) -> float:
        """Backward-compatible one-unit marginal private value."""
        return self.value_for_order(position, order_type, 1, asset_id=asset_id)

    def value_at_position(self, position: int, *, asset_id: int | None = None) -> float:
        """Cumulative private inventory utility relative to flat inventory."""
        return self._total(position, asset_id)
