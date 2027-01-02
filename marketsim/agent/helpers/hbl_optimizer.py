"""HBL piecewise-linear belief interpolation and expected-surplus optimization.

The strategy's original interpolation anchors and 40-point survey are retained.
This helper accepts values only, never a market or participant object.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from marketsim.agent.helpers.hbl_belief import HistoricalBelief
from marketsim.market.fourheap.constants import BUY, SELL
from marketsim.market.market_data.order_flow_view import HBLBeliefView, OrderFlowView
from marketsim.market.price import Price


class HBLPriceOptimizer:
    def __init__(
        self,
        *,
        buy_upper_mid_shade: float,
        buy_half_shade: float,
        sell_upper_mid_shade: float,
        sell_half_shade: float,
    ) -> None:
        self.buy_upper_mid_shade = buy_upper_mid_shade
        self.buy_half_shade = buy_half_shade
        self.sell_upper_mid_shade = sell_upper_mid_shade
        self.sell_half_shade = sell_half_shade

    def optimize(
        self,
        *,
        side: int,
        flow: OrderFlowView | HBLBeliefView,
        estimate: Price,
        private_value: float,
        best_buy: float,
        best_ask: float,
        grace_period: float,
        belief: HistoricalBelief | None = None,
    ) -> tuple[Price | float, float] | None:
        if not (math.isfinite(best_buy) and math.isfinite(best_ask) and 0 < best_buy <= best_ask):
            return None
        # The managed path supplies a prevalidated, shared two-sided index.
        # Standalone/manual observations retain the original one-sided path.
        if isinstance(flow, HBLBeliefView):
            if belief is not None:
                raise ValueError("HBL optimization cannot override published evidence")
            belief = flow.belief
            if belief is None:
                return None
        elif belief is None:
            if not flow.has_both_sides:
                return None
            belief = HistoricalBelief(
                flow, grace_period=grace_period, side=BUY if side == BUY else SELL
            )
        private_value = float(private_value)
        valuation = float(estimate) + private_value
        if not math.isfinite(valuation):
            return None
        segments: list[tuple[float, float, float, float]] = []

        def interpolate(bound1, bound2, left_belief, right_belief):
            lower, upper = float(bound1), float(bound2)
            if upper >= lower:
                segments.append((lower, upper, float(left_belief), float(right_belief)))

        def expected_surplus_max():
            if not segments:
                return None

            def objective(value):
                price = float(value.item()) if isinstance(value, np.ndarray) else float(value)
                for lower, upper, left, right in segments:
                    if lower <= price <= upper:
                        # Preserve the old interpolation epsilon at the upper knot.
                        probability = left + (right - left) * (price - lower) / (
                            upper - lower + 0.001
                        )
                        return -side * (valuation - price) * probability
                return math.inf

            lb = min(segment[0] for segment in segments)
            ub = max(segment[1] for segment in segments)
            points = np.linspace(lb, ub, 40)
            losses = np.asarray([objective(point) for point in points])
            valid = np.isfinite(losses)
            if not valid.any():
                return None
            points, losses = points[valid], losses[valid]
            index = int(np.argmin(losses))
            initial, loss = float(points[index]), float(losses[index])
            if ub == lb:
                return initial, -loss
            optimum = minimize(objective, [initial], bounds=[(lb, ub)])
            # Degenerate or disconnected interpolation domains need not crash a
            # simulation. Keep the best finite survey point on solver failure.
            if not optimum.success or not math.isfinite(float(optimum.fun)):
                return initial, -loss
            return float(optimum.x.item()), -float(optimum.fun)

        if side == BUY:
            best_buy_belief = belief.probability(best_buy, BUY)
            best_ask_belief = 1

            _, highest = belief.order_price_bounds(BUY)
            buy_high = float(highest)
            buy_high_belief = belief.probability(buy_high, BUY)
            buy_low, buy_low_belief = belief.worst_order(BUY)

            if buy_high >= best_ask:
                buy_high = best_ask
                buy_high_belief = best_ask_belief
                buy_low = min(buy_high, buy_low)
                buy_low_belief = min(buy_high_belief, buy_low_belief)

            # Best ask > buy high >= best_buy
            buy_low = float(buy_low)
            if buy_high >= best_buy:
                # interpolate between best ask and buy high
                if best_ask != buy_high:
                    interpolate(buy_high, best_ask, buy_high_belief, 1)
                if best_buy >= buy_low:
                    buy_mid = buy_low + self.buy_upper_mid_shade * abs(best_buy - buy_low)
                    buy_mid_belief = belief.probability(buy_mid, BUY)
                    buy_half = buy_low + self.buy_half_shade * abs(best_buy - buy_low)
                    buy_half_belief = belief.probability(buy_half, BUY)
                    if best_buy != buy_high:
                        # interpolate between best buy and buy_high
                        interpolate(best_buy, buy_high, best_buy_belief, buy_high_belief)
                    if best_buy != buy_mid:
                        # interpolate between best buy and buy_mid
                        interpolate(buy_low, buy_half, buy_low_belief, buy_half_belief)
                        interpolate(buy_half, buy_mid, buy_half_belief, buy_mid_belief)
                        interpolate(buy_mid, best_buy, buy_mid_belief, best_buy_belief)
                    if buy_low_belief > 0:
                        # interpolate between buy_low and 0
                        lower_bound = max(buy_low - 2 * (buy_high - buy_low) - 1, 0)
                        interpolate(lower_bound, buy_low, 0, buy_low_belief)
                elif best_buy < buy_low:
                    # interpolate between buy_high and buy_low
                    if buy_high != buy_low:
                        interpolate(buy_low, buy_high, buy_low_belief, buy_high_belief)
                    # interpolate buy_low and best_buy
                    if buy_low != best_buy:
                        interpolate(best_buy, buy_low, best_buy_belief, buy_low_belief)
                    # interpolate best_buy and 0?
                    if best_buy_belief > 0:
                        lower_bound = max(best_buy - 2 * (buy_high - best_buy) - 1, 0)
                        buy_mid = lower_bound + self.buy_upper_mid_shade * abs(
                            best_buy - lower_bound
                        )
                        buy_mid_belief = belief.probability(buy_mid, BUY)
                        buy_half = lower_bound + self.buy_half_shade * abs(best_buy - lower_bound)
                        buy_half_belief = belief.probability(buy_half, BUY)
                        interpolate(buy_mid, best_buy, buy_mid_belief, best_buy_belief)
                        interpolate(buy_half, buy_mid, buy_half_belief, buy_mid_belief)
                        interpolate(lower_bound, buy_half, 0, buy_half_belief)

            elif buy_high < best_buy:
                buy_mid = buy_high + self.buy_upper_mid_shade * abs(best_buy - buy_high)
                buy_mid_belief = belief.probability(buy_mid, BUY)
                buy_half = buy_high + self.buy_half_shade * abs(best_buy - buy_high)
                buy_half_belief = belief.probability(buy_half, BUY)
                # interpolate between best_ask and best_buy
                if best_ask != best_buy:
                    interpolate(best_buy, best_ask, best_buy_belief, best_ask_belief)
                # interpolate between best_buy and buy_high
                if best_buy != buy_high:
                    interpolate(buy_high, buy_half, buy_high_belief, buy_half_belief)
                    interpolate(buy_half, buy_mid, buy_half_belief, buy_mid_belief)
                    interpolate(buy_mid, best_buy, buy_mid_belief, best_buy_belief)

                # interpolate between buy_high and buy_low
                if buy_high != buy_low:
                    interpolate(buy_low, buy_high, buy_low_belief, buy_high_belief)

                # interpolate buy_low and 0
                if buy_low_belief > 0:
                    lower_bound = max(buy_low - 2 * (buy_high - buy_low) - 1, 0)
                    interpolate(lower_bound, buy_low, 0, buy_low_belief)

            optimal_price = expected_surplus_max()

            if optimal_price is None:
                return None

            # For edge case: If a lot of orders have expected surplus of 0 (meaning belief of 0),
            # at least submit order that doesn't lose agent money in the edge case
            # that the order submits even if it has belief of 0.
            if optimal_price[0] > float(estimate) + float(private_value):
                return estimate + Price(private_value), -1

            return optimal_price[0], optimal_price[1]

        else:
            best_buy_belief = 1
            best_ask_belief = belief.probability(Price(best_ask), SELL)
            sell_high, sell_high_belief = belief.worst_order(SELL)
            sell_high = float(sell_high)
            lowest, _ = belief.order_price_bounds(SELL)
            sell_low = float(lowest)
            sell_low_belief = belief.probability(sell_low, SELL)

            if best_buy > sell_low:
                sell_low = float(best_buy)
                sell_low_belief = 1
                sell_high = float(max(sell_high, sell_low))
                sell_high_belief = min(sell_high_belief, sell_low_belief)

            if sell_low <= best_ask:
                # interpolate best buy to sell_low
                if sell_low != best_buy:
                    interpolate(best_buy, sell_low, best_buy_belief, sell_low_belief)
                if best_ask <= sell_high:
                    if sell_low != best_ask:
                        sell_mid = float(sell_low) + self.sell_upper_mid_shade * abs(
                            float(best_ask) - float(sell_low)
                        )
                        sell_mid_belief = belief.probability(sell_mid, SELL)
                        sell_half = float(sell_low) + self.sell_half_shade * abs(
                            float(best_ask) - float(sell_low)
                        )
                        sell_half_belief = belief.probability(sell_half, SELL)
                        # interpolate sell_low to sell_mid
                        if sell_low != sell_half:
                            interpolate(sell_low, sell_half, sell_low_belief, sell_half_belief)
                        # interpolate sell_half to sell_mid
                        if sell_half != sell_mid:
                            interpolate(sell_half, sell_mid, sell_half_belief, sell_mid_belief)
                        # interpolate sell_mid to best_ask
                        if sell_mid != best_ask:
                            interpolate(sell_mid, best_ask, sell_mid_belief, best_ask_belief)
                    if best_ask != sell_high:
                        # interpolate best_ask to sell_high
                        interpolate(best_ask, sell_high, best_ask_belief, sell_high_belief)

                    # Extrapolate to an upper price with zero belief.
                    if sell_high_belief > 0:
                        upper_bound = (
                            float(sell_high) + 2 * (float(sell_high) - float(best_buy)) + 1
                        )
                        interpolate(sell_high, upper_bound, sell_high_belief, 0)

                elif best_ask > sell_high:
                    if sell_low != sell_high:
                        # interpolate low sell to high sell
                        interpolate(sell_low, sell_high, sell_low_belief, sell_high_belief)

                    if sell_high != best_ask:
                        sell_mid = float(sell_high) + self.sell_upper_mid_shade * abs(
                            float(best_ask) - float(sell_high)
                        )
                        sell_mid_belief = belief.probability(sell_mid, SELL)
                        sell_half = float(sell_high) + self.sell_half_shade * abs(
                            float(best_ask) - float(sell_high)
                        )
                        sell_half_belief = belief.probability(sell_half, SELL)
                        # interpolate sell_high to sell_mid
                        if sell_high != sell_half:
                            interpolate(sell_high, sell_half, sell_high_belief, sell_half_belief)
                        if sell_half != sell_mid:
                            interpolate(sell_half, sell_mid, sell_half_belief, sell_mid_belief)
                        # interpolate sell_high to best ask
                        if sell_mid != best_ask:
                            interpolate(sell_mid, best_ask, sell_mid_belief, best_ask_belief)

                    # interpolate sell_high to sell_high + 2*spread
                    if best_ask_belief > 0:
                        upper_bound = best_ask + 2 * (best_ask - best_buy) + 1
                        interpolate(best_ask, upper_bound, best_ask_belief, 0)

            elif sell_low > best_ask:
                if best_buy != best_ask:
                    sell_mid = best_buy + self.sell_upper_mid_shade * abs(best_ask - best_buy)
                    sell_mid_belief = belief.probability(sell_mid, SELL)
                    sell_half = best_buy + self.sell_half_shade * abs(best_ask - best_buy)
                    sell_half_belief = belief.probability(sell_half, SELL)
                    # interpolate best_buy to best_ask
                    interpolate(best_buy, sell_half, best_buy_belief, sell_half_belief)
                    interpolate(sell_half, sell_mid, sell_half_belief, sell_mid_belief)
                    # interpolate sell_mid to best_ask
                    interpolate(sell_mid, best_ask, sell_low_belief, best_ask_belief)
                if best_ask != sell_low:
                    # interpolate best_ask to sell_low
                    interpolate(best_ask, sell_low, best_ask_belief, sell_low_belief)

                if sell_low != sell_high:
                    # interpolate sell_low to sell_high
                    interpolate(sell_low, sell_high, sell_low_belief, sell_high_belief)

                # interpolate sell_high to sell_high + 2*spread
                if sell_high_belief > 0:
                    upper_bound = sell_high + 2 * (sell_high - best_buy) + 1
                    interpolate(sell_high, upper_bound, sell_high_belief, 0)

            optimal_price = expected_surplus_max()

            if optimal_price is None:
                return None

            if optimal_price[0] < float(estimate) + float(private_value):
                return estimate + Price(private_value), 0

            return optimal_price[0], optimal_price[1]
