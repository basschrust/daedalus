"""Venue-aware, strictly positive, price-grid-valid maker quote ladders."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from marketsim.market.price import Price, tick_for_price


def quote_ladder_prices(
    *,
    center: Decimal,
    side: int,
    levels: int,
    spacing: Decimal,
    schedule: tuple[tuple[Decimal, Decimal | None, Decimal], ...] | None = None,
) -> list[Price]:
    """Quote progressively farther from center on the effective tick grid.

    Positive side means a BUY (bid); negative side means a SELL (ask).
    Venue schedules are optional for markets without assigned price rules.
    Existing Price precision is respected; unrepresentable grids are skipped.
    """
    if side not in (-1, 1):
        raise ValueError("side must be BUY (+1) or SELL (-1)")
    center, spacing = Decimal(str(center)), Decimal(str(spacing))
    if not center.is_finite() or not spacing.is_finite() or spacing <= 0:
        raise ValueError("center and spacing must be finite; spacing must be positive")
    if levels < 0:
        raise ValueError("levels must be nonnegative")
    if schedule is None:
        schedule = ((Decimal("0"), None, Price.TICK_SIZE),)
    if not schedule:
        raise ValueError("tick schedule must not be empty")

    direction = Decimal(-1 if side == 1 else 1)
    rounding = ROUND_FLOOR if side == 1 else ROUND_CEILING
    result: list[Price] = []
    for k in range(levels):
        raw = center + direction * spacing * (k + 1)
        if result:
            # Never collapse neighboring ladder levels onto the same tick.
            previous = Decimal(result[-1])
            previous_tick = tick_for_price(price=previous, schedule=schedule)
            raw = (min if side == 1 else max)(raw, previous + direction * previous_tick)
        if raw <= 0 and side == 1:
            break
        # A proposed price may cross a tick-band boundary while snapping.
        for _ in range(64):
            if raw <= 0:
                break
            tick = tick_for_price(price=raw, schedule=schedule)
            if tick <= 0:
                raise ValueError("tick sizes must be positive")
            snapped = (raw / tick).to_integral_value(rounding=rounding) * tick
            if snapped <= 0:
                break
            try:
                effective_tick = tick_for_price(price=snapped, schedule=schedule)
            except ValueError:
                break
            if snapped % effective_tick:
                raw = snapped + direction * effective_tick
                continue
            # Price currently has fixed cent precision. Never emit a rounded
            # value that is invalid on the effective venue tick grid.
            price = Price(snapped)
            if Decimal(price) != snapped:
                raw = snapped + direction * max(effective_tick, Price.TICK_SIZE)
                continue
            if result and (price >= result[-1] if side == 1 else price <= result[-1]):
                raw = snapped + direction * effective_tick
                continue
            result.append(price)
            break
        else:
            raise ValueError("Unable to resolve a valid tick-grid quote")
    return result
