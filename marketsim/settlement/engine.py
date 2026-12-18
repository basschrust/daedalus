"""Sequential, deterministic settlement of immutable exchange instructions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from marketsim.settlement.execution import SettlementBatch
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.portfolio.account import Portfolio


class SettlementEngine:
    """One transient engine per tick, operating only on authoritative portfolios.

    No market, order book, EventQueue or mutable order is needed. A batch is
    applied at most once in this engine. An exception aborts the tick; no
    transactional rollback or durable exactly-once protocol is claimed.
    """

    def __init__(self, *, day: int, tick: int) -> None:
        self.day = day
        self.tick = tick
        self._applied: set[int] = set()
        self._failed = False

    def settle_batch(self, *, batch: SettlementBatch, portfolios: Mapping[int, Portfolio]) -> None:
        asset_id = batch.terms.asset_id
        context = TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id, tick=self.tick)
        if (batch.day, batch.tick) != (self.day, self.tick) or (
            context is not None and context.day != self.day
        ):
            raise ValueError("Settlement batch belongs to another day or tick")
        if self._failed or asset_id in self._applied:
            raise RuntimeError("Cannot repeat settlement of an applied or failed batch")
        # Validate all recipients before changing any balances in this batch.
        for leg in batch.legs:
            if leg.agent_id not in portfolios:
                raise ValueError(f"Unknown settlement participant {leg.agent_id}")
            if portfolios[leg.agent_id].agent_id != leg.agent_id:
                raise ValueError("Settlement registry identity mismatch")
        self._applied.add(asset_id)
        try:
            for leg in batch.legs:
                portfolios[leg.agent_id].apply_execution(execution=leg, terms=batch.terms)
        except BaseException:
            self._failed = True
            raise
