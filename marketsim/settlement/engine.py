"""Deterministic settlement of immutable exchange and daily contract batches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.execution import SettlementBatch
from marketsim.utils.session_phases import SessionContext, SessionPhase
from marketsim.utils.tick_phases import TickContext, TickPhase

if TYPE_CHECKING:
    from marketsim.portfolio.account import Portfolio


class SettlementEngine:
    """One transient engine per trading tick or EoD contract settlement phase.

    Only detached batches and authoritative portfolios enter this boundary.
    Duplicate protection is local to this engine, not durable exactly-once
    delivery. A failed application is not transactionally rolled back.
    """

    def __init__(self, *, day: int, tick: int | None = None) -> None:
        self.day = day
        self.tick = tick
        self._applied: set[tuple[str, int]] = set()
        self._failed = False
        self._margin_started = False

    def settle_batch(
        self,
        *,
        batch: SettlementBatch | ExpiryBatch | VariationMarginBatch,
        portfolios: Mapping[int, Portfolio],
    ) -> None:
        """Validate the entire batch before applying its financial effects."""
        if self._failed:
            raise RuntimeError("Cannot repeat settlement of an applied or failed batch")
        if type(batch) is SettlementBatch:
            self._settle_execution(batch=batch, portfolios=portfolios)
        elif type(batch) is ExpiryBatch:
            self._settle_expiry(batch=batch, portfolios=portfolios)
        elif type(batch) is VariationMarginBatch:
            self._settle_margin(batch=batch, portfolios=portfolios)
        else:
            raise TypeError("Unsupported settlement batch")

    def _require_unused(self, *, key: tuple[str, int]) -> None:
        if key in self._applied:
            raise RuntimeError("Cannot repeat settlement of an applied or failed batch")

    def _recipient(
        self, *, agent_id: int, portfolios: Mapping[int, Portfolio], daily: bool = False
    ) -> Portfolio:
        if agent_id not in portfolios:
            raise ValueError(f"Unknown settlement participant {agent_id}")
        portfolio = portfolios[agent_id]
        if portfolio.agent_id != agent_id:
            raise ValueError("Settlement registry identity mismatch")
        if daily and portfolio.current_day != self.day:
            raise ValueError("Portfolio belongs to another settlement day")
        return portfolio

    def _settle_execution(
        self, *, batch: SettlementBatch, portfolios: Mapping[int, Portfolio]
    ) -> None:
        asset_id = batch.terms.asset_id
        context = TickContext.require(TickPhase.SETTLEMENT, asset_id=asset_id, tick=self.tick)
        if (
            self.tick is None
            or SessionContext.current() is not None
            or (batch.day, batch.tick) != (self.day, self.tick)
            or (context is not None and context.day != self.day)
        ):
            raise ValueError("Settlement batch belongs to another day or tick")
        key = ("execution", asset_id)
        self._require_unused(key=key)
        for leg in batch.legs:
            self._recipient(agent_id=leg.agent_id, portfolios=portfolios)
        self._applied.add(key)
        try:
            for leg in batch.legs:
                portfolios[leg.agent_id].apply_execution(execution=leg, terms=batch.terms)
        except BaseException:
            self._failed = True
            raise

    def _require_daily(self, *, day: int) -> None:
        SessionContext.require(SessionPhase.CONTRACT_SETTLEMENT, day=day)
        if self.tick is not None or day != self.day:
            raise ValueError("Daily settlement batch belongs to another day or tick engine")

    def _settle_expiry(self, *, batch: ExpiryBatch, portfolios: Mapping[int, Portfolio]) -> None:
        self._require_daily(day=batch.day)
        terms = batch.terms
        key = ("expiry", terms.asset_id)
        self._require_unused(key=key)
        if self._margin_started:
            raise RuntimeError("All expiries must settle before variation margin")
        accounts = tuple(
            self._recipient(agent_id=identity, portfolios=portfolios, daily=True)
            for identity in batch.participant_ids
        )
        for account in accounts:
            if terms.instrument_class == "future":
                if (
                    terms.asset_id not in account.futures_position
                    or terms.asset_id not in account.futures_value
                ):
                    raise ValueError("Missing futures expiry position or values")
            elif terms.asset_id not in account.position:
                raise ValueError("Missing option expiry position")
        self._applied.add(key)
        try:
            for account in accounts:
                if terms.instrument_class == "future":
                    account.expire_future(asset_id=terms.asset_id, currency=terms.currency)
                else:
                    assert batch.premium is not None
                    account.expire_option(
                        asset_id=terms.asset_id,
                        premium=batch.premium,
                        multiplier=terms.multiplier,
                        currency=terms.currency,
                    )
        except BaseException:
            self._failed = True
            raise

    def _settle_margin(
        self, *, batch: VariationMarginBatch, portfolios: Mapping[int, Portfolio]
    ) -> None:
        self._require_daily(day=batch.day)
        key = ("variation_margin", batch.agent_id)
        self._require_unused(key=key)
        account = self._recipient(agent_id=batch.agent_id, portfolios=portfolios, daily=True)
        marks = {mark.asset_id: mark for mark in batch.marks}
        active = {asset_id for asset_id, quantity in account.futures_position.items() if quantity}
        if marks.keys() != active or not active <= account.futures_value.keys():
            raise ValueError("Variation margin marks must cover exactly the open futures positions")
        self._margin_started = True
        self._applied.add(key)
        try:
            account.settle_futures_mtm(marks=marks)
        except BaseException:
            self._failed = True
            raise
