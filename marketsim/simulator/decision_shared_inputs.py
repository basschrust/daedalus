"""Tick-local publication of approved, immutable strategy observation values.

Only explicitly registered public observation fields may use this transport.
An owner-scoped task carries references to the exact values its provider
published. The full catalog is never passed to a strategy, and no catalog or
reference is retained by the private delta encoder.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from marketsim.market.market_data.market_view import MarketView
from marketsim.market.market_data.order_flow_view import HBLBeliefView
from marketsim.market.market_data.participant_view import ParticipantView

if TYPE_CHECKING:
    from marketsim.market.gateway.market_gateway import MarketGateway


class SharedAssetInput(Protocol):
    """Clock and asset scope shared by approved public per-market values."""

    @property
    def asset_id(self) -> int: ...

    @property
    def day(self) -> int: ...

    @property
    def tick(self) -> int: ...


@dataclass(frozen=True, slots=True)
class SharedInputReferences:
    agent_id: int
    day: int
    tick: int
    fields: tuple[tuple[str, tuple[int, ...]], ...]


class SharedDecisionInputs:
    """One catalog builder per decision barrier, independent of the worker plan."""

    # Do not infer this registry from dataclass annotations or from an actor's
    # requests: many immutable ParticipantView fields contain private data.
    _FIELDS: dict[str, type[SharedAssetInput]] = {"hbl_evidence": HBLBeliefView}

    def __init__(self, *, day: int, tick: int) -> None:
        self.day = day
        self.tick = tick
        self._entries: list[SharedAssetInput] = []
        self._indices: dict[int, int] = {}

    @property
    def entries(self) -> tuple[SharedAssetInput, ...]:
        return tuple(self._entries)

    @staticmethod
    def _require_owner(view: ParticipantView, gateway: MarketGateway) -> None:
        if (view.agent_id, view.day, view.tick) != (gateway.agent_id, gateway.day, gateway.tick):
            raise ValueError("Shared input owner or clock mismatch")

    @staticmethod
    def _require_value(
        value: SharedAssetInput,
        *,
        expected: type[SharedAssetInput],
        day: int,
        tick: int,
        asset_ids,
    ) -> None:
        if (
            type(value) is not expected
            or (value.day, value.tick) != (day, tick)
            or value.asset_id not in asset_ids
        ):
            raise ValueError("Invalid or unauthorized shared input")

    def split(
        self, *, view: ParticipantView, gateway: MarketGateway
    ) -> tuple[ParticipantView, SharedInputReferences | None]:
        """Intern provider-owned values by identity, not numerical equality."""
        self._require_owner(view, gateway)
        if (view.day, view.tick) != (self.day, self.tick):
            raise ValueError("Shared input belongs to another decision tick")
        references = []
        stripped = {}
        for name, kind in self._FIELDS.items():
            values = getattr(view, name)
            if not values:
                continue
            indices = []
            for value in values:
                self._require_value(
                    value, expected=kind, day=self.day, tick=self.tick, asset_ids=gateway.asset_ids
                )
                identity = id(value)
                if identity not in self._indices:
                    self._indices[identity] = len(self._entries)
                    self._entries.append(value)
                indices.append(self._indices[identity])
            if len(set(indices)) != len(indices):
                raise ValueError("Duplicate shared input reference")
            references.append((name, tuple(indices)))
            stripped[name] = ()
        if not stripped:
            return view, None
        return replace(view, **stripped), SharedInputReferences(
            view.agent_id, self.day, self.tick, tuple(references)
        )

    @classmethod
    def require_catalog(
        cls,
        entries: tuple[SharedAssetInput, ...],
        *,
        public: Mapping[int, MarketView],
        day: int,
        tick: int,
    ) -> None:
        """Reject foreign/stale records before accepting the public frame."""
        if type(entries) is not tuple:
            raise ValueError("Invalid shared input catalog")
        for value in entries:
            if (
                type(value) not in cls._FIELDS.values()
                or (value.day, value.tick) != (day, tick)
                or value.asset_id not in public
                or not public[value.asset_id].is_tradable
            ):
                raise ValueError("Invalid shared input catalog entry")

    @classmethod
    def restore(
        cls,
        *,
        view: ParticipantView,
        references: SharedInputReferences | None,
        entries: tuple[SharedAssetInput, ...],
        gateway: MarketGateway,
    ) -> ParticipantView:
        """Rehydrate only the authorized task's values after private delta decode."""
        cls._require_owner(view, gateway)
        if any(getattr(view, name) for name in cls._FIELDS):
            raise ValueError("Shared input must not appear in the private delta")
        if references is None:
            return view
        if (
            type(references) is not SharedInputReferences
            or (references.agent_id, references.day, references.tick)
            != (view.agent_id, view.day, view.tick)
            or type(references.fields) is not tuple
            or not references.fields
        ):
            raise ValueError("Shared input reference owner or clock mismatch")
        restored = {}
        for name, indices in references.fields:
            if (
                name not in cls._FIELDS
                or name in restored
                or type(indices) is not tuple
                or not indices
            ):
                raise ValueError("Invalid shared input reference field")
            values = []
            used = set()
            for index in indices:
                if type(index) is not int or not 0 <= index < len(entries) or index in used:
                    raise ValueError("Invalid or duplicate shared input reference")
                used.add(index)
                value = entries[index]
                cls._require_value(
                    value,
                    expected=cls._FIELDS[name],
                    day=view.day,
                    tick=view.tick,
                    asset_ids=gateway.asset_ids,
                )
                values.append(value)
            restored[name] = tuple(values)
        return replace(view, **restored)
