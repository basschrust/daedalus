"""Explicit, session-local strategy projection for spawned decision workers."""

from __future__ import annotations

import pickle
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from marketsim.utils.distributed_ids import OwnedOrderIds
from marketsim.utils.seed import LogicalTimeStreams

if TYPE_CHECKING:
    from marketsim.agent.agent import Agent


@dataclass(frozen=True, slots=True)
class DecisionIdentity:
    """Only identity and session metadata, not an account or a portfolio."""

    agent_id: int
    base_currency: str
    current_day: int
    current_time: int


@dataclass(slots=True)
class DecisionLog:
    """Return logs to the authoritative logger rather than share file handles."""

    entries: list[tuple[str, str]] = field(default_factory=list)

    def _record(
        self,
        *,
        level: str,
        message: object,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        # Match the Loguru message-formatting convention used by strategies.
        # Plain messages (including literal braces) must not be formatted.
        text = str(message)
        if args or kwargs:
            text = text.format(*args, **kwargs)
        self.entries.append((level, text))

    def debug(self, message: object, *args: object, **kwargs: object) -> None:
        self._record(level="debug", message=message, args=args, kwargs=kwargs)

    def info(self, message: object, *args: object, **kwargs: object) -> None:
        self._record(level="info", message=message, args=args, kwargs=kwargs)

    def warning(self, message: object, *args: object, **kwargs: object) -> None:
        self._record(level="warning", message=message, args=args, kwargs=kwargs)


@dataclass(frozen=True, slots=True)
class DecisionReplica:
    actor_type: type[Agent]
    identity: DecisionIdentity
    configuration: dict[str, Any]
    state: dict[str, Any]
    feedback: dict[str, Any]
    state_fields: tuple[str, ...]

    @staticmethod
    def _fields(*, actor: Agent, names: tuple[str, ...]) -> dict[str, Any]:
        return {name: vars(actor)[name] for name in names if name in vars(actor)}

    @classmethod
    def capture(cls, *, actor: Agent) -> DecisionReplica:
        state_fields = actor.decision_state_fields
        declared = (
            *actor.decision_configuration_fields,
            *state_fields,
            *actor.decision_feedback_fields,
        )
        coordinator_fields = {
            "repository",
            "portfolio",
            "logger",
            "markets",
            "abandoned_markets",
            "option_markets",
            "underlying_markets",
            "hedge_futures",
            "market_knowledge",
            "volume_regime",
            "fundamental_return_regime",
            "fx_rate_provider",
            "wt_pool",
            "wt_counterparty",
            "position",
            "cash",
            "futures_position",
            "futures_value",
        }
        if len(set(declared)) != len(declared) or coordinator_fields.intersection(declared):
            raise ValueError("Invalid process decision projection")
        configuration = cls._fields(actor=actor, names=actor.decision_configuration_fields)
        state = cls._fields(actor=actor, names=state_fields)
        feedback = cls.capture_feedback(actor=actor)
        return cls(
            actor_type=type(actor),
            identity=DecisionIdentity(
                agent_id=actor.agent_id,
                base_currency=actor.base_currency,
                current_day=getattr(actor, "current_day", 0),
                current_time=getattr(actor, "current_time", 0),
            ),
            configuration=configuration,
            state=state,
            feedback=feedback,
            state_fields=state_fields,
        )

    @classmethod
    def capture_feedback(cls, *, actor: Agent) -> dict[str, Any]:
        return cls._fields(actor=actor, names=actor.decision_feedback_fields)

    def build(self) -> Agent:
        # No constructor, global ID allocation, database or logging setup.
        actor = object.__new__(self.actor_type)
        vars(actor).update(self.configuration)
        vars(actor).update(self.state)
        vars(actor).update(self.feedback)
        actor.portfolio = self.identity
        actor.logger = DecisionLog()
        return actor

    @classmethod
    def state_groups(cls, *, actor: Agent, fields: tuple[str, ...]) -> dict[str, bytes]:
        """Serialize small independent groups; immutable Philox key caches stay local."""
        state = cls._fields(actor=actor, names=fields)
        streams = state.get("rng_streams")
        if type(streams) is LogicalTimeStreams:
            # Event keys are derived from the permanent seed, purpose and asset.
            # They are a performance cache, not stochastic state. Preserve the
            # shared lifetime generators (including private-value RNG aliases).
            detached = copy(streams)
            detached._event_keys = {}
            state["rng_streams"] = detached
        rng_names = ("rng", "rng_streams", "pv", "private_values")
        rng = {name: state.pop(name) for name in rng_names if name in state}
        groups = {"stochastic": pickle.dumps(rng, protocol=5)} if rng else {}
        for name, value in state.items():
            groups[name] = pickle.dumps({name: value}, protocol=5)
        return groups

    @staticmethod
    def validate_state(*, actor: Agent, payload: tuple[bytes, ...]) -> dict[str, Any]:
        state = {}
        for group in payload:
            fields = pickle.loads(group)
            if (
                not isinstance(fields, dict)
                or set(state).intersection(fields)
                or not set(fields).issubset(actor.decision_state_fields)
            ):
                raise ValueError("Worker returned undeclared or duplicate strategy state")
            state.update(fields)
        allocator = state.get("order_ids")
        if allocator is not None:
            if type(allocator) is not OwnedOrderIds:
                raise ValueError("Worker returned invalid root-order allocator")
            current = actor.order_ids.snapshot()
            updated = allocator.snapshot()
            if (
                updated["owner_id"] != actor.agent_id
                or updated["next_root"] < current["next_root"]
                or updated["children"] != current["children"]
            ):
                raise ValueError("Worker returned invalid root-order allocation")
        return state

    @staticmethod
    def apply_state(*, actor: Agent, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if name == "order_ids":
                # Simulator.id_generator retains the very same allocator.
                actor.order_ids.advance_to(snapshot=value.snapshot())
            else:
                old = getattr(actor, name, None)
                setattr(actor, name, value)
                config = getattr(actor, "configuration", None)
                if name == "pv" and old is not None and config and config.get("pv") is old:
                    config["pv"] = value
