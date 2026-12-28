"""Agent-side, decision-scoped instruction outbox, detached from all markets."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from marketsim.market.fourheap.exchange_events import CancelAllOrders, CancelOrder, ModifyOrder
from marketsim.market.gateway.messages import Instruction, OrderInstruction, SubmissionReceipt
from marketsim.utils.distributed_ids import order_owner, root_order_id
from marketsim.utils.tick_phases import TickContext, TickPhase


class MarketGateway:
    """A single actor's local instruction buffer; never holds a live market reference."""

    __slots__ = (
        "_agent_id",
        "_day",
        "_tick",
        "_asset_ids",
        "_session_ticks",
        "_closed",
        "_outbox",
        "_roots",
        "_commands",
    )

    def __init__(
        self, *, agent_id: int, day: int, tick: int, asset_ids, session_ticks: int
    ) -> None:
        for value in (agent_id, day, tick):
            if type(value) is not int or value < 0:
                raise ValueError("Gateway identity and clock must be nonnegative integers")
        if type(session_ticks) is not int or session_ticks <= tick:
            raise ValueError("Gateway tick must be inside the trading session")
        self._session_ticks = session_ticks
        self._agent_id = agent_id
        self._day = day
        self._tick = tick
        self._asset_ids = frozenset(asset_ids)
        self._closed = False
        self._outbox: list[Instruction] = []
        self._roots: set[int] = set()
        self._commands: set[tuple[int, int, str]] = set()

    @property
    def agent_id(self) -> int:
        return self._agent_id

    @property
    def day(self) -> int:
        return self._day

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def asset_ids(self) -> frozenset[int]:
        return self._asset_ids

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Gateway has closed this decision")
        context = TickContext.require(TickPhase.DECISION, tick=self.tick)
        if context is None or (context.agent_id, context.day) != (self.agent_id, self.day):
            raise RuntimeError("Gateway requires its bound agent's decision context")

    def _require_root(self, value: int) -> None:
        if order_owner(value) != self.agent_id or root_order_id(value) != value:
            raise ValueError("Instruction root ID must belong to this participant")

    def submit(self, instruction: Instruction) -> SubmissionReceipt:
        """Validate and buffer one typed message; no book or queue mutation."""
        self._require_open()
        instruction = self._buffer(instruction)
        return SubmissionReceipt(
            self.agent_id,
            instruction.asset_id,
            self.day,
            instruction.time,
            instruction.order_id
            if isinstance(instruction, OrderInstruction)
            else instruction.request_id,
        )

    def _buffer(self, instruction: Instruction) -> Instruction:
        """Canonicalize one message after the caller authenticates the context."""
        if type(instruction) not in (OrderInstruction, CancelOrder, CancelAllOrders, ModifyOrder):
            raise TypeError("Gateway accepts only supported immutable instructions")
        if instruction.agent_id != self.agent_id or instruction.day != self.day:
            raise ValueError("Instruction belongs to another agent or session")
        if instruction.asset_id not in self.asset_ids:
            raise ValueError("Participant is not authorized to trade this market")
        if not self.tick <= instruction.time < self._session_ticks:
            raise ValueError("Instruction arrival must be in the remaining trading session")
        new_root = None
        command_key = None
        if isinstance(instruction, OrderInstruction):
            # Reconstruct a detached canonical record; no caller-owned mutable Order.
            instruction = replace(instruction)
            new_root = instruction.order_id
        else:
            if isinstance(instruction, (CancelOrder, ModifyOrder)):
                self._require_root(instruction.root_order_id)
            if isinstance(instruction, CancelAllOrders):
                for root in instruction.root_order_ids or ():
                    self._require_root(root)
            if isinstance(instruction, ModifyOrder):
                new_root = instruction.replacement_order_id
                if instruction.new_price is not None:
                    price = Decimal(str(instruction.new_price))
                    if not price.is_finite() or price <= 0:
                        raise ValueError("Modification price must be positive and finite")
                # Copy the command, including a fresh Price value.
                instruction = replace(instruction, new_price=instruction.new_price)
            else:
                instruction = replace(instruction)
            command_key = (instruction.asset_id, instruction.time, instruction.request_id)
            if command_key in self._commands:
                raise ValueError("Duplicate command identity in decision")
        if new_root is not None:
            self._require_root(new_root)
            if new_root in self._roots:
                raise ValueError("Duplicate new root order ID in decision")
        if new_root is not None:
            self._roots.add(new_root)
        if command_key is not None:
            self._commands.add(command_key)
        self._outbox.append(instruction)
        return instruction

    def _validate_outbox(self, *, messages: tuple[Instruction, ...]) -> tuple[Instruction, ...]:
        """Revalidate a detached worker outbox under one coordinator context.

        Reuse the agent-side canonicalization and duplicate checks. The
        coordinator needs no local BUFFERED receipts for these messages.
        """
        self._require_open()
        for instruction in messages:
            self._buffer(instruction)
        return self._close()

    def submit_order(
        self,
        *,
        asset_id: int,
        order_id: int,
        order_type: int,
        quantity: int,
        price: Decimal,
        arrival_tick: int | None = None,
        valid_until: int | None = None,
    ) -> SubmissionReceipt:
        return self.submit(
            OrderInstruction(
                agent_id=self.agent_id,
                asset_id=asset_id,
                day=self.day,
                time=self.tick if arrival_tick is None else arrival_tick,
                order_id=order_id,
                order_type=order_type,
                quantity=quantity,
                price=price,
                valid_until=valid_until,
            )
        )

    def cancel_order(
        self,
        *,
        asset_id: int,
        root_order_id: int,
        request_id: str,
        arrival_tick: int | None = None,
    ) -> SubmissionReceipt:
        return self.submit(
            CancelOrder(
                agent_id=self.agent_id,
                asset_id=asset_id,
                day=self.day,
                time=self.tick if arrival_tick is None else arrival_tick,
                request_id=request_id,
                root_order_id=root_order_id,
            )
        )

    def cancel_all(
        self,
        *,
        asset_id: int,
        request_id: str,
        arrival_tick: int | None = None,
        resting_before_tick: int | None = None,
        root_order_ids: tuple[int, ...] | None = None,
    ) -> SubmissionReceipt:
        return self.submit(
            CancelAllOrders(
                agent_id=self.agent_id,
                asset_id=asset_id,
                day=self.day,
                time=self.tick if arrival_tick is None else arrival_tick,
                request_id=request_id,
                resting_before_tick=resting_before_tick,
                root_order_ids=root_order_ids,
            )
        )

    def modify_order(
        self,
        *,
        asset_id: int,
        root_order_id: int,
        replacement_order_id: int,
        request_id: str,
        new_price: Decimal | None = None,
        new_total_quantity: int | None = None,
        arrival_tick: int | None = None,
    ) -> SubmissionReceipt:
        return self.submit(
            ModifyOrder(
                agent_id=self.agent_id,
                asset_id=asset_id,
                day=self.day,
                time=self.tick if arrival_tick is None else arrival_tick,
                request_id=request_id,
                root_order_id=root_order_id,
                replacement_order_id=replacement_order_id,
                new_price=new_price,
                new_total_quantity=new_total_quantity,
            )
        )

    def _close(self) -> tuple[Instruction, ...]:
        """Dispatcher boundary; a retained gateway can never submit again."""
        self._closed = True
        messages = tuple(self._outbox)
        self._outbox.clear()
        return messages
