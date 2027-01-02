"""Private, immutable decision observations; never expose another participant's data."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from marketsim.market.market_data.order_flow_view import HBLBeliefView, OrderFlowView


@dataclass(frozen=True, slots=True)
class OwnOrderView:
    asset_id: int
    order_id: int
    root_order_id: int
    order_type: int
    price: Decimal
    quantity: int
    arrival_tick: int
    valid_until: int | None
    awaiting_arrival: bool


@dataclass(frozen=True, slots=True)
class PendingCommandView:
    asset_id: int
    arrival_tick: int
    request_id: str
    command_type: str
    root_order_id: int | None = None
    replacement_order_id: int | None = None
    new_price: Decimal | None = None
    new_total_quantity: int | None = None
    resting_before_tick: int | None = None
    root_order_ids: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class OrderArrivalView:
    """Confirmation that a root instruction actually reached the exchange book."""

    asset_id: int
    day: int
    tick: int
    event_seq: int
    order_id: int
    order_type: int
    price: Decimal
    quantity: int


@dataclass(frozen=True, slots=True)
class OwnExecutionView:
    asset_id: int
    day: int
    tick: int
    event_seq: int
    order_id: int
    root_order_id: int
    order_type: int
    price: Decimal
    quantity: int


@dataclass(frozen=True, slots=True)
class CommandAcknowledgement:
    asset_id: int
    day: int
    tick: int
    request_id: str
    command_type: str
    status: str
    reason: str
    cancelled_order_ids: tuple[int, ...]
    cancelled_quantity: int
    replacement_order_id: int | None
    replacement_quantity: int
    event_seq: int | None


@dataclass(frozen=True, slots=True)
class ParticipantReports:
    """All private arrival, execution and control reports for one completed tick."""

    agent_id: int
    day: int
    tick: int
    arrivals: tuple[OrderArrivalView, ...]
    executions: tuple[OwnExecutionView, ...]
    acknowledgements: tuple[CommandAcknowledgement, ...]


@dataclass(frozen=True, slots=True)
class PositionView:
    asset_id: int
    quantity: int
    futures_quantity: int
    collateral: Decimal
    unsettled_pnl: Decimal
    average_initial_price: Decimal | None
    settlement_price: Decimal | None


@dataclass(frozen=True, slots=True)
class CashBalanceView:
    currency: str
    amount: Decimal


@dataclass(frozen=True, slots=True)
class TradingParametersView:
    """Owner-scoped sizing and pricing inputs, not public exchange data.

    A group allocation is represented by its size and this actor's zero-based
    budget slot, never a roster of peer identities. Fundamental prices are
    provided only when the existing scenario grants the actor that signal.
    """

    asset_id: int
    group_size: int
    group_slot: int
    mean_order_quantity: float | None
    price_std: float
    volume_factor: float | None
    fundamental_price: float | None
    index_option_flow: bool
    option_otm_distance: float


@dataclass(frozen=True, slots=True)
class MomentumParametersView:
    """Exact configured lag or daily close pair, plus calibrated order size."""

    asset_id: int
    previous_close: float | None
    daily_closes: tuple[float, float] | None
    mean_order_quantity: float | None


@dataclass(frozen=True, slots=True)
class DailyMomentumBar:
    date: str | None
    close: float | None
    volume: float | None


@dataclass(frozen=True, slots=True)
class DailyMomentumHistory:
    asset_id: int
    symbol: str
    bars: tuple[DailyMomentumBar, ...]


@dataclass(frozen=True, slots=True)
class RelativeMomentumHistoryView:
    """Completed historical and simulated daily observations at rebalance time."""

    as_of: str
    histories: tuple[DailyMomentumHistory, ...]


@dataclass(frozen=True, slots=True)
class StrategyInputsView:
    """Authorized decision inputs; no exchange or peer object references.

    The asset sequence preserves the agent's configured subscription order.
    Only the relevant strategy's optional inputs are populated.
    """

    asset_id: int
    fundamental_signal: tuple[int, float] | None = None
    sentiment: int | None = None
    mean_order_quantity: float | None = None
    pool_position: int | None = None


@dataclass(frozen=True, slots=True)
class MarketMakerParametersView:
    """Point-in-time calibration and venue tick rules for one maker subscription."""

    asset_id: int
    amplitude: float
    tick_schedule: tuple[tuple[Decimal, Decimal | None, Decimal], ...] | None
    future_reference_price: Decimal | None = None


@dataclass(frozen=True, slots=True)
class MarketMakerInputsView:
    """Ordered maker subscriptions and completed aggregate market volume."""

    assets: tuple[MarketMakerParametersView, ...]
    previous_tick_volume: int


@dataclass(frozen=True, slots=True)
class OptionSeriesParametersView:
    """Model inputs for one subscribed option; no live instrument reference."""

    asset_id: int
    rate: float
    volatility: float
    otm_distance: float


@dataclass(frozen=True, slots=True)
class OptionMakerInputsView:
    """Subscriptions for underlying-level risk and series-level quotes."""

    series: tuple[OptionSeriesParametersView, ...]
    underlying_ids: tuple[int, ...]
    hedge_future_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FuturesReplicationView:
    """Detached linear replication basket for one futures contract series."""

    asset_id: int
    multiplier: Decimal
    coefficients: tuple[tuple[int, Decimal], ...]


@dataclass(frozen=True, slots=True)
class ArbitrageInputsView:
    """Ordered subscriptions, including inactive futures with settled exposure."""

    futures: tuple[FuturesReplicationView, ...]
    stock_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ParticipantView:
    """Owner-scoped snapshot plus reports from the previous completed tick.

    Final-tick reports are carried into the next session's first decision.
    End-of-day exercise and financing are reflected in balances, not modelled
    as intraday execution reports. This is not a durable external mailbox.
    """

    agent_id: int
    day: int
    tick: int
    base_currency: str
    positions: tuple[PositionView, ...]
    cash_balances: tuple[CashBalanceView, ...]
    open_orders: tuple[OwnOrderView, ...]
    pending_commands: tuple[PendingCommandView, ...]
    reports: ParticipantReports | None
    trading_parameters: tuple[TradingParametersView, ...] = ()
    momentum_parameters: tuple[MomentumParametersView, ...] = ()
    relative_momentum_history: RelativeMomentumHistoryView | None = None
    strategy_inputs: tuple[StrategyInputsView, ...] = ()
    market_maker_inputs: MarketMakerInputsView | None = None
    option_maker_inputs: OptionMakerInputsView | None = None
    arbitrage_inputs: ArbitrageInputsView | None = None
    # Optional public order-level history, requested by the strategy.
    order_flow: tuple[OrderFlowView, ...] = ()
    hbl_evidence: tuple[HBLBeliefView, ...] = ()

    @property
    def arrivals(self) -> tuple[OrderArrivalView, ...]:
        return self.reports.arrivals if self.reports is not None else ()

    @property
    def executions(self) -> tuple[OwnExecutionView, ...]:
        return self.reports.executions if self.reports is not None else ()

    @property
    def acknowledgements(self) -> tuple[CommandAcknowledgement, ...]:
        return self.reports.acknowledgements if self.reports is not None else ()

    def orders_for(self, asset_id: int) -> tuple[OwnOrderView, ...]:
        return tuple(order for order in self.open_orders if order.asset_id == asset_id)

    def position_for(self, asset_id: int) -> PositionView | None:
        return next(
            (position for position in self.positions if position.asset_id == asset_id), None
        )

    def cash_for(self, currency: str) -> Decimal:
        return next(
            (balance.amount for balance in self.cash_balances if balance.currency == currency),
            Decimal(0),
        )
