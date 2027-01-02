"""Declarative optional information requests, independent of exchange objects.

All strategies receive common MarketView and owner-scoped ParticipantView.
A request identifies additional data, never grants trading or data privileges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class ObservationChannel(str, Enum):
    # Values are the existing ParticipantView fields, preserving its wire schema.
    TRADING_CALIBRATION = "trading_parameters"
    MOMENTUM_HISTORY = "momentum_parameters"
    DAILY_HISTORY = "relative_momentum_history"
    SCENARIO_SIGNALS = "strategy_inputs"
    QUOTE_CALIBRATION = "market_maker_inputs"
    OPTION_MODEL = "option_maker_inputs"
    FUTURES_REPLICATION = "arbitrage_inputs"
    ORDER_FLOW = "order_flow"
    HBL_EVIDENCE = "hbl_evidence"


@dataclass(frozen=True, slots=True)
class ObservationRequest:
    channel: ObservationChannel
    lookback: int | None = None
    grace_period: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.channel, ObservationChannel):
            raise TypeError("channel must be an ObservationChannel")
        if self.channel in (ObservationChannel.ORDER_FLOW, ObservationChannel.HBL_EVIDENCE):
            if type(self.lookback) is not int or self.lookback <= 0:
                raise ValueError("Order flow requires a positive execution lookback")
        elif self.lookback is not None:
            raise ValueError("lookback is only supported by the order-flow channel")
        if self.channel is ObservationChannel.HBL_EVIDENCE:
            if (
                type(self.grace_period) not in (int, float)
                or not math.isfinite(self.grace_period)
                or self.grace_period <= 0
            ):
                raise ValueError("HBL evidence requires a positive finite grace period")
        elif self.grace_period is not None:
            raise ValueError("grace_period is only supported by the HBL evidence channel")
