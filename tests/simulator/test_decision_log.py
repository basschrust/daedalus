"""Regression coverage for formatting strategy logs in subprocess replicas."""

from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.agent.hbl_agent import HBLAgent
from marketsim.market.fourheap.constants import BUY
from marketsim.simulator.decision_replica import DecisionLog


@pytest.mark.parametrize("level", ["debug", "info", "warning"])
def test_decision_log_formats_strategy_arguments(*, level: str) -> None:
    log = DecisionLog()
    emit = getattr(log, level)
    emit("asset={}, price={price:.2f}", 7, price=Decimal("2.345"))
    emit("literal {braces}")
    emit({"asset": 7})
    assert log.entries == [
        (level, "asset=7, price=2.34"),
        (level, "literal {braces}"),
        (level, "{'asset': 7}"),
    ]


def test_hbl_replica_skips_nonpositive_fallback_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Construct only the strategy fields used in the worker's quote calculation.
    agent = object.__new__(HBLAgent)
    agent.logger = DecisionLog()
    agent.shade = (0.0, 0.0)
    agent.pv = Mock()
    agent.pv.value_for_exchange.return_value = -2.0
    monkeypatch.setattr("marketsim.agent.hbl_agent.random_value", Mock(return_value=0.0))

    assert (
        agent._quote(
            side=BUY,
            asset_id=7,
            estimate=Decimal("1.00"),
            position=0,
            optimum=None,
        )
        is None
    )
    assert agent.logger.entries == [
        ("debug", f"Skipping non-positive HBL quote: asset_id=7, side={BUY}, price=-1.00")
    ]
