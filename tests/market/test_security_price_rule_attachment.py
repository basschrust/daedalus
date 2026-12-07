"""The reference-data API belongs to Security, not an exchange-specific stock."""

import sqlite3
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from marketsim.market.instruments.security import Security
from marketsim.market.instruments.stock import Stock


@pytest.fixture
def repository():
    connection = sqlite3.connect(":memory:")
    repo = SimpleNamespace(connection=connection, save_security=Mock())
    yield repo
    connection.close()


def test_any_security_can_load_a_rule_set(repository, tmp_path):
    market = Security(
        repository=repository,
        instrument_class="future",
        short_name="Test future",
        output_dir=tmp_path,
        price_rule_set="GPW_EQUITY",
        price_rule_band="3",
        simulation_dates=[date(2026, 12, 7)],
    )
    assert market.tick_size_for("50") == Decimal("0.10")
    assert market.price_rule_set == "GPW_EQUITY"


def test_no_exchange_assumptions_in_stock_constructor(repository, tmp_path):
    stock = Stock(
        repository=repository,
        symbol="TEST",
        exchange="OTHER",
        output_dir=tmp_path,
        price_rule_set="GPW_EQUITY",
        price_rule_band="6",
        simulation_dates=[date(2026, 12, 7)],
    )
    assert stock.tick_size_for("50") == Decimal("0.01")
    assert stock.tick_size_for("49.99") == Decimal("0.005")


def test_unassigned_security_is_not_silently_assigned_to_gpw(repository, tmp_path):
    market = Stock(repository=repository, symbol="SYNTH", output_dir=tmp_path)
    assert market.price_rule_set is None
    with pytest.raises(ValueError, match="No price-rule schedule assigned"):
        market.tick_size_for("50")
