"""Versioned, exact financial-state fingerprints, independent of physical row order.

Unlike the persisted market fingerprints, these retain the full Decimal
precision of the authoritative accounts, including futures settlement references.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marketsim.portfolio.account import Portfolio


@dataclass(frozen=True, slots=True)
class FinancialFingerprint:
    cash_sha256: str
    positions_sha256: str
    futures_sha256: str
    equity_sha256: str
    state_sha256: str


class PortfolioFingerprint:
    """Canonical domain-tagged SHA-256 over sorted account and instrument IDs."""

    VERSION = "daedalus-financial-state-v1"
    FUTURES_FIELDS = ("avg_initial_price", "settlement_price", "collateral", "unsettled_pnl")

    @staticmethod
    def decimal(value: Decimal | int | float) -> str:
        # Decimal.normalize() can round according to the active Decimal context.
        # Formatting the exact coefficient first avoids that loss of precision.
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError(f"Non-finite financial value: {value}")
        if not number:
            return "0"
        result = format(number, "f")
        return result.rstrip("0").rstrip(".") if "." in result else result

    @staticmethod
    def integer(value: int) -> int:
        result = int(value)
        if isinstance(value, bool) or result != value:
            raise ValueError(f"Noninteger financial identity or quantity: {value!r}")
        return result

    @classmethod
    def digest(cls, *, domain: str, rows: object) -> str:
        encoded = json.dumps(
            rows, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode("ascii")
        return sha256(f"{cls.VERSION}/{domain}\0".encode("ascii") + encoded).hexdigest()

    @classmethod
    def capture(cls, *, portfolios: Mapping[int, Portfolio]) -> FinancialFingerprint:
        cash, positions, futures, equity = [], [], [], []
        for identity, account in sorted(portfolios.items()):
            identity = cls.integer(identity)
            if identity != account.agent_id:
                raise ValueError("Portfolio fingerprint registry identity mismatch")
            cash.append(
                [identity, [[ccy, cls.decimal(v)] for ccy, v in sorted(account.cash.items())]]
            )
            positions.append(
                [
                    identity,
                    [[cls.integer(a), cls.integer(q)] for a, q in sorted(account.position.items())],
                ]
            )
            # Keep zero positions and distinguish an expired/missing value record.
            values = [
                [cls.integer(a), [cls.decimal(v[field]) for field in cls.FUTURES_FIELDS]]
                for a, v in sorted(account.futures_value.items())
            ]
            futures.append(
                [
                    identity,
                    [
                        [cls.integer(a), cls.integer(q)]
                        for a, q in sorted(account.futures_position.items())
                    ],
                    values,
                ]
            )
            equity.append([identity, account.base_currency, cls.decimal(account.portfolio_value)])
        parts = tuple(
            cls.digest(domain=domain, rows=rows)
            for domain, rows in zip(
                ("cash", "positions", "futures", "equity"), (cash, positions, futures, equity)
            )
        )
        return FinancialFingerprint(*parts, cls.digest(domain="state", rows=parts))
