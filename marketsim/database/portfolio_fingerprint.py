"""Reconcile EoD accounts with existing persisted tables and fingerprint stored rows.

DuckDB persists these financial measures as DOUBLE. The separate exact in-memory
fingerprint includes settlement_price, which DuckDB's current writer omits.
This module deliberately does not alter storage schemas or financial rounding.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from math import isfinite, ulp
from typing import TYPE_CHECKING, Any

from marketsim.portfolio.fingerprint import PortfolioFingerprint

if TYPE_CHECKING:
    from marketsim.portfolio.account import Portfolio


class PersistedPortfolioFingerprint:
    """Read and validate the five EoD tables written by PortfolioPersistence."""

    # name, keys following day, values, field kinds (i: integral, d: binary64)
    TABLES = (
        ("eod_agent_cash", ("agent_id", "currency"), ("cash",), "d"),
        ("eod_agent_positions", ("agent_id", "asset_id"), ("position",), "i"),
        ("eod_agent_futures_position", ("agent_id", "asset_id"), ("position",), "i"),
        (
            "eod_agent_futures_value",
            ("agent_id", "asset_id"),
            ("position", "avg_initial_price", "collateral", "unsettled_pnl"),
            "iddd",
        ),
        ("eod_agent_portfolio_value", ("agent_id",), ("portfolio_value",), "d"),
    )

    @staticmethod
    def _values(*, values: tuple, schema: str) -> tuple:
        result = []
        for value, kind in zip(values, schema, strict=True):
            if kind == "i":
                result.append(PortfolioFingerprint.integer(value))
            else:
                number = float(value)
                if not isfinite(number):
                    raise ValueError("Non-finite persisted financial value")
                result.append(number if number else 0.0)
        return tuple(result)

    @classmethod
    def _expected(cls, *, portfolios: Mapping[int, Portfolio]) -> tuple[dict, ...]:
        cash, positions, future_positions, future_values, equity = {}, {}, {}, {}, {}
        for identity, account in portfolios.items():
            if identity != account.agent_id:
                raise ValueError("Portfolio persistence registry identity mismatch")
            for currency, balance in account.cash.items():
                cash[(identity, currency)] = (balance,)
            for asset, quantity in account.position.items():
                positions[(identity, asset)] = (quantity,)
            for asset, quantity in account.futures_position.items():
                future_positions[(identity, asset)] = (quantity,)
            for asset, values in account.futures_value.items():
                future_values[(identity, asset)] = (
                    account.futures_position.get(asset, 0),
                    values["avg_initial_price"],
                    values["collateral"],
                    values["unsettled_pnl"],
                )
            equity[(identity,)] = (account.portfolio_value,)
        return cash, positions, future_positions, future_values, equity

    @classmethod
    def reconcile(cls, *, connection: Any, day: int, portfolios: Mapping[int, Portfolio]) -> str:
        """Return a stored-state hash; fail on missing/extra/duplicate/different rows.

        Integral fields compare exactly. Floating storage permits four binary64
        ULPs (not a relative percentage tolerance). The digest retains the actual
        stored binary64 values, not the tolerated expected values.
        """
        day = PortfolioFingerprint.integer(day)
        if day < 0:
            raise ValueError("Invalid EoD day")
        digests = []
        expected_tables = cls._expected(portfolios=portfolios)
        with closing(connection.cursor()) as cursor:
            for (table, keys, fields, schema), expected in zip(
                cls.TABLES, expected_tables, strict=True
            ):
                key_columns = ", ".join(keys)
                columns = ", ".join((*keys, *fields))
                cursor.execute(
                    f"SELECT {columns} FROM {table} WHERE day = {day} ORDER BY {key_columns}"
                )
                seen = set()
                encoded = []
                while rows := cursor.fetchmany(8192):
                    for row in rows:
                        key = tuple(
                            value if field == "currency" else PortfolioFingerprint.integer(value)
                            for field, value in zip(keys, row[: len(keys)], strict=True)
                        )
                        if key in seen or key not in expected:
                            raise ValueError(
                                f"Accounting persistence day={day} table={table}: duplicate or unexpected key {key!r}"
                            )
                        seen.add(key)
                        actual = cls._values(values=tuple(row[len(keys) :]), schema=schema)
                        target = cls._values(values=expected[key], schema=schema)
                        for field, kind, value, wanted in zip(
                            fields, schema, actual, target, strict=True
                        ):
                            equal = (
                                value == wanted
                                if kind == "i"
                                else abs(value - wanted) <= 4 * max(ulp(value), ulp(wanted))
                            )
                            if not equal:
                                raise ValueError(
                                    f"Accounting persistence day={day} table={table} key={key!r} field={field}: actual={value} expected={wanted}"
                                )
                        encoded.append(
                            [
                                key,
                                [
                                    v if k == "i" else v.hex()
                                    for v, k in zip(actual, schema, strict=True)
                                ],
                            ]
                        )
                missing = expected.keys() - seen
                if missing:
                    raise ValueError(
                        f"Accounting persistence day={day} table={table}: missing key {min(missing)!r} ({len(missing)} missing)"
                    )
                # Explicit sorting rather than relying on database collation.
                encoded.sort(key=lambda row: row[0])
                digests.append(PortfolioFingerprint.digest(domain=f"stored/{table}", rows=encoded))
        return PortfolioFingerprint.digest(domain="stored", rows=digests)
