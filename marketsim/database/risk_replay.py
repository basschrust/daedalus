"""Read-only, versioned fingerprints of persisted EOD risk observations.

The logical keys here are comparison keys only; they do not change the DB
schema. A complete run is required. No pricing, RNG or simulation is invoked.
"""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from typing import Any

import duckdb

from marketsim.database.counterfactual_queries import Difference, _rows, _Table, first_difference
from marketsim.database.risk.performance_store import DAILY_COLUMNS, METRIC_COLUMNS
from marketsim.risk.spot_shock_greeks import SPOT_SHOCK_PCTS


class RiskReplayError(ValueError):
    """Missing, malformed or incomplete persisted risk observations."""


@dataclass(frozen=True)
class RiskTable:
    name: str
    keys: tuple[str, ...]
    columns: tuple[str, ...]
    family: str

    @property
    def column_types(self) -> dict[str, str]:
        text = {
            "calibration_id",
            "symbol",
            "symbol_1",
            "symbol_2",
            "source",
            "currency",
            "model",
            "base_currency",
            "status",
            "pnl_basis",
        }
        integers = {
            "day",
            "agent_id",
            "asset_id",
            "underlying_id",
            "position",
            "observations",
            "lookback_sessions",
            "horizon_days",
            "benchmark_id",
            "benchmark_observations",
        }
        return {
            column: (
                "VARCHAR"
                if column in text
                else "INTEGER"
                if column in integers
                else "DATE"
                if column in {"as_of_date", "first_session"}
                else "DOUBLE"
            )
            for column in self.columns
        }

    @property
    def scoped(self) -> bool:
        return "agent_id" in self.keys

    @property
    def query(self) -> _Table:
        fields = ", ".join(self.columns)
        where = " WHERE agent_id < ?" if self.scoped else ""
        order = ", ".join(self.keys)
        return _Table(
            self.name,
            f"SELECT {fields} FROM {self.name}{where} ORDER BY {order}",
            self.keys,
            self.scoped,
        )


def _table(name: str, keys: str, fields: str, family: str) -> RiskTable:
    logical = tuple(keys.split())
    return RiskTable(name, logical, (*logical, *fields.split()), family)


_VAR_KEYS = "day agent_id confidence_level horizon_days"
_VAR_FIELDS = (
    "var_amount portfolio_value base_currency covered_exposure excluded_exposure calibration_id"
)
RISK_TABLES = (
    _table(
        "risk_l2_instrument_statistics",
        "calibration_id symbol",
        "mean_daily_return daily_sigma",
        "calibration",
    ),
    _table(
        "risk_l2_pair_statistics",
        "calibration_id symbol_1 symbol_2",
        "covariance_daily",
        "calibration",
    ),
    _table(
        "risk_calibration_history",
        "day",
        "calibration_id as_of_date first_session observations lookback_sessions source",
        "calibration",
    ),
    _table("risk_greeks_short_rates", "calibration_id currency", "annual_rate", "greek_input"),
    _table("risk_greeks_dividend_yields", "calibration_id symbol", "annual_yield", "greek_input"),
    _table("risk_greeks_volatilities", "calibration_id symbol", "annual_sigma", "greek_input"),
    *(
        _table(f"eod_agent_var_{method}", _VAR_KEYS, _VAR_FIELDS, "var")
        for method in ("parametric", "historical", "montecarlo")
    ),
    _table(
        "eod_option_greeks",
        "day asset_id",
        "underlying_id model delta gamma vega theta rho multiplier calibration_id",
        "option",
    ),
    _table(
        "eod_agent_option_greeks",
        "day agent_id asset_id",
        "underlying_id position delta delta_equivalent multiplier calibration_id "
        "gamma_equivalent vega_equivalent theta_equivalent rho_equivalent",
        "position",
    ),
    _table(
        "eod_option_scenario_greeks",
        "day asset_id shock_pct",
        "underlying_id calibration_id base_spot shocked_spot annual_sigma base_delta base_gamma "
        "shocked_delta shocked_gamma shadow_gamma price_change delta_hedged_pnl multiplier model",
        "option_shock",
    ),
    _table(
        "eod_agent_option_scenario_greeks",
        "day agent_id asset_id shock_pct",
        "underlying_id calibration_id position multiplier shocked_gamma_equivalent "
        "shadow_gamma_equivalent scenario_pnl_equivalent delta_hedged_pnl_equivalent",
        "position_shock",
    ),
    RiskTable("eod_agent_performance", ("day", "agent_id"), DAILY_COLUMNS, "performance"),
    RiskTable(
        "eod_agent_performance_metrics", ("day", "agent_id", "pnl_basis"), METRIC_COLUMNS, "metrics"
    ),
)


@dataclass(frozen=True)
class RiskTableFingerprint:
    name: str
    schema: tuple[tuple[str, str], ...] | None
    rows: int
    sha256: str

    @property
    def coverage(self) -> str:
        if self.schema is None:
            return "absent"
        return str(self.rows) if self.rows else "empty"


@dataclass(frozen=True)
class RiskFingerprint:
    sha256: str
    tables: tuple[RiskTableFingerprint, ...]

    @property
    def rows(self) -> int:
        return sum(table.rows for table in self.tables)

    def __str__(self) -> str:
        return "\n".join(
            [
                f"Risk SHA-256 (v1): {self.sha256} | rows={self.rows}",
                *(f"  {table.name}: {table.coverage}" for table in self.tables),
            ]
        )


@dataclass(frozen=True)
class RiskComparison:
    baseline: RiskFingerprint
    candidate: RiskFingerprint
    differences: tuple[Difference, ...]

    @property
    def matches(self) -> bool:
        return self.baseline == self.candidate

    def __str__(self) -> str:
        return "\n".join(
            [
                f"Risk replay (v1): {'MATCH' if self.matches else 'DIFFERENT'}",
                f"  A: {self.baseline.sha256}",
                f"  B: {self.candidate.sha256}",
                *(
                    f"  {a.name}: A={a.coverage} B={b.coverage} "
                    f"{'MATCH' if a == b else 'DIFFERENT'}"
                    for a, b in zip(self.baseline.tables, self.candidate.tables, strict=True)
                ),
            ]
        )


class _Coverage:
    """Check completeness of enabled producers, without recalculating risk."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        *,
        config: dict,
        days: int,
        original_agents: int,
        total_agents: int,
    ) -> None:
        self.days = days
        self.original_agents = original_agents
        self.total_agents = total_agents
        self.var_config = config.get("risk_var") or {}
        self.var = bool(self.var_config.get("enabled", False))
        self.greeks_config = config.get("risk_greeks") or {}
        self.options = {
            row[0]
            for row in connection.execute(
                "SELECT asset_id FROM securities_definition WHERE instrument_class = 'option'"
            ).fetchall()
        }
        self.greeks = bool(self.greeks_config.get("enabled", False) and self.options)
        self.levels = {
            float(x)
            for x in self.var_config.get(
                "confidence_levels", [self.var_config.get("confidence_level", 0.99)]
            )
        }
        self.horizons = set(self.var_config.get("horizons_days", [1]))
        self.positions: set[tuple] = set()
        if self.greeks:
            self.positions = set(
                connection.execute(
                    "SELECT p.day, p.agent_id, p.asset_id FROM eod_agent_positions p "
                    "JOIN securities_definition s ON p.asset_id = s.asset_id "
                    "WHERE s.instrument_class = 'option' AND p.position <> 0 AND p.agent_id < ?",
                    (original_agents,),
                ).fetchall()
            )
        self.calibrations: dict[int, str] = {}
        self.symbols: dict[str, set[str]] = {}
        self.pairs: dict[str, set[tuple[str, str]]] = {}
        self.underlying_ids: set[int] = set()
        self.incomplete_calibration_values: set[str] = set()
        self.greek_inputs: dict[str, set[tuple]] = {}
        self.factor_count = connection.execute(
            "SELECT (SELECT COUNT(*) FROM securities_definition WHERE instrument_class = 'stock') "
            "+ (SELECT COUNT(*) FROM securities_indices)"
        ).fetchone()[0]

    def expected_count(self, table: RiskTable) -> int | None:
        daily = self.days * self.original_agents
        if table.family == "performance":
            return daily
        if table.family == "metrics":
            return daily * 2
        if table.family == "var" and self.var:
            return daily * len(self.levels) * len(self.horizons)
        if table.name == "risk_calibration_history" and self.var:
            return self.days + 1
        if self.greeks:
            if table.family == "option":
                return self.days * len(self.options)
            if table.family == "option_shock":
                return self.days * len(self.options) * len(SPOT_SHOCK_PCTS)
            if table.family == "position":
                return len(self.positions)
            if table.family == "position_shock":
                return len(self.positions) * len(SPOT_SHOCK_PCTS)
        return None

    def required(self, table: RiskTable) -> bool:
        return (
            self.expected_count(table) is not None
            or table.name in {"risk_l2_instrument_statistics", "risk_l2_pair_statistics"}
            or self.var
            and table.family == "calibration"
            or self.greeks
            and table.family == "greek_input"
        )

    def check_row(self, table: RiskTable, row: tuple) -> None:
        key = row[: len(table.keys)]
        values = dict(zip(table.columns, row, strict=True))
        day = values.get("day")
        if "day" in values and not (
            (-1 if table.name == "risk_calibration_history" else 0) <= day < self.days
        ):
            raise RiskReplayError(f"{table.name}: out-of-range day at {key}")
        family = table.family
        if self.required(table) and family not in {"performance", "metrics", "calibration"}:
            if any(value is None for value in row):
                raise RiskReplayError(f"{table.name}: NULL required observation at {key}")
        if family in {"option", "option_shock"}:
            self.underlying_ids.add(values["underlying_id"])
        if family == "var" and self.var:
            if (
                values["confidence_level"] not in self.levels
                or values["horizon_days"] not in self.horizons
                or values["calibration_id"] != self.calibrations.get(day)
            ):
                raise RiskReplayError(f"{table.name}: invalid VaR grid or calibration at {key}")
        elif family == "metrics" and values["pnl_basis"] not in {"APL", "HPL"}:
            raise RiskReplayError(f"{table.name}: unexpected PnL basis at {key}")
        elif family in {"option", "option_shock", "position", "position_shock"} and self.greeks:
            if (
                values["asset_id"] not in self.options
                or (table.scoped and key[:3] not in self.positions)
                or ("shock_pct" in values and values["shock_pct"] not in SPOT_SHOCK_PCTS)
                or values["calibration_id"] != self.greeks_config.get("calibration_id")
            ):
                raise RiskReplayError(
                    f"{table.name}: invalid Greek grid, position or calibration at {key}"
                )
        elif table.name == "risk_calibration_history":
            if any(value is None for value in row):
                raise RiskReplayError(f"{table.name}: missing calibration metadata at {key}")
            self.calibrations[day] = values["calibration_id"]
        elif table.name == "risk_l2_instrument_statistics":
            if any(value is None for value in row):
                self.incomplete_calibration_values.add(values["calibration_id"])
            self.symbols.setdefault(values["calibration_id"], set()).add(values["symbol"])
        elif table.name == "risk_l2_pair_statistics":
            if values["covariance_daily"] is None:
                self.incomplete_calibration_values.add(values["calibration_id"])
            self.pairs.setdefault(values["calibration_id"], set()).add(
                (values["symbol_1"], values["symbol_2"])
            )
        elif family == "greek_input":
            self.greek_inputs.setdefault(table.name, set()).add(key)

    def finish(self) -> None:
        if self.var:
            if len(set(self.calibrations.values())) != self.days + 1:
                raise RiskReplayError(
                    "risk_calibration_history: missing or reused daily calibration"
                )
            for calibration in self.calibrations.values():
                if calibration in self.incomplete_calibration_values:
                    raise RiskReplayError(
                        f"Missing numeric values for daily calibration {calibration}"
                    )
                n = len(self.symbols.get(calibration, set()))
                if n != self.factor_count:
                    raise RiskReplayError(
                        f"risk_l2_instrument_statistics: incomplete factors for {calibration}"
                    )
                symbols = sorted(self.symbols[calibration])
                expected_pairs = {(a, b) for i, a in enumerate(symbols) for b in symbols[i + 1 :]}
                if self.pairs.get(calibration, set()) != expected_pairs:
                    raise RiskReplayError(
                        f"risk_l2_pair_statistics: incomplete covariance for {calibration}"
                    )
        if self.greeks:
            ident = self.greeks_config.get("calibration_id")
            for table, field in (
                ("risk_greeks_short_rates", "short_rates"),
                ("risk_greeks_dividend_yields", "dividend_yields"),
            ):
                expected = {(ident, str(key).upper()) for key in self.greeks_config.get(field, {})}
                if not expected or not expected.issubset(self.greek_inputs.get(table, set())):
                    raise RiskReplayError(f"{table}: incomplete Greek calibration {ident}")
            # One volatility per distinct underlying; the writer uses only the
            # option underlyings, unlike the potentially broader rate/yield config.
            symbols = {
                key[1]
                for key in self.greek_inputs.get("risk_greeks_volatilities", set())
                if key[0] == ident
            }
            if (
                not self.underlying_ids
                or len(symbols) != len(self.underlying_ids)
                or not symbols.issubset(self.symbols.get(ident, set()))
                or not symbols.issubset(
                    str(key).upper() for key in self.greeks_config.get("dividend_yields", {})
                )
            ):
                raise RiskReplayError(
                    f"risk_greeks_volatilities: incomplete Greek calibration {ident}"
                )


class RiskReplay:
    """Canonical snapshots and first-difference diagnostics for completed runs."""

    @staticmethod
    def _canonical(value: Any) -> Any:
        if isinstance(value, float):
            if not isfinite(value):
                raise RiskReplayError("Nonfinite risk value")
            return 0.0 if value == 0 else value
        if isinstance(value, date):
            return value.isoformat()
        return value

    @staticmethod
    def _encoded(value: Any) -> bytes:
        return (
            json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")

    @classmethod
    def fingerprint(
        cls,
        connection: duckdb.DuckDBPyConnection,
        *,
        config: dict,
        days: int,
        original_agents: int,
        total_agents: int,
    ) -> RiskFingerprint:
        if not 0 < original_agents <= total_agents or days <= 0:
            raise RiskReplayError("Invalid risk replay scope")
        coverage = _Coverage(
            connection,
            config=config,
            days=days,
            original_agents=original_agents,
            total_agents=total_agents,
        )
        existing = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
        results = []
        for table in RISK_TABLES:
            result = cls._fingerprint_table(connection, table, coverage, existing)
            results.append(result)
        coverage.finish()
        digest = sha256(b"daedalus-risk-replay-v1\n")
        for result in results:
            digest.update(cls._encoded((result.name, result.rows, result.sha256)))
        return RiskFingerprint(digest.hexdigest(), tuple(results))

    @classmethod
    def _fingerprint_table(
        cls,
        connection: duckdb.DuckDBPyConnection,
        table: RiskTable,
        coverage: _Coverage,
        existing: set[str],
    ) -> RiskTableFingerprint:
        digest = sha256(b"daedalus-risk-table-v1\n")
        digest.update(cls._encoded(table.name))
        required = coverage.required(table)
        if table.name not in existing:
            if required:
                raise RiskReplayError(f"{table.name}: required risk table missing")
            digest.update(cls._encoded(None))
            return RiskTableFingerprint(table.name, None, 0, digest.hexdigest())
        schema = tuple(
            sorted(
                (row[1], row[2])
                for row in connection.execute(f"PRAGMA table_info('{table.name}')").fetchall()
            )
        )
        digest.update(cls._encoded(schema))
        types = table.column_types
        if any(types.get(name) != dtype for name, dtype in schema):
            raise RiskReplayError(f"{table.name}: unexpected risk column types {schema}")
        count = connection.execute(f"SELECT COUNT(*) FROM {table.name}").fetchone()[0]
        if set(dict(schema)) != set(table.columns):
            # Unused legacy Greeks tables have not received their optional
            # extension columns yet. Only accept that known empty layout.
            extensions = {
                "eod_option_greeks": {"calibration_id"},
                "eod_agent_option_greeks": {
                    "calibration_id",
                    "gamma_equivalent",
                    "vega_equivalent",
                    "theta_equivalent",
                    "rho_equivalent",
                },
            }
            if (
                required
                or count
                or set(dict(schema)) != set(table.columns) - extensions.get(table.name, set())
            ):
                raise RiskReplayError(f"{table.name}: unexpected risk table schema {schema}")
            return RiskTableFingerprint(table.name, schema, 0, digest.hexdigest())
        if (
            table.scoped
            and connection.execute(
                f"SELECT COUNT(*) FROM {table.name} WHERE agent_id IS NULL OR agent_id < 0 OR agent_id >= ?",
                (coverage.total_agents,),
            ).fetchone()[0]
        ):
            raise RiskReplayError(f"{table.name}: unknown agent")
        if (
            "day" in table.keys
            and connection.execute(
                f"SELECT COUNT(*) FROM {table.name} WHERE day IS NULL OR day < ? OR day >= ?",
                (-1 if table.name == "risk_calibration_history" else 0, coverage.days),
            ).fetchone()[0]
        ):
            raise RiskReplayError(f"{table.name}: out-of-range day")
        previous = None
        rows = 0
        with closing(connection.cursor()) as cursor:
            cursor.execute(table.query.query, (coverage.original_agents,) if table.scoped else ())
            for row in _rows(cursor, 8192):
                key = row[: len(table.keys)]
                if any(value is None for value in key):
                    raise RiskReplayError(f"{table.name}: NULL logical key {key}")
                if key == previous:
                    raise RiskReplayError(f"{table.name}: duplicate logical key {key}")
                previous = key
                try:
                    digest.update(cls._encoded(tuple(cls._canonical(value) for value in row)))
                except (TypeError, ValueError) as exc:
                    raise RiskReplayError(f"{table.name}: invalid value at {key}: {exc}") from exc
                coverage.check_row(table, row)
                rows += 1
        expected = coverage.expected_count(table)
        if expected is not None and rows != expected:
            raise RiskReplayError(f"{table.name}: expected {expected} rows, found {rows}")
        return RiskTableFingerprint(table.name, schema, rows, digest.hexdigest())

    @classmethod
    def compare(
        cls,
        baseline: duckdb.DuckDBPyConnection,
        candidate: duckdb.DuckDBPyConnection,
        *,
        config: dict,
        days: int,
        original_agents: int,
        candidate_agents: int,
    ) -> RiskComparison:
        snapshots = []
        for label, connection, agents in (
            ("Baseline", baseline, original_agents),
            ("Candidate", candidate, candidate_agents),
        ):
            try:
                snapshots.append(
                    cls.fingerprint(
                        connection,
                        config=config,
                        days=days,
                        original_agents=original_agents,
                        total_agents=agents,
                    )
                )
            except RiskReplayError as exc:
                raise RiskReplayError(f"{label} risk replay invalid: {exc}") from exc
        a, b = snapshots
        differences = []
        for table, left, right in zip(RISK_TABLES, a.tables, b.tables, strict=True):
            if left == right:
                continue
            if left.schema != right.schema:
                difference = Difference(
                    table.name,
                    (),
                    (),
                    "different schema or presence",
                    ("schema",),
                    (left.schema,),
                    (right.schema,),
                )
            else:
                difference = first_difference(
                    baseline,
                    candidate,
                    table.query,
                    original_agents=original_agents,
                    equal=lambda x, y: cls._canonical(x) == cls._canonical(y),
                )
            if difference is None:
                raise RiskReplayError(
                    f"{table.name}: risk fingerprint mismatch without row diagnostic"
                )
            differences.append(difference)
        return RiskComparison(a, b, tuple(differences))
