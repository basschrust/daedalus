"""Opt-in accounting reconciliation and deterministic settlement replay.

Each session starts with detached copies of authoritative portfolios. Reapply
only completed settlement batches and valuation inputs through the existing
engine. Independent identities and exchange-ledger checks supplement replay,
which alone cannot detect an accounting bug shared by both executions.
"""

from __future__ import annotations

import copy
import csv
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from marketsim.database.portfolio_fingerprint import PersistedPortfolioFingerprint
from marketsim.portfolio.fingerprint import FinancialFingerprint, PortfolioFingerprint
from marketsim.settlement.accounting_checks import (
    AccountingChecks,
    AccountingMismatch,
    AccountState,
)
from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import SettlementBatch

if TYPE_CHECKING:
    from marketsim.market.fx_rate_provider import FXRateProvider
    from marketsim.portfolio.account import Portfolio
    from marketsim.portfolio.marks import PortfolioMark


@dataclass(frozen=True, slots=True)
class AccountingReport:
    day: int
    participants: int
    ticks: int
    executions: int
    execution_batches: int
    expiry_batches: int
    variation_margin_batches: int
    opening_sha256: str
    closing: FinancialFingerprint
    trajectory_sha256: str
    persisted_sha256: str

    def as_row(self) -> dict:
        row = asdict(self)
        row.update(row.pop("closing"))
        row["version"] = PortfolioFingerprint.VERSION
        row["status"] = "PASS"
        return row


class AccountingReports:
    """Only completed, small reports survive checkpoint serialization."""

    FILENAME = "accounting_reconciliation.csv"

    @classmethod
    def persist(cls, *, reports: Mapping[int, AccountingReport], output_dir: Path | str) -> None:
        rows = [report.as_row() for _, report in sorted(reports.items())]
        if not rows:
            return
        path = Path(output_dir) / cls.FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)

    @staticmethod
    def run_fingerprint(*, reports: Mapping[int, AccountingReport]) -> str:
        # Include the exact opening and closing state of every audited session,
        # with its logical day. A partial audit is not a full-run fingerprint.
        return PortfolioFingerprint.digest(
            domain="run",
            rows=[
                [
                    day,
                    report.opening_sha256,
                    report.closing.state_sha256,
                    report.trajectory_sha256,
                    report.persisted_sha256,
                ]
                for day, report in sorted(reports.items())
            ],
        )

    @classmethod
    def _read_rows(cls, *, path: Path | str) -> dict[int, dict[str, str]]:
        required = {field.name for field in fields(AccountingReport)} - {"closing"}
        required.update(field.name for field in fields(FinancialFingerprint))
        required.update(("version", "status"))
        result = {}
        with Path(path).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or ()) != required or len(reader.fieldnames or ()) != len(
                required
            ):
                raise AccountingMismatch(f"Incompatible accounting report schema: {path}")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise AccountingMismatch(f"Malformed accounting report row: {path}")
                if row["version"] != PortfolioFingerprint.VERSION or row["status"] != "PASS":
                    raise AccountingMismatch(
                        f"Incompatible or unsuccessful accounting report: {path}"
                    )
                day = int(row["day"])
                if day < 0 or day in result:
                    raise AccountingMismatch(
                        f"Duplicate or invalid accounting report day={day}: {path}"
                    )
                for key, value in row.items():
                    if key.endswith("_sha256") and (
                        len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
                    ):
                        raise AccountingMismatch(
                            f"Invalid fingerprint day={day} field={key}: {path}"
                        )
                result[day] = row
        return result

    @classmethod
    def verify_replay(
        cls, *, baseline: Path | str, candidate: Path | str, expected_days: int | None = None
    ) -> str:
        """Require equal complete audited sessions; report the first divergent field."""
        left = cls._read_rows(path=baseline)
        right = cls._read_rows(path=candidate)
        days = len(left) if expected_days is None else expected_days
        if type(days) is not int or days <= 0:
            raise ValueError("Replay comparison requires a positive number of sessions")
        if set(left) != set(range(days)) or set(right) != set(range(days)):
            raise AccountingMismatch(
                f"Incomplete replay coverage: expected days 0..{days - 1}, "
                f"baseline={sorted(left)}, candidate={sorted(right)}"
            )
        for day in range(days):
            for key, value in left[day].items():
                if value != right[day][key]:
                    raise AccountingMismatch(
                        f"Deterministic replay mismatch day={day} field={key}: "
                        f"baseline={value}, candidate={right[day][key]}"
                    )
        return PortfolioFingerprint.digest(
            domain="run",
            rows=[
                [
                    day,
                    row["opening_sha256"],
                    row["state_sha256"],
                    row["trajectory_sha256"],
                    row["persisted_sha256"],
                ]
                for day, row in sorted(left.items())
            ],
        )


class AccountingReconciliation:
    ENV_VAR = "RECONCILE_ACCOUNTING"
    _HISTORIES = (
        "position_history",
        "futures_position_history",
        "futures_value_history",
        "portfolio_value_history",
        "cash_history",
        "trade_history",
    )

    @classmethod
    def enabled(cls) -> bool:
        raw = os.environ.get(cls.ENV_VAR, "false").strip().lower()
        if raw not in {"1", "true", "yes", "on", "0", "false", "no", "off", ""}:
            raise ValueError(f"{cls.ENV_VAR} must be a boolean")
        return raw in {"1", "true", "yes", "on"}

    def __init__(
        self,
        *,
        day: int,
        portfolios: Mapping[int, Portfolio],
        previous: AccountingReport | None = None,
    ) -> None:
        self.day = day
        self._accounts = {
            identity: copy.deepcopy(account) for identity, account in portfolios.items()
        }
        for identity, account in self._accounts.items():
            if identity != account.agent_id or account.current_day != day:
                raise AccountingMismatch(f"Invalid opening portfolio day={day} agent={identity}")
        self.opening = PortfolioFingerprint.capture(portfolios=self._accounts)
        if previous is not None and (previous.day != day - 1 or previous.closing != self.opening):
            raise AccountingMismatch(
                f"Day {day}: opening financial state differs from previous EoD"
            )
        self._trajectory = PortfolioFingerprint.digest(
            domain="opening", rows=[day, self.opening.state_sha256]
        )
        self._next_tick = 0
        self._expected_batches: dict[int, SettlementBatch] | None = None
        self._applied_batches: set[int] = set()
        self._valued: set[int] = set()
        self._offsets: dict[int, int] = {}
        self._engine: SettlementEngine | None = None
        self._expected_expiries: dict[int, tuple[int, ...]] | None = None
        self._expiries: set[int] = set()
        self._margins: set[int] = set()
        self._eod_valued: set[int] = set()
        self._execution_count = 0
        self._batch_count = 0
        self._closed = False

    @staticmethod
    def _legs_from_rows(*, day: int, tick: int, asset_id: int, rows: Sequence[dict]) -> Counter:
        result: Counter = Counter()
        for row in rows:
            if (row["day"], row["time_tick"], row["asset_id"]) != (day, tick, asset_id):
                raise AccountingMismatch(
                    f"Exchange ledger coordinates mismatch day={day} tick={tick} asset={asset_id}"
                )
            for own, peer, side in (("buy", "sell", 1), ("sell", "buy", -1)):
                # The canonical audit already stores execution prices as DOUBLE.
                result[
                    (
                        row[f"{own}_agent_id"],
                        row[f"{own}_order_id"],
                        row[f"{peer}_order_id"],
                        side,
                        row["quantity"],
                        float(row["price"]),
                    )
                ] += 1
        return result

    def verify_exchange(
        self,
        *,
        tick: int,
        batches: Mapping[int, SettlementBatch],
        executions: Mapping[int, Sequence[dict]],
    ) -> None:
        """Match every newly recorded execution against both detached fill legs.

        Use the exchange's existing one-row-per-match ledger, consuming only
        its new tail. No second persistent order/execution database is needed.
        """
        if (
            self._closed
            or self._expected_expiries is not None
            or tick != self._next_tick
            or self._expected_batches is not None
        ):
            raise AccountingMismatch(f"Invalid reconciliation tick day={self.day} tick={tick}")
        if not batches.keys() <= executions.keys() or not self._offsets.keys() <= executions.keys():
            raise AccountingMismatch(f"Missing exchange audit market day={self.day} tick={tick}")
        for asset, rows in executions.items():
            start = self._offsets.get(asset, 0)
            if len(rows) < start:
                raise AccountingMismatch(
                    f"Exchange ledger truncated day={self.day} tick={tick} asset={asset}"
                )
            new = rows[start:]
            expected = self._legs_from_rows(day=self.day, tick=tick, asset_id=asset, rows=new)
            batch = batches.get(asset)
            actual: Counter = Counter()
            if batch is not None:
                if (batch.day, batch.tick, batch.terms.asset_id) != (self.day, tick, asset):
                    raise AccountingMismatch(
                        f"Settlement batch coordinates mismatch day={self.day} tick={tick} asset={asset}"
                    )
                actual.update(
                    (
                        leg.agent_id,
                        leg.order_id,
                        leg.counterparty_order_id,
                        leg.side,
                        leg.quantity,
                        float(leg.price),
                    )
                    for leg in batch.legs
                )
            if actual != expected:
                raise AccountingMismatch(
                    f"Exchange/settlement mismatch day={self.day} tick={tick} asset={asset}: "
                    f"missing={list((expected - actual).items())[:3]!r}; "
                    f"extra={list((actual - expected).items())[:3]!r}"
                )
            self._offsets[asset] = len(rows)
            self._execution_count += len(new)
        self._expected_batches = dict(batches)
        self._applied_batches.clear()
        self._valued.clear()
        self._engine = SettlementEngine(day=self.day, tick=tick)

    def record_batch(
        self,
        *,
        batch: SettlementBatch | ExpiryBatch | VariationMarginBatch,
        portfolios: Mapping[int, Portfolio],
    ) -> None:
        """Replay an already-applied production batch and compare its recipients."""
        if self._closed or self._engine is None or batch.day != self.day:
            raise AccountingMismatch("Accounting replay outside an open settlement phase")
        legs_by_agent: dict = defaultdict(list)
        if type(batch) is SettlementBatch:
            asset = batch.terms.asset_id
            if (
                self._expected_batches is None
                or asset in self._applied_batches
                or self._expected_batches.get(asset) != batch
            ):
                raise AccountingMismatch(f"Unexpected or repeated execution batch asset={asset}")
            for leg in batch.legs:
                legs_by_agent[leg.agent_id].append(leg)
            identities = tuple(legs_by_agent)
        elif type(batch) is ExpiryBatch:
            asset = batch.terms.asset_id
            if (
                self._expected_expiries is None
                or asset in self._expiries
                or self._margins
                or self._expected_expiries.get(asset) != batch.participant_ids
            ):
                raise AccountingMismatch(f"Unexpected or repeated expiry asset={asset}")
            identities = batch.participant_ids
        elif type(batch) is VariationMarginBatch:
            if (
                self._expected_expiries is None
                or self._expiries != self._expected_expiries.keys()
                or batch.agent_id in self._margins
            ):
                raise AccountingMismatch(f"Unexpected variation margin agent={batch.agent_id}")
            identities = (batch.agent_id,)
        else:
            raise TypeError("Unknown reconciliation batch")
        before = {
            identity: AccountState.capture(portfolio=self._accounts[identity])
            for identity in identities
        }
        self._engine.settle_batch(batch=batch, portfolios=self._accounts)
        for identity in identities:
            expected = AccountState.capture(portfolio=self._accounts[identity])
            actual = AccountState.capture(portfolio=portfolios[identity])
            context = f"Settlement replay day={self.day} batch={type(batch).__name__}"
            actual.require_equal(expected=expected, context=context)
            if type(batch) is SettlementBatch:
                AccountingChecks.execution(
                    batch=batch, legs=legs_by_agent[identity], before=before[identity], after=actual
                )
            elif type(batch) is ExpiryBatch:
                AccountingChecks.expiry(batch=batch, before=before[identity], after=actual)
            else:
                AccountingChecks.margin(batch=batch, before=before[identity], after=actual)
        if type(batch) is SettlementBatch:
            self._applied_batches.add(batch.terms.asset_id)
            self._batch_count += 1
        elif type(batch) is ExpiryBatch:
            self._expiries.add(batch.terms.asset_id)
        else:
            self._margins.add(batch.agent_id)

    def record_valuation(
        self,
        *,
        portfolio: Portfolio,
        marks: Mapping[int, PortfolioMark],
        fx_rate_provider: FXRateProvider,
        tick: int | None = None,
    ) -> None:
        identity = portfolio.agent_id
        shadow = self._accounts[identity]
        if self._closed:
            raise AccountingMismatch("Valuation after reconciliation completed")
        if tick is not None:
            if (
                self._expected_batches is None
                or self._applied_batches != self._expected_batches.keys()
                or tick != self._next_tick
                or identity in self._valued
            ):
                raise AccountingMismatch(
                    f"Invalid tick valuation day={self.day} tick={tick} agent={identity}"
                )
            shadow.record_valuation(
                current_time=tick, marks=marks, fx_rate_provider=fx_rate_provider
            )
            self._valued.add(identity)
        else:
            if (
                self._expected_expiries is None
                or self._expiries != self._expected_expiries.keys()
                or self._margins != self._accounts.keys()
                or identity in self._eod_valued
            ):
                raise AccountingMismatch(f"Invalid EoD valuation day={self.day} agent={identity}")
            shadow.portfolio_value = shadow.calculate_value(
                marks=marks, fx_rate_provider=fx_rate_provider, day=self.day
            )
            shadow.current_day += 1
            self._eod_valued.add(identity)
        actual = AccountState.capture(portfolio=portfolio)
        actual.require_equal(
            expected=AccountState.capture(portfolio=shadow),
            context=f"Valuation replay day={self.day} tick={tick}",
        )
        AccountingChecks.valuation(
            state=actual,
            marks=marks,
            fx_rate_provider=fx_rate_provider,
            day=self.day,
            intraday=tick is not None,
        )
        if tick is not None:
            for field in self._HISTORIES:
                if getattr(portfolio, field).get(tick) != getattr(shadow, field).get(tick):
                    raise AccountingMismatch(
                        f"History replay day={self.day} tick={tick} agent={identity} field={field}"
                    )

    def finish_tick(self, *, tick: int, portfolios: Mapping[int, Portfolio]) -> None:
        if (
            tick != self._next_tick
            or self._expected_batches is None
            or self._applied_batches != self._expected_batches.keys()
            or self._valued != self._accounts.keys()
        ):
            raise AccountingMismatch(f"Incomplete reconciliation day={self.day} tick={tick}")
        # Compare all accounts (including participants without executions).
        actual = PortfolioFingerprint.capture(portfolios=portfolios)
        expected = PortfolioFingerprint.capture(portfolios=self._accounts)
        if actual != expected:
            raise AccountingMismatch(
                f"Tick financial fingerprint mismatch day={self.day} tick={tick}"
            )
        self._trajectory = PortfolioFingerprint.digest(
            domain="tick", rows=[self._trajectory, self.day, tick, actual.state_sha256]
        )
        self._next_tick += 1
        self._expected_batches = None
        self._engine = None

    def begin_eod(
        self,
        *,
        ticks: int,
        expiries: Mapping[int, tuple[int, ...]],
        portfolios: Mapping[int, Portfolio],
        executions: Mapping[int, Sequence[dict]],
    ) -> None:
        if (
            self._closed
            or self._expected_batches is not None
            or self._expected_expiries is not None
            or ticks != self._next_tick
        ):
            raise AccountingMismatch(f"Cannot start EoD reconciliation day={self.day}")
        if PortfolioFingerprint.capture(portfolios=portfolios) != PortfolioFingerprint.capture(
            portfolios=self._accounts
        ):
            raise AccountingMismatch(
                f"Financial mutation between final tick and EoD day={self.day}"
            )
        if {asset: len(rows) for asset, rows in executions.items()} != self._offsets:
            raise AccountingMismatch(f"Exchange ledger changed after final tick day={self.day}")
        self._expected_expiries = dict(expiries)
        self._engine = SettlementEngine(day=self.day)

    def finish(self, *, portfolios: Mapping[int, Portfolio], connection: Any) -> AccountingReport:
        if (
            self._closed
            or self._expected_expiries is None
            or self._expiries != self._expected_expiries.keys()
            or self._margins != self._accounts.keys()
            or self._eod_valued != self._accounts.keys()
        ):
            raise AccountingMismatch(f"Incomplete EoD reconciliation day={self.day}")
        if portfolios.keys() != self._accounts.keys():
            raise AccountingMismatch(f"Participant registry changed during session day={self.day}")
        for identity, account in portfolios.items():
            shadow = self._accounts[identity]
            AccountState.capture(portfolio=account).require_equal(
                expected=AccountState.capture(portfolio=shadow),
                context=f"EoD replay day={self.day}",
            )
            for field in self._HISTORIES:
                if getattr(account, field) != getattr(shadow, field):
                    raise AccountingMismatch(
                        f"EoD history replay day={self.day} agent={identity} field={field}"
                    )
            for asset in self._expiries:
                if (
                    account.position.get(asset, 0)
                    or account.futures_position.get(asset, 0)
                    or asset in account.futures_value
                ):
                    raise AccountingMismatch(
                        f"Residual expired holding day={self.day} agent={identity} asset={asset}"
                    )
        closing = PortfolioFingerprint.capture(portfolios=portfolios)
        stored = PersistedPortfolioFingerprint.reconcile(
            connection=connection, day=self.day, portfolios=portfolios
        )
        report = AccountingReport(
            day=self.day,
            participants=len(portfolios),
            ticks=self._next_tick,
            executions=self._execution_count,
            execution_batches=self._batch_count,
            expiry_batches=len(self._expiries),
            variation_margin_batches=len(self._margins),
            opening_sha256=self.opening.state_sha256,
            closing=closing,
            trajectory_sha256=self._trajectory,
            persisted_sha256=stored,
        )
        self._closed = True
        return report
