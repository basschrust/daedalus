"""Replay, independent accounting identities and persisted financial-state checks."""

from __future__ import annotations

import csv
import pickle
import sqlite3
from decimal import Decimal
from unittest.mock import Mock

import pytest

from marketsim.database.portfolio_fingerprint import PersistedPortfolioFingerprint
from marketsim.market.fx_rate_provider import FXRateProvider
from marketsim.portfolio.account import Portfolio
from marketsim.portfolio.fingerprint import PortfolioFingerprint
from marketsim.portfolio.marks import PortfolioMark
from marketsim.portfolio.persistence import PortfolioPersistence
from marketsim.settlement.accounting_checks import AccountingMismatch
from marketsim.settlement.daily import ExpiryBatch, VariationMarginBatch
from marketsim.settlement.engine import SettlementEngine
from marketsim.settlement.execution import ExecutionLeg, SettlementBatch, SettlementTerms
from marketsim.settlement.reconciliation import AccountingReconciliation, AccountingReports


class EodStore:
    """Use actual PortfolioPersistence with a lightweight relational DB-API store.

    This is test support only; the DuckDB repository contract is also tested
    below using the project's existing repository fixture.
    """

    def __init__(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        for table, keys, values, schema in PersistedPortfolioFingerprint.TABLES:
            columns = ["day INTEGER"]
            columns += [f"{name} {'TEXT' if name == 'currency' else 'INTEGER'}" for name in keys]
            columns += [
                f"{name} {'INTEGER' if kind == 'i' else 'REAL'}"
                for name, kind in zip(values, schema, strict=True)
            ]
            self.connection.execute(f"CREATE TABLE {table} ({', '.join(columns)})")
        self.repository = Mock()
        self.repository.connection = self.connection
        methods = (
            ("save_eod_cash", "eod_cash_df"),
            ("save_eod_position", "eod_position_df"),
            ("save_eod_futures_position", "eod_position_df"),
            ("save_eod_futures_value", "eod_futures_value_df"),
            ("save_eod_portfolio_value", "eod_portfolio_value_df"),
        )
        for (method, argument), (table, keys, values, _) in zip(
            methods, PersistedPortfolioFingerprint.TABLES, strict=True
        ):
            getattr(self.repository, method).side_effect = self.writer(
                table=table, columns=("day", *keys, *values), argument=argument
            )

    def writer(self, *, table: str, columns: tuple[str, ...], argument: str):
        def write(**kwargs) -> None:
            rows = [
                tuple(float(v) if isinstance(v, Decimal) else v for v in row)
                for row in kwargs[argument][list(columns)].itertuples(index=False, name=None)
            ]
            placeholders = ",".join("?" for _ in columns)
            self.connection.executemany(
                f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})", rows
            )

        return write

    def persist(self, *, portfolios: dict[int, Portfolio], day: int) -> None:
        for account in portfolios.values():
            PortfolioPersistence.persist(
                portfolio=account, repository=self.repository, logger=Mock(), day=day
            )


KINDS = {1: "stock", 2: "option", 3: "future", 4: "future"}


def make_accounts() -> dict[int, Portfolio]:
    result = {
        identity: Portfolio(agent_id=identity, instrument_classes=KINDS) for identity in (1, 2)
    }
    for account in result.values():
        account.credit_cash(amount=Decimal(100000))
        account.credit_cash(amount=Decimal(10000), currency="EUR")
    return result


def terms(asset: int) -> SettlementTerms:
    return SettlementTerms(
        asset_id=asset,
        instrument_class=KINDS[asset],
        currency="EUR" if asset == 1 else "PLN",
        multiplier=Decimal("1" if asset == 1 else "10" if asset == 2 else "20"),
        margin_rate=Decimal("0.10" if asset >= 3 else "0"),
    )


def execution(
    *, day: int, tick: int, asset: int, trades: tuple
) -> tuple[SettlementBatch, list[dict]]:
    legs, rows = [], []
    for i, (buyer, seller, quantity, price) in enumerate(trades):
        price = Decimal(str(price))
        root = 100000 * day + 1000 * tick + 100 * asset + i * 2
        for identity, side, order, counterparty in (
            (buyer, 1, root, root + 1),
            (seller, -1, root + 1, root),
        ):
            legs.append(
                ExecutionLeg(
                    day=day,
                    tick=tick,
                    asset_id=asset,
                    agent_id=identity,
                    order_id=order,
                    counterparty_order_id=counterparty,
                    side=side,
                    quantity=quantity,
                    price=price,
                )
            )
        rows.append(
            dict(
                day=day,
                time_tick=tick,
                asset_id=asset,
                buy_agent_id=buyer,
                sell_agent_id=seller,
                buy_order_id=root,
                sell_order_id=root + 1,
                quantity=quantity,
                price=float(price),
            )
        )
    return SettlementBatch(day=day, tick=tick, terms=terms(asset), legs=tuple(legs)), rows


def mark(asset: int, price: int | str) -> PortfolioMark:
    contract = terms(asset)
    return PortfolioMark(
        asset_id=asset,
        instrument_class=contract.instrument_class,
        currency=contract.currency,
        multiplier=contract.multiplier,
        price=Decimal(price),
    )


def run_session(*, day: int, portfolios: dict[int, Portfolio], store: EodStore, previous=None):
    for account in portfolios.values():
        account.initialize_session(
            instrument_classes=KINDS if day == 0 else {1: "stock", 4: "future"}
        )
    audit = AccountingReconciliation(day=day, portfolios=portfolios, previous=previous)
    fx = FXRateProvider({(day, "EUR", "PLN"): "4.25"})
    ledgers = {asset: [] for asset in (KINDS if day == 0 else (1, 4))}
    for tick in range(3):
        specifications = {
            1: ((1, 2, 3, 100 + tick),),
            4: ((1, 2, 2, 101 + tick), (2, 1, 1, 110 + tick)),
        }
        if day == 0:
            specifications[2] = ((1, 2, 2, 8), (1, 1, 1, 9))
            # Increasing, partially closing and reversing the position, with
            # multiple fill prices and a nonintegral weighted reference.
            specifications[3] = ((1, 2, 2, 100), (1, 2, 1, 101), (2, 1, 4, 105))
        batches = {}
        for asset, trades in specifications.items():
            batch, rows = execution(day=day, tick=tick, asset=asset, trades=trades)
            batches[asset] = batch
            ledgers[asset].extend(rows)
        audit.verify_exchange(tick=tick, batches=batches, executions=ledgers)
        engine = SettlementEngine(day=day, tick=tick)
        for batch in batches.values():
            engine.settle_batch(batch=batch, portfolios=portfolios)
            audit.record_batch(batch=batch, portfolios=portfolios)
        marks = {asset: mark(asset, 115 + tick if asset != 2 else 12) for asset in ledgers}
        for account in portfolios.values():
            account.record_valuation(current_time=tick, marks=marks, fx_rate_provider=fx)
            audit.record_valuation(portfolio=account, marks=marks, fx_rate_provider=fx, tick=tick)
        audit.finish_tick(tick=tick, portfolios=portfolios)
    expiries = {2: (1, 2), 3: (1, 2)} if day == 0 else {}
    audit.begin_eod(ticks=3, expiries=expiries, portfolios=portfolios, executions=ledgers)
    engine = SettlementEngine(day=day)
    for asset, ids in expiries.items():
        batch = ExpiryBatch(
            day=day,
            terms=terms(asset),
            participant_ids=ids,
            premium=Decimal("12.34") if asset == 2 else None,
            exercise_price=Decimal(115) if asset == 2 else None,
        )
        engine.settle_batch(batch=batch, portfolios=portfolios)
        audit.record_batch(batch=batch, portfolios=portfolios)
    for identity, account in portfolios.items():
        batch = VariationMarginBatch(
            day=day,
            agent_id=identity,
            marks=tuple(
                mark(asset, 119) for asset, quantity in account.futures_position.items() if quantity
            ),
        )
        engine.settle_batch(batch=batch, portfolios=portfolios)
        audit.record_batch(batch=batch, portfolios=portfolios)
    marks = {1: mark(1, 120), 4: mark(4, 119)}
    for account in portfolios.values():
        account.portfolio_value = account.calculate_value(marks=marks, fx_rate_provider=fx)
        account.current_day += 1
        audit.record_valuation(portfolio=account, marks=marks, fx_rate_provider=fx)
    store.persist(portfolios=portfolios, day=day)
    return audit.finish(portfolios=portfolios, connection=store.connection)


def test_two_day_replay_and_checkpoint_roundtrip(tmp_path):
    accounts, store = make_accounts(), EodStore()
    first = run_session(day=0, portfolios=accounts, store=store)
    saved = pickle.dumps((accounts, {0: first}))
    second = run_session(day=1, portfolios=accounts, store=store, previous=first)
    resumed, reports = pickle.loads(saved)
    # The checkpoint's report history survives independent process serialization.
    restarted = EodStore()
    replay = run_session(day=1, portfolios=resumed, store=restarted, previous=reports[0])
    assert replay == second
    assert first.expiry_batches == 2 and second.expiry_batches == 0
    assert first.closing.state_sha256 == second.opening_sha256
    assert first.executions == 24 and second.executions == 9
    assert first.variation_margin_batches == second.variation_margin_batches == 2
    reports[1] = replay
    assert AccountingReports.run_fingerprint(reports=reports) == AccountingReports.run_fingerprint(
        reports={1: second, 0: first}
    )
    AccountingReports.persist(reports=reports, output_dir=tmp_path)
    with (tmp_path / AccountingReports.FILENAME).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["day"] for row in rows] == ["0", "1"]
    assert all(row["status"] == "PASS" for row in rows)
    assert rows[-1]["state_sha256"] == second.closing.state_sha256
    replay_dir = tmp_path / "replay"
    AccountingReports.persist(reports={0: first, 1: second}, output_dir=replay_dir)
    assert AccountingReports.verify_replay(
        baseline=tmp_path / AccountingReports.FILENAME,
        candidate=replay_dir / AccountingReports.FILENAME,
        expected_days=2,
    ) == AccountingReports.run_fingerprint(reports=reports)
    with pytest.raises(AccountingMismatch, match="Incomplete replay coverage"):
        AccountingReports.verify_replay(
            baseline=tmp_path / AccountingReports.FILENAME,
            candidate=replay_dir / AccountingReports.FILENAME,
            expected_days=3,
        )
    report_path = replay_dir / AccountingReports.FILENAME
    report_path.write_text(report_path.read_text().replace(second.trajectory_sha256, "0" * 64))
    with pytest.raises(AccountingMismatch, match="day=1 field=trajectory_sha256"):
        AccountingReports.verify_replay(
            baseline=tmp_path / AccountingReports.FILENAME,
            candidate=report_path,
            expected_days=2,
        )
    store.connection.close()
    restarted.connection.close()


def test_fingerprint_canonical_and_sensitive_to_exact_reference():
    accounts = make_accounts()
    before = PortfolioFingerprint.capture(portfolios=accounts)
    assert before == PortfolioFingerprint.capture(portfolios=dict(reversed(list(accounts.items()))))
    accounts[1].cash = dict(reversed(list(accounts[1].cash.items())))
    accounts[1].cash["PLN"] = Decimal("100000.0000")
    assert before == PortfolioFingerprint.capture(portfolios=accounts)
    accounts[1].futures_value[3]["settlement_price"] = Decimal("0.0000000000000000000000000001")
    after = PortfolioFingerprint.capture(portfolios=accounts)
    assert after.futures_sha256 != before.futures_sha256
    assert after.state_sha256 != before.state_sha256
    assert after.cash_sha256 == before.cash_sha256
    accounts[1].cash["PLN"] = Decimal("NaN")
    with pytest.raises(ValueError, match="Non-finite"):
        PortfolioFingerprint.capture(portfolios=accounts)


@pytest.mark.parametrize(
    "corruption", ["missing", "wrong_price", "wrong_owner", "wrong_quantity", "extra"]
)
def test_exchange_ledger_rejects_mismatched_settlement(corruption):
    accounts = make_accounts()
    audit = AccountingReconciliation(day=0, portfolios=accounts)
    batch, rows = execution(day=0, tick=0, asset=1, trades=((1, 2, 3, 100),))
    batches = {1: batch}
    if corruption == "missing":
        batches = {}
    elif corruption == "wrong_price":
        rows[0]["price"] = 101
    elif corruption == "wrong_owner":
        rows[0]["buy_agent_id"] = 2
    elif corruption == "wrong_quantity":
        rows[0]["quantity"] = 4
    else:
        rows.append(dict(rows[0]))
    with pytest.raises(AccountingMismatch, match="Exchange/settlement mismatch"):
        audit.verify_exchange(tick=0, batches=batches, executions={1: rows})


def test_replay_detects_unauthorized_cash_mutation():
    accounts = make_accounts()
    audit = AccountingReconciliation(day=0, portfolios=accounts)
    batch, rows = execution(day=0, tick=0, asset=1, trades=((1, 2, 3, 100),))
    audit.verify_exchange(tick=0, batches={1: batch}, executions={1: rows})
    SettlementEngine(day=0, tick=0).settle_batch(batch=batch, portfolios=accounts)
    accounts[1].cash["EUR"] += Decimal("0.01")
    with pytest.raises(AccountingMismatch, match="cash"):
        audit.record_batch(batch=batch, portfolios=accounts)


@pytest.mark.parametrize("asset", [1, 3])
def test_independent_equations_catch_shared_production_bug(monkeypatch, asset):
    original = Portfolio.apply_execution

    def faulty(self, *, execution, terms):
        original(self, execution=execution, terms=terms)
        self.cash[terms.currency] += Decimal(1)

    monkeypatch.setattr(Portfolio, "apply_execution", faulty)
    accounts = make_accounts()
    audit = AccountingReconciliation(day=0, portfolios=accounts)
    batch, rows = execution(day=0, tick=0, asset=asset, trades=((1, 2, 3, 100),))
    audit.verify_exchange(tick=0, batches={asset: batch}, executions={asset: rows})
    SettlementEngine(day=0, tick=0).settle_batch(batch=batch, portfolios=accounts)
    # Replay alone would reproduce the same erroneous cash movement.
    with pytest.raises(AccountingMismatch, match="[Cc]ash"):
        audit.record_batch(batch=batch, portfolios=accounts)


@pytest.mark.parametrize("corruption", ["delete", "duplicate", "value", "extra"])
def test_database_readback_detects_corrupted_persistence(corruption):
    accounts, store = make_accounts(), EodStore()
    store.persist(portfolios=accounts, day=0)
    original = PersistedPortfolioFingerprint.reconcile(
        connection=store.connection, day=0, portfolios=accounts
    )
    assert len(original) == 64
    if corruption == "delete":
        store.connection.execute("DELETE FROM eod_agent_cash WHERE agent_id=1 AND currency='EUR'")
    elif corruption == "duplicate":
        store.connection.execute(
            "INSERT INTO eod_agent_positions SELECT * FROM eod_agent_positions LIMIT 1"
        )
    elif corruption == "value":
        store.connection.execute("UPDATE eod_agent_futures_value SET collateral=1 WHERE agent_id=1")
    else:
        store.connection.execute("INSERT INTO eod_agent_portfolio_value VALUES (0,99,0)")
    with pytest.raises(ValueError, match="Accounting persistence"):
        PersistedPortfolioFingerprint.reconcile(
            connection=store.connection, day=0, portfolios=accounts
        )
    store.connection.close()


def test_audit_rejects_incomplete_tick_and_opening_drift():
    accounts, store = make_accounts(), EodStore()
    first = run_session(day=0, portfolios=accounts, store=store)
    accounts[1].cash["PLN"] += Decimal(1)
    with pytest.raises(AccountingMismatch, match="opening financial state"):
        AccountingReconciliation(day=1, portfolios=accounts, previous=first)
    accounts[1].cash["PLN"] -= Decimal(1)
    audit = AccountingReconciliation(day=1, portfolios=accounts, previous=first)
    audit.verify_exchange(tick=0, batches={}, executions={})
    # No valuation at this tick, therefore it cannot close.
    with pytest.raises(AccountingMismatch, match="Incomplete reconciliation"):
        audit.finish_tick(tick=0, portfolios=accounts)
    store.connection.close()


def test_real_duckdb_roundtrip(repository):
    """Use the production repository's exact schemas and persistence writer."""
    accounts = make_accounts()
    for account in accounts.values():
        account.record_futures_fill(
            asset_id=3,
            tick=0,
            quantity=2,
            execution_price=Decimal(100),
            multiplier=Decimal(20),
            rate=Decimal("0.10"),
            currency="PLN",
        )
        account.record_futures_fill(
            asset_id=3,
            tick=0,
            quantity=1,
            execution_price=Decimal(101),
            multiplier=Decimal(20),
            rate=Decimal("0.10"),
            currency="PLN",
        )
        account.record_valuation(
            current_time=0,
            marks={3: mark(3, 110)},
            fx_rate_provider=FXRateProvider({(0, "EUR", "PLN"): "4.25"}),
        )
        PortfolioPersistence.persist(portfolio=account, repository=repository, logger=Mock(), day=0)
    assert (
        len(
            PersistedPortfolioFingerprint.reconcile(
                connection=repository.connection, day=0, portfolios=accounts
            )
        )
        == 64
    )
