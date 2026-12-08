"""Select WIG20 options from Ikaros; report derivative coverage without console spam.

The derivative inventory CSV records every active WIG20 option and future,
including contracts without any recorded prices. An option is eligible for
selection after four observed historical sessions; no trade on the cutoff
itself is required.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

from marketsim.database.ikaros import ikaros_queries
from marketsim.scenarios.wig20_data import futures_history, to_price

# Set only during scenario preparation for a particular run. Never write into a
# shared or generic output directory.
_COVERAGE_DESTINATION: ContextVar[Path | None] = ContextVar(
    "wig20_derivative_coverage_destination", default=None
)


@contextmanager
def derivative_coverage_destination(path: Path | None):
    """Scope derivative diagnostics to one run without changing scenario APIs."""
    token = _COVERAGE_DESTINATION.set(path)
    try:
        yield
    finally:
        _COVERAGE_DESTINATION.reset(token)


COVERAGE_COLUMNS = (
    "derivative_class",
    "symbol",
    "contract_id",
    "expiry_date",
    "observed_sessions",
    "last_price_date",
    "status",
    "reason",
    "selected",
)


def _field(row: pd.Series, *names: str):
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    raise ValueError(f"Missing option metadata field; tried {names}")


def _side(value: object) -> str:
    value = str(value).strip().upper()
    if value in {"C", "CALL", "CE"}:
        return "CALL"
    if value in {"P", "PUT", "PE"}:
        return "PUT"
    raise ValueError(f"Unsupported option side {value!r}")


def _coverage_row(
    *,
    kind: str,
    symbol: str,
    contract_id: object,
    expiry_date: object,
    observed_sessions: int = 0,
    last_price_date: object = "",
    status: str = "missing_prices",
    reason: str = "",
    selected: bool = False,
) -> dict:
    return {
        "derivative_class": kind,
        "symbol": symbol,
        "contract_id": str(contract_id),
        "expiry_date": str(expiry_date) if expiry_date is not None else "",
        "observed_sessions": observed_sessions,
        "last_price_date": str(last_price_date) if last_price_date is not None else "",
        "status": status,
        "reason": reason,
        "selected": selected,
    }


def _summarize_coverage(rows: list[dict]) -> None:
    """Print per-class counts; save details only if a run owns the destination."""
    output_file = _COVERAGE_DESTINATION.get()
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COVERAGE_COLUMNS).to_csv(output_file, index=False)
    print("WIG20 derivatives (registered / with prices / eligible / selected):")
    for kind in ("FUTURE", "CALL", "PUT", "OPTION_UNKNOWN"):
        subset = [row for row in rows if row["derivative_class"] == kind]
        if not subset and kind == "OPTION_UNKNOWN":
            continue
        registered = len(subset)
        downloaded = sum(row["observed_sessions"] > 0 for row in subset)
        eligible = sum(row["status"] in {"eligible", "selected"} for row in subset)
        selected = sum(bool(row["selected"]) for row in subset)
        print(f"  {kind:14} {registered:3} / {downloaded:3} / {eligible:3} / {selected:3}")
    if output_file is not None:
        print(f"  Detailed coverage: {output_file}")


def select_options(
    conn,
    cutoff: date,
    simulation_dates: list[date],
    index_level: object,
    count: int | None = 4,
    lookback_sessions: int = 252,
) -> list[dict]:
    """Select liquid near-ATM options; write complete availability inventory.

    'With prices' means at least one real recorded session, not a downloaded
    contract-registry row. 'Eligible' means >=4 option sessions, independently
    of the simulation count. Futures are eligible when history is available;
    their actual scenario selection is handled by the WIG20 preparer.
    """
    if count is not None and count <= 0:
        return []
    if not simulation_dates:
        raise ValueError("Option selection requires simulation dates")

    coverage: list[dict] = []
    # Lightweight option-selection fixtures do not expose a database cursor.
    # In real preparation include futures in the inventory as well.
    futures = (
        ikaros_queries.fetch_wig20_futures_contracts(conn, cutoff)
        if hasattr(conn, "cursor")
        else pd.DataFrame(columns=["contract_id"])
    )
    futures = futures.drop_duplicates(subset=["contract_id"])
    # The scenario preparer selects nearest-expiry futures in this order.
    for _, row in futures.iterrows():
        symbol = str(row.get("symbol", row["contract_id"]))
        contract_id = row["contract_id"]
        try:
            history = futures_history(conn, contract_id, cutoff, lookback_sessions)
            observed = len(history)
            latest = pd.Timestamp(history["date"].max()).date() if observed else ""
            status = "selected" if observed > 0 else "missing_prices"
            reason = ""
        except (ValueError, TypeError, KeyError) as exc:
            observed, latest, status, reason = 0, "", "missing_prices", str(exc)
        coverage.append(
            _coverage_row(
                kind="FUTURE",
                symbol=symbol,
                contract_id=contract_id,
                expiry_date=row.get("expiry_date", ""),
                observed_sessions=observed,
                last_price_date=latest,
                status=status,
                reason=reason,
                selected=(observed > 0),
            )
        )

    contracts = ikaros_queries.fetch_wig20_option_contracts(conn, cutoff)
    contracts = contracts.drop_duplicates(subset=["contract_id"])
    candidates: list[dict] = []
    for _, row in contracts.iterrows():
        contract_id = row["contract_id"]
        symbol = str(row.get("symbol", contract_id))
        side: str | None = None
        record = _coverage_row(
            kind="OPTION_UNKNOWN",
            symbol=symbol,
            contract_id=contract_id,
            expiry_date=row.get("expiry_date", ""),
        )
        coverage.append(record)
        try:
            side = _side(_field(row, "option_side", "call_put", "option_type", "put_call"))
            record["derivative_class"] = side
            strike = to_price(_field(row, "strike", "strike_price", "exercise_price"))
            expiry = pd.Timestamp(_field(row, "expiry_date", "expiration_date")).date()
            if expiry <= cutoff:
                record.update(status="expired", reason="Expiry not after cutoff")
                continue
            multiplier = float(_field(row, "multiplier", "contract_multiplier"))
            if multiplier <= 0:
                raise ValueError("Invalid multiplier")

            history = futures_history(conn, contract_id, cutoff, lookback_sessions)
            history = history.drop_duplicates("date").sort_values("date")
            observed = len(history)
            last_observation = pd.Timestamp(history["date"].max()).date() if observed else ""
            record.update(observed_sessions=observed, last_price_date=str(last_observation))
            if observed < 4:
                record.update(
                    status="insufficient_history",
                    reason=f"Only {observed} observed price sessions (minimum 4)",
                )
                continue
            if last_observation > cutoff:
                raise ValueError(f"History extends past cutoff: {last_observation}")
            liquidity = float(history["volume"].tail(20).sum())
            record.update(status="eligible", reason="")
            candidates.append(
                {
                    "symbol": symbol,
                    "strike": strike,
                    "side": side,
                    "expiry_date": expiry,
                    "multiplier": multiplier,
                    "history": history,
                    "moneyness": abs(float(strike / Decimal(str(index_level))) - 1),
                    "liquidity": liquidity,
                }
            )
        except (ValueError, TypeError, KeyError) as exc:
            # Missing history is an availability observation, not an instrument defect.
            record["status"] = (
                "missing_prices" if "No historical prices" in str(exc) else "invalid_metadata"
            )
            record["reason"] = str(exc).replace("futures contract", "derivative contract")

    if not candidates:
        _summarize_coverage(coverage)
        if contracts.empty:
            raise ValueError(
                "Ikaros returned no WIG20 option contracts active at the historical cutoff "
                f"{cutoff}; requested {count} options."
            )
        raise ValueError(
            "No WIG20 options qualified (minimum four observed sessions); "
            "see the run-specific derivative coverage CSV if a run was requested."
        )

    horizon_end = simulation_dates[-1]
    if count is None:
        candidates.sort(
            key=lambda c: (c["expiry_date"], c["moneyness"], -c["liquidity"], c["symbol"])
        )
        selected = candidates
        selected_symbols = {c["symbol"] for c in selected}
    else:

        def selection_order(candidate: dict) -> tuple:
            expiry = candidate["expiry_date"]
            if expiry > horizon_end:
                return (0, candidate["moneyness"], -candidate["liquidity"], expiry.toordinal())
            return (1, -expiry.toordinal(), candidate["moneyness"], -candidate["liquidity"])

        candidates.sort(key=selection_order)
        selected: list[dict] = []
        selected_symbols: set[str] = set()
        for side in ("CALL", "PUT"):
            if len(selected) >= count:
                break
            match = next(
                (
                    c
                    for c in candidates
                    if c["side"] == side and c["symbol"] not in selected_symbols
                ),
                None,
            )
            if match is not None:
                selected.append(match)
                selected_symbols.add(match["symbol"])
        for candidate in candidates:
            if len(selected) >= count:
                break
            if candidate["symbol"] not in selected_symbols:
                selected.append(candidate)
                selected_symbols.add(candidate["symbol"])

    for record in coverage:
        if record["derivative_class"] in {"CALL", "PUT"} and record["symbol"] in selected_symbols:
            record.update(status="selected", selected=True)
    _summarize_coverage(coverage)
    full_horizon = sum(c["expiry_date"] > horizon_end for c in selected)
    print(
        f"Selected {len(selected)} WIG20 options "
        f"(requested {count if count is not None else 'all eligible'}); "
        f"{full_horizon} survive all {len(simulation_dates)} simulation sessions"
    )
    return selected
