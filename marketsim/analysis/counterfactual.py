"""Validate paired completed Daedalus experiments, without rerunning trading.

This is intentionally conservative: same resolved market configuration,
original agent groups, source/dependencies, calendar and frozen history.
Only appended global groups are permitted in passive and treatment modes.
No database updates, checkpoint unpickling or consumption of RNG state.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import yaml

from marketsim.database.counterfactual_queries import (
    AGENT_TABLES,
    FUNDAMENTAL_TABLE,
    MARKET_TABLES,
    REPLAY_TABLES,
    Difference,
    added_agent_activity,
    first_difference,
    has_fundamentals,
    open_run_database,
    validate_recorded_actors,
)
from marketsim.database.market_fingerprint import (
    LedgerFingerprint,
    MarketFingerprint,
    fingerprint_market_outcomes,
)
from marketsim.database.risk_replay import RiskComparison, RiskFingerprint, RiskReplay
from marketsim.settlement.reconciliation import AccountingReports
from marketsim.utils.distributed_ids import StableIdPlan, agent_group_keys, plan_from_scenario

Mode = Literal["replay", "passive", "treatment"]
Fingerprint = MarketFingerprint | LedgerFingerprint
_LABELS = ("OHLCV", "Executions", "Orders")


class CounterfactualError(ValueError):
    """The runs are not valid inputs for this controlled comparison."""


@dataclass(frozen=True)
class _Run:
    directory: Path
    database: Path
    config: dict
    plan: StableIdPlan
    manifest: dict
    history_sha256: str | None
    agent_groups: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    mode: Mode
    baseline: Path
    candidate: Path
    status: str
    original_agents: int
    added_agents: int
    days: int
    baseline_hashes: tuple[Fingerprint, ...]
    candidate_hashes: tuple[Fingerprint, ...]
    differences: tuple[Difference, ...]
    added_orders: int
    added_executions: int
    accounting_checked: bool
    fundamental_checked: bool
    accounting_sha256: str | None = None
    risk: RiskComparison | None = None

    @property
    def matches(self) -> tuple[bool, ...]:
        return tuple(
            a == b for a, b in zip(self.baseline_hashes, self.candidate_hashes, strict=True)
        )

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    def __str__(self) -> str:
        lines = [
            f"Counterfactual {self.mode.upper()}: {self.status}",
            f"Baseline: {self.baseline}",
            f"Candidate: {self.candidate}",
            f"Days={self.days} | original_agents={self.original_agents} | "
            f"added_agents={self.added_agents}",
        ]
        for name, a, b, same in zip(
            _LABELS, self.baseline_hashes, self.candidate_hashes, self.matches, strict=True
        ):
            lines.extend(
                [
                    f"{name}: {'MATCH' if same else 'DIFFERENT'}",
                    f"  A: {a.sha256}",
                    f"  B: {b.sha256}",
                ]
            )
        lines.append(
            f"Appended-agent submissions={self.added_orders} | executions={self.added_executions}"
        )
        lines.append(
            "Hidden fundamental path: " + ("MATCH" if self.fundamental_checked else "not recorded")
        )
        if self.accounting_checked:
            differences = [d for d in self.differences if d.table in {t.name for t in AGENT_TABLES}]
            lines.append(
                f"Original-agent EOD accounting: {'DIFFERENT' if differences else 'MATCH'}"
            )
        if self.accounting_sha256 is not None:
            lines.append(f"Full accounting replay: {self.accounting_sha256}")
        if self.risk is not None:
            lines.append(str(self.risk))
        if self.differences:
            lines.append("First differing row in each divergent table (day/tick order):")
            lines.extend(f"  {difference}" for difference in self.differences)
        if self.mode == "treatment":
            lines.append("Observed paired difference, not a statistical or causal verdict.")
        return "\n".join(lines)


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise CounterfactualError(f"{label} must be a mapping")
    return value


def _json(path: Path) -> dict:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def _read_run(directory: Path | str) -> _Run:
    directory = Path(directory).resolve()
    try:
        if (directory / "report_snapshot.json").exists():
            raise CounterfactualError("Use a completed simulation, not a report snapshot")
        checkpoints = directory / "checkpoints"
        pointer = _json(checkpoints / "checkpoint_latest.json")
        days = pointer.get("next_day")
        if type(days) is not int or days <= 0 or pointer.get("status") != "complete":
            raise CounterfactualError("Run must have a completed terminal EOD checkpoint")
        expected_name = f"day_{days:04d}"
        if pointer.get("checkpoint") != expected_name:
            raise CounterfactualError("Invalid terminal checkpoint pointer")
        checkpoint = checkpoints / expected_name
        manifest = _json(checkpoint / "manifest.json")
        if (
            manifest.get("format") != 1
            or manifest.get("boundary") != "after_eod_before_sod"
            or manifest.get("next_day") != days
            or manifest.get("total_days") != days
        ):
            raise CounterfactualError("Terminal checkpoint manifest disagrees with pointer")
        for key in ("source_sha256", "python", "packages", "db_sha256"):
            if not manifest.get(key):
                raise CounterfactualError(f"Missing checkpoint provenance: {key}")
        database = checkpoint / "daedalus.duckdb"
        if _hash_file(database) != manifest["db_sha256"]:
            raise CounterfactualError("Terminal checkpoint database checksum mismatch")
        config = _mapping(
            yaml.safe_load((directory / "market_structure.yaml").read_text(encoding="utf-8")),
            "Resolved scenario",
        )
        config.pop("output_dir", None)
        if config.get("days", 1) != days:
            raise CounterfactualError("Resolved scenario duration differs from terminal EOD")
        seed = config.get("seed", 67)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise CounterfactualError("Invalid scenario seed")
        if (config.get("database") or {}).get("driver", "duckdb") != "duckdb":
            raise CounterfactualError("Counterfactual comparison currently requires DuckDB runs")
        groups = _mapping(config.get("agents") or {}, "Agent groups")
        for name, definition in groups.items():
            _mapping(definition, f"Agent group {name}")
            if not isinstance(definition.get("agent_class"), str):
                raise CounterfactualError(f"Invalid agent class in {name}")
        plan = StableIdPlan.read(directory / "actor_id_plan.json")
        if not plan.agents or not plan.markets:
            raise CounterfactualError("Empty actor plan cannot validate a trading experiment")
        declared = plan_from_scenario(markets=_mapping(config.get("markets"), "Markets"))
        if (
            plan.markets != declared.markets
            or plan.agents[: len(declared.agents)] != declared.agents
        ):
            raise CounterfactualError("Actor ID plan disagrees with resolved market declarations")
        # A global group is either fully constructed or skipped for ineligibility.
        # Reject an actor plan that is stale even when its own digest is valid.
        offset = len(declared.agents)
        for name, definition in groups.items():
            keys = agent_group_keys(name, definition)
            if keys and plan.agents[offset : offset + len(keys)] == keys:
                offset += len(keys)
        if offset != len(plan.agents):
            raise CounterfactualError("Effective global actor plan disagrees with resolved groups")
        agent_groups = tuple(json.loads(key)[2] for key in plan.agents)
        history = _mapping(config.get("historical_prices") or {}, "Historical settings")
        history_digest = None
        if history.get("enabled", False):
            # Never follow an external or mutable original input location.
            if Path(history.get("path", "")) != Path("inputs/historical_ohlcv.csv"):
                raise CounterfactualError("Historical input is not the frozen run-local snapshot")
            history_digest = _hash_file(directory / "inputs" / "historical_ohlcv.csv")
        return _Run(directory, database, config, plan, manifest, history_digest, agent_groups)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise CounterfactualError(f"{directory}: {exc}") from exc


def _same(a, b) -> bool:
    """Conservative comparison including mapping order and scalar types."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return tuple(a) == tuple(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _compatible(a: _Run, b: _Run, mode: Mode) -> None:
    if a.directory == b.directory:
        raise CounterfactualError("Compare two distinct simulation directories")
    for key in ("source_sha256", "python", "packages"):
        if a.manifest[key] != b.manifest[key]:
            raise CounterfactualError(f"Run provenance differs: {key}")
    if a.history_sha256 != b.history_sha256:
        raise CounterfactualError("Frozen historical input differs")
    base = {k: v for k, v in a.config.items() if k != "agents"}
    other = {k: v for k, v in b.config.items() if k != "agents"}
    # Top-level setting order is immaterial; nested order may affect execution.
    for key in sorted(base.keys() | other.keys()):
        if key not in base or key not in other or not _same(base[key], other[key]):
            raise CounterfactualError(f"Resolved scenario differs outside agents: {key}")
    if a.plan.markets != b.plan.markets:
        raise CounterfactualError("Market identity plans must be identical")
    try:
        b.plan.require_extension_of(a.plan)
    except ValueError as exc:
        raise CounterfactualError(str(exc)) from exc
    original = a.config.get("agents") or {}
    candidate = b.config.get("agents") or {}
    if tuple(candidate)[: len(original)] != tuple(original):
        raise CounterfactualError("Original agent groups must be an unchanged ordered prefix")
    for key, definition in original.items():
        if not _same(definition, candidate[key]):
            raise CounterfactualError(f"Original agent group changed: {key}")
    added = tuple(candidate)[len(original) :]
    actual = b.plan.agents[len(a.plan.agents) :]
    if mode == "replay":
        if added or actual:
            raise CounterfactualError("Replay must not add agents")
        return
    if not added:
        raise CounterfactualError(f"{mode} comparison requires an appended agent group")
    expected = []
    for name in added:
        group = candidate[name]
        if (group["agent_class"] == "PassiveAgent") != (mode == "passive"):
            raise CounterfactualError(f"Incompatible {mode} agent class in {name}")
        keys = agent_group_keys(name, group)
        if not keys:
            raise CounterfactualError(f"Appended group {name} has no agents")
        expected.extend(keys)
    if actual != tuple(expected):
        raise CounterfactualError(
            "Appended groups did not produce the expected effective agent IDs"
        )


def fingerprint_run_risk(directory: Path | str) -> RiskFingerprint:
    """Validate a standalone reference using the terminal checkpoint."""
    run = _read_run(directory)
    with closing(open_run_database(run.database)) as connection:
        days = run.manifest["next_day"]
        validate_recorded_actors(
            connection, agent_groups=run.agent_groups, markets=len(run.plan.markets), days=days
        )
        return RiskReplay.fingerprint(
            connection,
            config=run.config,
            days=days,
            original_agents=len(run.plan.agents),
            total_agents=len(run.plan.agents),
        )


def compare_runs(
    baseline: Path | str,
    candidate: Path | str,
    *,
    mode: Mode = "passive",
    require_full_replay: bool = False,
    require_risk_replay: bool = False,
) -> Comparison:
    """Validate provenance, all three ledger hashes, and original EOD accounting.

    A treatment comparison reports observations; it cannot establish that an
    intervention had its intended effect or that differences are statistically
    significant. Use validate_counterfactual to require a passing control first.
    Strict replay also compares all published market marks and risk observations
    and requires complete, identical daily accounting audit reports.
    Risk replay alone can also validate original agents in a passive control.
    """
    if mode not in ("replay", "passive", "treatment"):
        raise CounterfactualError(f"Unknown comparison mode: {mode}")
    if require_full_replay and mode != "replay":
        raise CounterfactualError("Full accounting replay requires identical actor sets")
    if require_risk_replay and mode == "treatment":
        raise CounterfactualError("Risk equality is not required of an active intervention")
    a, b = _read_run(baseline), _read_run(candidate)
    _compatible(a, b, mode)
    original_agents = len(a.plan.agents)
    added_agents = len(b.plan.agents) - original_agents
    days = a.manifest["next_day"]
    differences = []
    risk = None
    with (
        closing(open_run_database(a.database)) as left,
        closing(open_run_database(b.database)) as right,
    ):
        for run, connection in ((a, left), (b, right)):
            validate_recorded_actors(
                connection,
                agent_groups=run.agent_groups,
                markets=len(run.plan.markets),
                days=days,
            )
        fundamental_checked = has_fundamentals(left)
        if fundamental_checked != has_fundamentals(right):
            raise CounterfactualError("Hidden fundamental path recorded in only one run")
        if fundamental_checked:
            difference = first_difference(
                left, right, FUNDAMENTAL_TABLE, original_agents=original_agents
            )
            if difference is not None:
                raise CounterfactualError(f"Exogenous fundamental path differs: {difference}")
        hashes_a = fingerprint_market_outcomes(left)
        hashes_b = fingerprint_market_outcomes(right)
        if not (hashes_a[0].ticks and hashes_a[1].rows and hashes_a[2].rows):
            raise CounterfactualError(
                "Baseline has no executions/market observations; control would be vacuous"
            )
        for table, x, y in zip(MARKET_TABLES, hashes_a, hashes_b, strict=True):
            if x != y:
                difference = first_difference(left, right, table, original_agents=original_agents)
                if difference is not None:
                    differences.append(difference)
        for table in AGENT_TABLES:
            difference = first_difference(left, right, table, original_agents=original_agents)
            if difference is not None:
                differences.append(difference)
        if require_full_replay:
            for table in REPLAY_TABLES:
                difference = first_difference(left, right, table, original_agents=original_agents)
                if difference is not None:
                    differences.append(difference)
        if require_full_replay or require_risk_replay:
            risk = RiskReplay.compare(
                left,
                right,
                config=a.config,
                days=days,
                original_agents=original_agents,
                candidate_agents=len(b.plan.agents),
            )
        economic_match = not differences and hashes_a == hashes_b
        if risk is not None:
            differences.extend(risk.differences)
        added_orders, added_executions = added_agent_activity(right, original_agents)
    accounting_sha256 = None
    if require_full_replay and economic_match:
        accounting_sha256 = AccountingReports.verify_replay(
            baseline=a.directory / AccountingReports.FILENAME,
            candidate=b.directory / AccountingReports.FILENAME,
            expected_days=days,
        )
    if mode == "treatment":
        if not added_orders and not added_executions:
            status = "NO_APPENDED_ORDER_ACTIVITY"
        elif hashes_a[0] != hashes_b[0] or hashes_a[1] != hashes_b[1]:
            status = "EXECUTION_OR_PRICE_EFFECT_OBSERVED"
        elif hashes_a[2] != hashes_b[2]:
            status = "ORDER_FLOW_DIFFERENCE_ONLY"
        else:
            status = "NO_LEDGER_EFFECT_OBSERVED"
    else:
        status = (
            "FAIL"
            if (hashes_a != hashes_b or differences or added_orders or added_executions)
            else "PASS"
        )
    return Comparison(
        mode,
        a.directory,
        b.directory,
        status,
        original_agents,
        added_agents,
        days,
        hashes_a,
        hashes_b,
        tuple(differences),
        added_orders,
        added_executions,
        True,
        fundamental_checked,
        accounting_sha256,
        risk,
    )


def validate_counterfactual(
    baseline: Path | str,
    passive: Path | str,
    treatment: Path | str | None = None,
    *,
    require_risk_replay: bool = False,
) -> tuple[Comparison, ...]:
    """Gate treatment interpretation on an exact passive-control pass."""
    control = compare_runs(
        baseline, passive, mode="passive", require_risk_replay=require_risk_replay
    )
    if not control.passed or treatment is None:
        return (control,)
    return control, compare_runs(baseline, treatment, mode="treatment")


def validation_cli(argv: list[str] | None = None) -> int:
    """Callable reporting action; no new simulation entry point."""
    parser = argparse.ArgumentParser(description="Validate completed Daedalus paired runs")
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "candidate", type=Path, help="Passive control, or identical replay with --replay"
    )
    parser.add_argument("--treatment", type=Path, help="Optional active intervention run")
    parser.add_argument("--replay", action="store_true", help="Require identical scenarios")
    parser.add_argument(
        "--full-replay",
        action="store_true",
        help="Require all marks, risk observations and daily audit reports",
    )
    parser.add_argument(
        "--risk-replay",
        action="store_true",
        help="Require exact persisted risk and performance observations",
    )
    args = parser.parse_args(argv)
    if args.full_replay and not args.replay:
        parser.error("--full-replay requires --replay")
    if args.replay and args.treatment:
        parser.error("--replay cannot be combined with --treatment")
    try:
        reports = (
            (
                compare_runs(
                    args.baseline,
                    args.candidate,
                    mode="replay",
                    require_full_replay=args.full_replay,
                    require_risk_replay=args.risk_replay,
                ),
            )
            if args.replay
            else validate_counterfactual(
                args.baseline, args.candidate, args.treatment, require_risk_replay=args.risk_replay
            )
        )
    except Exception as exc:
        # CLI boundary: missing tables, corrupt files and backend errors are
        # invalid comparisons, not a negative-control pass.
        print(f"Counterfactual INVALID: {exc}")
        return 2
    for report in reports:
        print(report, end="\n\n")
    if not reports[0].passed:
        if args.treatment:
            print("Treatment comparison withheld: passive control failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(validation_cli())
