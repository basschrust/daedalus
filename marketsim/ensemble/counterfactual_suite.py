"""Paired counterfactual scenario generation and parent-side validation.

The ensemble runner owns all worker execution, checkpoints and recovery.
This module only defines the experimental design and compares completed runs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

PASSIVE_GROUP = "counterfactual_passive"
TREATMENT_GROUP = "counterfactual_treatment"
CONTROL_ROLES = ("benchmark", "replay", "passive")
REPORT_NAME = "counterfactual_validation.json"


@dataclass(frozen=True)
class CounterfactualSuite:
    pause_after_day: int
    treatment: dict | None = None

    @classmethod
    def build(cls, scenario: dict, treatment: dict | None = None) -> CounterfactualSuite:
        days = scenario.get("days", 1)
        if type(days) is not int or days < 2:
            raise ValueError(
                "Counterfactual suite requires at least two simulation days for replay"
            )
        groups = scenario.get("agents") or {}
        if not isinstance(groups, dict) or any(
            not isinstance(group, dict) for group in groups.values()
        ):
            raise ValueError("Counterfactual suite requires a mapping of global agent groups")
        if {PASSIVE_GROUP, TREATMENT_GROUP} & groups.keys():
            raise ValueError("Counterfactual suite group names are reserved")
        # Do not silently modify the benchmark requested by the user.
        if any(
            group.get("agent_class") == "PassiveAgent" and group.get("number", 0) > 0
            for group in groups.values()
        ):
            raise ValueError("Disable the existing PassiveAgent group in the benchmark scenario")
        if treatment is not None:
            if (
                not isinstance(treatment, dict)
                or not isinstance(treatment.get("agent_class"), str)
                or not treatment["agent_class"].strip()
                or treatment["agent_class"] == "PassiveAgent"
                or type(treatment.get("number")) is not int
                or treatment["number"] <= 0
            ):
                raise ValueError(
                    "Treatment template must define a non-passive agent group with number > 0"
                )
        return cls(days // 2, copy.deepcopy(treatment))

    @property
    def roles(self) -> tuple[str, ...]:
        return CONTROL_ROLES + (("treatment",) if self.treatment is not None else ())

    def config_for(self, scenario: dict, *, role: str, seed: int) -> dict:
        if role not in self.roles:
            raise ValueError(f"Unknown counterfactual role: {role}")
        config = copy.deepcopy(scenario)
        config["seed"] = seed
        config.pop("counterfactual_suite", None)
        if role == "passive":
            config["agents"] = dict(config.get("agents") or {})
            config["agents"][PASSIVE_GROUP] = {
                "agent_class": "PassiveAgent",
                "number": 1,
                "markets": "ALL",
            }
        elif role == "treatment":
            config["agents"] = dict(config.get("agents") or {})
            config["agents"][TREATMENT_GROUP] = copy.deepcopy(self.treatment)
        return config

    def manifest(self, pair_count: int) -> dict:
        return {
            "version": 1,
            "pair_count": pair_count,
            "roles": list(self.roles),
            "pause_after_day": self.pause_after_day,
        }


def suite_from_scenario(scenario: dict) -> CounterfactualSuite | None:
    """The suite settings are parent-only and never enter member scenarios."""
    if "counterfactual_suite" not in scenario:
        return None
    settings = scenario["counterfactual_suite"]
    if not isinstance(settings, dict) or set(settings) - {"enabled", "treatment"}:
        raise ValueError("counterfactual_suite accepts only enabled and treatment settings")
    enabled = settings.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("counterfactual_suite.enabled must be a boolean")
    if not enabled:
        if settings.get("treatment") is not None:
            raise ValueError("Treatment requires an enabled counterfactual suite")
        return None
    return CounterfactualSuite.build(scenario, settings.get("treatment"))


def suite_pairs(manifest: dict) -> list[tuple[int, dict[str, dict]]]:
    """Validate durable pair metadata before recovery or comparison.

    Pair by the recorded seed and semantic role, never by completion order.
    Ordinary ensembles are deliberately unaffected.
    """
    spec = manifest.get("counterfactual_suite")
    members = manifest["members"]
    if spec is None:
        if any("role" in member or "pair_index" in member for member in members):
            raise ValueError("Counterfactual members have no suite metadata")
        return []
    if not isinstance(spec, dict) or spec.get("version") != 1:
        raise ValueError("Invalid counterfactual suite metadata")
    roles = spec.get("roles")
    if roles not in (list(CONTROL_ROLES), [*CONTROL_ROLES, "treatment"]):
        raise ValueError("Invalid counterfactual suite roles")
    count = spec.get("pair_count")
    pause = spec.get("pause_after_day")
    base_seed = manifest.get("base_seed")
    if (
        type(count) is not int
        or count < 1
        or type(pause) is not int
        or pause < 1
        or type(base_seed) is not int
        or not 0 <= base_seed < 2**32
        or base_seed + count > 2**32
        or len(members) != count * len(roles)
    ):
        raise ValueError("Invalid counterfactual suite size, seed range or replay boundary")
    pairs = []
    for index in range(count):
        seed = base_seed + index
        group = {}
        for role_index, role in enumerate(roles):
            member = members[index * len(roles) + role_index]
            if (
                member.get("pair_index") != index
                or member.get("role") != role
                or member.get("seed") != seed
                or member.get("pause_after_day") != (pause if role == "replay" else None)
            ):
                raise ValueError(f"Invalid counterfactual pairing for seed {seed}, role {role}")
            group[role] = member
        pairs.append((seed, group))
    return pairs


def _compare(baseline: str, candidate: str, mode: str):
    # Lazy import: ordinary ensemble execution does not load the validator.
    from marketsim.analysis.counterfactual import compare_runs

    return compare_runs(baseline, candidate, mode=mode)


def _comparison_result(baseline: dict, candidate: dict, mode: str) -> dict:
    result = {"baseline": baseline["member"], "candidate": candidate["member"]}
    if baseline["status"] != "completed" or candidate["status"] != "completed":
        return {**result, "status": "INCOMPLETE"}
    try:
        report = _compare(baseline["run_dir"], candidate["run_dir"], mode)
        allowed = (
            {
                "NO_APPENDED_ORDER_ACTIVITY",
                "EXECUTION_OR_PRICE_EFFECT_OBSERVED",
                "ORDER_FLOW_DIFFERENCE_ONLY",
                "NO_LEDGER_EFFECT_OBSERVED",
            }
            if mode == "treatment"
            else {"PASS", "FAIL"}
        )
        if report.status not in allowed:
            raise ValueError(f"Unexpected {mode} validator status: {report.status!r}")
        return {
            **result,
            "status": report.status,
            "matches": dict(zip(("ohlcv", "executions", "orders"), report.matches, strict=True)),
            "baseline_hashes": [asdict(item) for item in report.baseline_hashes],
            "candidate_hashes": [asdict(item) for item in report.candidate_hashes],
            "original_agents": report.original_agents,
            "added_agents": report.added_agents,
            "added_orders": report.added_orders,
            "added_executions": report.added_executions,
            "fundamental_checked": report.fundamental_checked,
            "accounting_checked": report.accounting_checked,
            "differences": [str(item) for item in report.differences],
        }
    except Exception as exc:
        # Preserve evidence for the other seeds; an invalid comparison is never a pass.
        return {**result, "status": "INVALID", "error": f"{type(exc).__name__}: {exc}"}


def validate_suite(output: Path, manifest: dict) -> str | None:
    """Write an atomic suite verdict, even when some workers failed.

    A treatment is interpreted only after both controls for its seed pass.
    Re-running validation is read-only with respect to member directories.
    """
    pairs = suite_pairs(manifest)
    if not pairs:
        return None
    results = []
    for seed, members in pairs:
        baseline = members["benchmark"]
        comparisons = {
            role: _comparison_result(baseline, members[role], role)
            for role in ("replay", "passive")
        }
        control_statuses = {item["status"] for item in comparisons.values()}
        if "treatment" in members:
            comparisons["treatment"] = (
                _comparison_result(baseline, members["treatment"], "treatment")
                if control_statuses == {"PASS"}
                else {"status": "WITHHELD", "reason": "Both controls must pass first"}
            )
        statuses = {item["status"] for item in comparisons.values()}
        verdict = next((s for s in ("INVALID", "FAIL", "INCOMPLETE") if s in statuses), "PASS")
        results.append({"seed": seed, "status": verdict, "comparisons": comparisons})
        print(
            f"Counterfactual seed {seed}: {verdict} | "
            + " | ".join(f"{role}={item['status']}" for role, item in comparisons.items()),
            flush=True,
        )
    counts = {
        status: sum(row["status"] == status for row in results)
        for status in ("PASS", "FAIL", "INVALID", "INCOMPLETE")
    }
    status = next((s for s in ("INVALID", "FAIL", "INCOMPLETE") if counts[s]), "PASS")
    payload = {
        "version": 1,
        "status": status,
        "pair_count": len(pairs),
        "counts": counts,
        "pairs": results,
    }
    path = output / REPORT_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(
        f"Counterfactual suite: {status} | {counts['PASS']}/{len(pairs)} passed | {path}",
        flush=True,
    )
    return status
