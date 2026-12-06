"""Load Daedalus scenario YAML and reusable templates with readable diagnostics."""

from __future__ import annotations

import random
from copy import deepcopy
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = "market_structure.yaml"
INPUT_DIR = Path(__file__).resolve().parent


class ScenarioConfigurationError(ValueError):
    """An invalid or unavailable scenario file (not a simulation engine failure)."""


class IncludeLoader(yaml.SafeLoader):
    """Safe YAML loader with includes resolved relative to their containing file."""


def available_configurations() -> list[str]:
    """List top-level input YAMLs, excluding reusable templates."""
    return sorted(path.name for path in INPUT_DIR.glob("*.yaml") if path.is_file())


def _short_path(path: Path) -> str:
    try:
        return str(path.relative_to(INPUT_DIR.resolve()))
    except ValueError:
        return str(path)


def _load_yaml(path: Path) -> object:
    try:
        with open(path, "r", encoding="utf-8") as stream:
            loader = IncludeLoader(stream)
            loader.name = str(path)
            try:
                return loader.get_single_data()
            finally:
                loader.dispose()
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        reason = getattr(exc, "problem", None) or "invalid YAML syntax"
        raise ScenarioConfigurationError(
            f"Invalid YAML in '{_short_path(path)}'{location}: {reason}."
        ) from exc
    except OSError as exc:
        raise ScenarioConfigurationError(
            f"Cannot read scenario file '{_short_path(path)}': {exc.strerror or exc}."
        ) from exc


def _merge_included_mapping(base: dict, overrides: dict) -> dict:
    """Recursively override mapping keys; other values (including lists) replace."""
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_included_mapping(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def include_constructor(loader: IncludeLoader, node: yaml.Node) -> object:
    """Include a YAML file, optionally overriding selected nested mapping keys.

    Old form: !include relative/path.yaml
    Direct form: !include {path: relative/path.yaml, number: 5}
    Legacy form: !include {path: relative/path.yaml, overrides: {number: 5}}
    Direct keys and legacy overrides cannot be mixed in one include.
    """
    if isinstance(node, yaml.ScalarNode):
        relative_path = loader.construct_scalar(node)
        overrides = {}
    elif isinstance(node, yaml.MappingNode):
        specification = loader.construct_mapping(node, deep=True)
        relative_path = specification.get("path")
        direct_keys = {key: value for key, value in specification.items() if key != "path"}
        if "overrides" in direct_keys:
            if len(direct_keys) != 1:
                raise ScenarioConfigurationError(
                    "!include cannot mix 'overrides' with direct setting keys."
                )
            overrides = direct_keys["overrides"]
            if not isinstance(overrides, dict):
                raise ScenarioConfigurationError("!include overrides must be a mapping.")
        else:
            overrides = direct_keys
    else:
        raise ScenarioConfigurationError("!include expects a filename or a mapping.")

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ScenarioConfigurationError("!include path must be a nonempty filename.")
    parent = Path(loader.name).parent
    template = (parent / relative_path).resolve()
    if not template.is_relative_to(INPUT_DIR.resolve()):
        raise ScenarioConfigurationError(
            f"Template '{relative_path}' in '{_short_path(Path(loader.name))}' "
            "must be inside input/."
        )
    if not template.is_file():
        raise ScenarioConfigurationError(
            f"Missing template '{relative_path}' included by '{_short_path(Path(loader.name))}'."
        )
    included = _load_yaml(template)
    if not overrides:
        return included
    if not isinstance(included, dict):
        raise ScenarioConfigurationError(
            f"Template '{relative_path}' must contain a mapping to accept overrides."
        )
    return _merge_included_mapping(included, overrides)


IncludeLoader.add_constructor("!include", include_constructor)


def load_config(filename: str = DEFAULT_CONFIG) -> dict:
    """Read an input scenario/settings file without triggering a simulation."""
    requested = Path(filename)
    if not requested.is_absolute() and requested.parts and requested.parts[0] == "input":
        requested = Path(*requested.parts[1:])
    path = (requested if requested.is_absolute() else INPUT_DIR / requested).resolve()
    if not path.is_relative_to(INPUT_DIR.resolve()):
        raise ScenarioConfigurationError("Scenario files must be located in input/.")
    if not path.is_file():
        available = available_configurations()
        similar = get_close_matches(requested.name, available, n=3, cutoff=0.45)
        if similar:
            hint = "Did you mean " + ", ".join(similar) + "?"
        else:
            examples = ("market_structure.yaml", "derivatives_1.yaml", "futures_1.yaml")
            suggestions = [name for name in examples if name in available]
            hint = (
                "Try " + ", ".join(suggestions) + "."
                if suggestions
                else "Add a YAML file to input/."
            )
        raise ScenarioConfigurationError(
            f"Scenario '{requested.name}' was not found in input/. {hint} "
            "See input/ for available scenarios."
        )

    config = _load_yaml(path)
    if not isinstance(config, dict):
        raise ScenarioConfigurationError(
            f"Scenario '{_short_path(path)}' must contain a YAML mapping, not a list or empty file."
        )

    # Older generated WIG20 scenarios accidentally embedded the included agent
    # template one level too deep: agents: {agents: {group: ...}}.
    # Resolve that known legacy shape in memory so cached historical snapshots
    # remain runnable without regenerating either YAML or market data.
    agents = config.get("agents")
    if agents is not None:
        if not isinstance(agents, dict):
            raise ScenarioConfigurationError(
                f"Scenario '{_short_path(path)}': agents must be a mapping of agent groups."
            )
        if set(agents) == {"agents"} and isinstance(agents["agents"], dict):
            nested = agents["agents"]
            if nested and all(
                isinstance(group, dict) and isinstance(group.get("agent_class"), str)
                for group in nested.values()
            ):
                config["agents"] = agents = nested
                print("Scenario setup: corrected legacy nested WIG20 agent groups.")
        for group_name, group in agents.items():
            if (
                not isinstance(group, dict)
                or not isinstance(group.get("agent_class"), str)
                or not group["agent_class"].strip()
            ):
                raise ScenarioConfigurationError(
                    f"Scenario '{_short_path(path)}': agent group '{group_name}' "
                    "must specify a nonempty agent_class. "
                    "Check the agents section or its included template."
                )

    seed = config.get("seed", 67)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ScenarioConfigurationError(
            f"Scenario '{_short_path(path)}': seed must be an integer from 0 to {2**32 - 1}."
        )
    random.seed(seed)
    np.random.seed(seed)
    return config


def create_run_directory() -> Path:
    output_dir = (
        Path(__file__).resolve().parents[1]
        / "output"
        / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
