"""Capture and recover execution provenance without writing to the master database."""

from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATASETS = ("wig20", "gpw", "newconnect")
TIMING_NAME = "worker_timing.json"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def timestamp(value) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
    else:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None


def seconds(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def dataset_from_config(config: dict, scenario_name: str | None = None) -> str | None:
    """Use explicit metadata or a known prepared input, never a market-universe guess."""
    for key in ("dataset_id", "dataset", "scenario"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    history = config.get("historical_prices") or {}
    csv_name = Path(str(history.get("path") or "").replace("\\", "/")).name
    name = Path(str(scenario_name or "").replace("\\", "/")).name
    for dataset in DATASETS:
        if csv_name == f"{dataset}_auto.ohlcv.csv" or name in {
            f"{dataset}.yaml",
            f"{dataset}_auto.yaml",
            f"{dataset}_counterfactual.yaml",
        }:
            return dataset
    return None


def git_commit(root: Path) -> str | None:
    """Record HEAD at execution, not at a later registry repair."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        value = result.stdout.strip()
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None
    return value if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", value) else None


def ensemble_provenance(stage: Path) -> dict:
    """Read only the manifest belonging to this exact member directory."""
    if not re.fullmatch(r"member_\d{6}", stage.name):
        return {}
    manifest = read_json(stage.parent / "manifest.json")
    members = manifest.get("members")
    if not isinstance(members, list):
        return {}
    matches = [
        member
        for member in members
        if isinstance(member, dict)
        and member.get("member") == stage.name
        and isinstance(member.get("run_dir"), str)
        and Path(member["run_dir"]).resolve() == stage.resolve()
    ]
    if len(matches) != 1:
        return {}
    source = manifest.get("source_config")
    return {
        "scenario_name": Path(source.replace("\\", "/")).name if isinstance(source, str) else None,
        "dataset_id": manifest.get("dataset_id") or dataset_from_config({}, source),
    }


def stage_timing(stage: Path) -> dict:
    """Read exact new timing or recover an approximate old ensemble boundary.

    Old worker_timing files contain duration but not timestamps. Their write
    time is a close approximation of worker completion, not an exact event.
    No original commit can be recovered from a legacy timing file.
    """
    worker = stage / TIMING_NAME
    path = worker if worker.is_file() else stage / "stage_timing.json"
    data = read_json(path)
    if not data or data.get("exit_code", 0) != 0:
        return {}
    start = timestamp(data.get("started_at"))
    finish = timestamp(data.get("finished_at"))
    elapsed = seconds(data.get("elapsed_seconds", data.get("wall_seconds")))
    if "started_at" not in data and "finished_at" not in data and elapsed is not None:
        try:
            finish = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        except OSError:
            return {}
        start = finish - timedelta(seconds=elapsed)
    if start is not None and finish is not None and start > finish:
        raise ValueError(f"Invalid stage timing in {path}")
    return {
        "started_at": start,
        "finished_at": finish,
        "elapsed_seconds": elapsed,
        "source_commit": data.get("source_commit"),
        "dataset_id": data.get("dataset_id"),
    }


def write_timing(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
