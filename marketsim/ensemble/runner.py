"""Run independent Daedalus ensemble members through the existing CLI.

The orchestrator uses threads only to supervise subprocesses. No two Simulator
objects share a Python interpreter, repository, allocator, or random state.
All shared scenario preparation completes before workers start.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import yaml

MAX_SEED = 2**32 - 1

# A running worker writes a carriage-return progress bar to worker_console.log.
# Parse only the appended bytes: large, verbose agent logs must not be reread.
_PROGRESS_EVENT = re.compile(
    r"Running day\s+(?P<day>\d+)\s+out of\s+(?P<days>\d+)"
    r"|(?P<pct>\d{1,3})%\s+Steps completed:\s*(?P<step>\d+)/(?P<steps>\d+)"
)


class _WorkerProgress:
    """Tail one worker's own console log without touching its process."""

    def __init__(self, path: Path, days: int) -> None:
        self.path = path
        self.days = max(1, days)
        self.day = 0
        self.step = 0
        self.steps = 1
        self.fraction = 0.0
        self.offset = 0
        self.tail = ""

    def poll(self) -> None:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
                self.offset = stream.tell()
        except FileNotFoundError:
            return
        if not data:
            return
        chunk = self.tail + data.decode("utf-8", errors="replace")
        for match in _PROGRESS_EVENT.finditer(chunk):
            if match.group("day") is not None:
                next_day = min(int(match.group("day")), self.days)
                if next_day != self.day:
                    self.day = next_day
                    self.step = 0
            elif self.day:
                self.step = int(match.group("step"))
                self.steps = max(1, int(match.group("steps")))
            if self.day:
                value = (self.day - 1 + self.step / self.steps) / self.days
                self.fraction = max(self.fraction, min(1.0, value))
        self.tail = chunk[-160:]

    def describe(self) -> str:
        if not self.day:
            return "starting"
        percent = min(100, int(self.step / self.steps * 100))
        if self.day == self.days and percent == 100:
            return "finalizing"
        return f"d{self.day}/{self.days} {percent}%"


def _duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, seconds_left = divmod(total, 3600)
    minutes, seconds_left = divmod(seconds_left, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_left:02d}"


def _display_progress(
    *,
    output: Path,
    members: list[dict],
    tracks: dict[str, _WorkerProgress],
    started: float,
    final: bool = False,
) -> None:
    for track in tracks.values():
        track.poll()
    completed = sum(member["status"] == "completed" for member in members)
    failed = sum(member["status"] == "failed" for member in members)
    fraction = sum(
        1.0
        if member["status"] in {"completed", "failed"}
        else min(0.99, tracks[member["member"]].fraction)
        for member in members
    ) / len(members)
    filled = min(20, int(fraction * 20))
    bar = "#" * filled + "-" * (20 - filled)
    elapsed = time.monotonic() - started
    finishing = all(
        m["status"] in {"completed", "failed"} or tracks[m["member"]].fraction >= 1.0
        for m in members
    )
    if finishing and not final:
        eta = "finalizing"
    else:
        eta = (
            _duration(elapsed * (1 - fraction) / fraction)
            if fraction >= 0.02 and not final
            else "--:--:--"
        )
    active = [
        f"{m['member'][-2:]}:{tracks[m['member']].describe()}"
        for m in members
        if m["status"] == "pending"
    ]
    preview = ", ".join(active[:3])
    if len(active) > 3:
        preview += f", +{len(active) - 3} more"
    line = (
        f"Ensemble [{bar}] {fraction:5.1%} | {completed}/{len(members)} done"
        + (f", {failed} failed" if failed else "")
        + f" | {preview or 'workers finished'} | elapsed {_duration(elapsed)} | ETA {eta}"
    )
    # ASCII-only: a Warsaw Windows console may still use CP1250 even when
    # subprocesses use UTF-8. Limit repaint noise in redirected parent logs.
    interactive = sys.stdout.isatty()
    if interactive and not final:
        print("\r" + line[:150].ljust(150), end="", flush=True)
    else:
        print(("\r" if interactive else "") + line[:150], flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _reserve_ensemble(root: Path) -> tuple[Path, Path, str]:
    """Reserve independent output and input namespaces without overwriting runs."""
    for _ in range(10):
        identity = (
            datetime.now(timezone.utc).strftime("ensemble_%Y%m%d_%H%M%S_%f_") + uuid.uuid4().hex[:8]
        )
        output = root / "output" / "ensembles" / identity
        source = root / "input" / "ensembles" / identity
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        try:
            source.mkdir(parents=True, exist_ok=False)
        except BaseException:
            output.rmdir()
            raise
        return output, source, identity
    raise RuntimeError("Could not reserve a unique ensemble directory")


def prepare_members(
    *,
    root: Path,
    scenario: dict,
    count: int,
    base_seed: int,
) -> tuple[Path, list[dict]]:
    """Freeze a validated scenario, changing only the root seed per member.

    Saved member YAMLs remain directly runnable by run.simulation_main.
    Other than the seed, every member receives the identical resolved config.
    """
    if type(count) is not int or count < 1:
        raise ValueError("ensemble-size must be a positive integer")
    if type(base_seed) is not int or not 0 <= base_seed <= MAX_SEED:
        raise ValueError("ensemble-seed must be an integer from 0 to 4294967295")
    if base_seed + count - 1 > MAX_SEED:
        raise ValueError("The ensemble's seed range exceeds 4294967295")
    if (scenario.get("database") or {}).get("driver", "duckdb") != "duckdb":
        raise ValueError("Ensembles currently require a private DuckDB database per member")
    if not isinstance(scenario.get("markets"), dict) or not scenario["markets"]:
        raise ValueError("An ensemble needs a prepared, nonempty market configuration")

    # Verify inputs before creating output folders; never fetch or regenerate in workers.
    prepared = copy.deepcopy(scenario)
    prepared.pop("output_dir", None)
    history = prepared.get("historical_prices") or {}
    original_history = None
    if history.get("enabled", False):
        value = history.get("path")
        if not value:
            raise ValueError("Historical prices are enabled but no path is specified")
        raw_path = Path(value)
        original_history = raw_path if raw_path.is_absolute() else root / "input" / raw_path
        if not original_history.is_file() or original_history.stat().st_size == 0:
            raise FileNotFoundError(f"Ensemble historical data missing: {original_history}")

    output, source, identity = _reserve_ensemble(root)
    try:
        shared_hash = None
        if original_history is not None:
            frozen_history = source / "historical_ohlcv.csv"
            shutil.copy2(original_history, frozen_history)
            shared_hash = _sha256(frozen_history)
            prepared["historical_prices"]["path"] = f"ensembles/{identity}/historical_ohlcv.csv"

        members: list[dict] = []
        for index in range(count):
            member_id = f"member_{index + 1:06d}"
            seed = base_seed + index
            yaml_path = source / f"{member_id}.yaml"
            member_config = copy.deepcopy(prepared)
            member_config["seed"] = seed
            yaml_path.write_text(yaml.safe_dump(member_config, sort_keys=False), encoding="utf-8")
            target = output / member_id
            target.mkdir(exist_ok=False)
            members.append(
                {
                    "member": member_id,
                    "seed": seed,
                    "config": str(yaml_path.relative_to(root / "input")).replace("\\", "/"),
                    "config_sha256": _sha256(yaml_path),
                    "run_dir": str(target.resolve()),
                    "status": "pending",
                }
            )

        _write_json(
            output / "manifest.json",
            {
                "ensemble_id": identity,
                "source_root": str(root.resolve()),
                "historical_sha256": shared_hash,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed_policy": "base_seed + zero_based_member_index",
                "base_seed": base_seed,
                "members": members,
            },
        )
        return output, members
    except BaseException:
        # Never leave a half-created ensemble that can be mistaken for a runnable one.
        shutil.rmtree(output, ignore_errors=True)
        shutil.rmtree(source, ignore_errors=True)
        raise


def _execute_member(*, root: Path, member: dict, python: str) -> tuple[str, int]:
    command = [
        python,
        "-m",
        "run.simulation_main",
        member["config"],
        "--run-dir",
        member["run_dir"],
    ]
    environment = os.environ.copy()
    environment["DAEDALUS_ENSEMBLE_WORKER"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    # On Windows, redirected worker stdout may default to CP1250/CP1252.
    # The simulator progress bar uses Unicode block characters. Force UTF-8
    # inside each child without changing the user's console configuration.
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    log_path = Path(member["run_dir"]) / "worker_console.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return member["member"], result.returncode
    except OSError as exc:
        log_path.write_text(f"Worker could not start: {exc}\n", encoding="utf-8")
        return member["member"], 127


def run_ensemble(
    *,
    root: Path,
    config_file: str,
    size: int,
    workers: int,
    base_seed: int | None = None,
    register_results: bool = True,
) -> Path:
    """Prepare immutable inputs and execute members in separate processes.

    Only the parent writes the master run registry, after each worker exits.
    A failed member does not interrupt or corrupt another member's outputs.
    """
    from input.config import load_config
    from marketsim.market.historical_prices import load_historical_prices, load_simulation_dates

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(size) is not int or size < 1:
        raise ValueError("ensemble-size must be a positive integer")
    if workers > size:
        raise ValueError("workers cannot exceed ensemble-size")

    root = Path(root).resolve()
    scenario = load_config(config_file)
    # Inputs are validated in the orchestrator and never regenerated in workers.
    load_historical_prices(scenario, root / "input")
    load_simulation_dates(scenario)
    seed = scenario.get("seed", 67) if base_seed is None else base_seed
    output, members = prepare_members(root=root, scenario=scenario, count=size, base_seed=seed)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["workers"] = workers
    manifest["source_config"] = config_file
    manifest["python_executable"] = sys.executable
    manifest["worker_pythonhashseed"] = "0"
    _write_json(manifest_path, manifest)
    by_id = {member["member"]: member for member in members}
    failures: list[str] = []
    tracks = {
        member["member"]: _WorkerProgress(
            Path(member["run_dir"]) / "worker_console.log", days=int(scenario["days"])
        )
        for member in members
    }
    started = time.monotonic()
    print(
        f"Ensemble {output.name}: {size} members, {workers} worker process(es), "
        f"seeds {seed}..{seed + size - 1}",
        flush=True,
    )
    print(f"Progress updates every 5 seconds; worker details: {output}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(_execute_member, root=root, member=member, python=sys.executable): member
            for member in members
        }
        last_report = 0.0
        while pending:
            finished, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            if time.monotonic() - last_report >= 5.0:
                _display_progress(output=output, members=members, tracks=tracks, started=started)
                last_report = time.monotonic()
            for future in finished:
                member = pending.pop(future)
                try:
                    member_id, code = future.result()
                except BaseException as exc:
                    member_id, code = member["member"], 127
                    (Path(member["run_dir"]) / "worker_console.log").write_text(
                        f"Worker supervision failed: {exc!r}\n", encoding="utf-8"
                    )
                state = by_id[member_id]
                if code == 0:
                    # Process exit alone does not establish a completed simulation.
                    directory = Path(state["run_dir"])
                    pointer = directory / "checkpoints" / "checkpoint_latest.json"
                    try:
                        checkpoint_state = json.loads(pointer.read_text(encoding="utf-8"))
                        if (
                            not (directory / "daedalus.duckdb").is_file()
                            or checkpoint_state.get("status") != "complete"
                        ):
                            raise ValueError("Missing completed DuckDB/checkpoint")
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        state["error"] = (
                            f"Worker exited successfully without a valid completed run: {exc}"
                        )
                        code = 126
                state["exit_code"] = code
                state["status"] = "completed" if code == 0 else "failed"
                if code != 0:
                    failures.append(member_id)
                elif register_results and "PYTEST_CURRENT_TEST" not in os.environ:
                    # The single orchestrator process serializes registry writes.
                    try:
                        from marketsim.database.run_registry import observe_stage

                        observe_stage(
                            root=root,
                            stage_dir=Path(state["run_dir"]),
                            status="completed",
                            scenario_name=Path(config_file).name,
                        )
                    except Exception as exc:
                        state["registry_warning"] = str(exc)
                manifest["members"] = members
                _write_json(manifest_path, manifest)
                if sys.stdout.isatty():
                    print()  # Finish the live status line before a result message.
                print(f"Ensemble {member_id}: {state['status']} (exit={code})", flush=True)
        _display_progress(
            output=output, members=members, tracks=tracks, started=started, final=True
        )
    if failures:
        raise RuntimeError(
            f"Ensemble {output.name}: {len(failures)}/{size} members failed. "
            f"Inspect {output / 'manifest.json'} and member worker_console.log files."
        )
    return output
