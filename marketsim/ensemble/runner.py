"""Run independent Daedalus ensemble members through the existing CLI.

The orchestrator uses threads only to supervise subprocesses. No two Simulator
objects share a Python interpreter, repository, allocator, or random state.
All shared scenario preparation completes before workers start.
"""

from __future__ import annotations

import copy
import csv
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

from marketsim.database.registry_metadata import dataset_from_config, git_commit, read_json, utc_now
from marketsim.ensemble.counterfactual_suite import (
    REPORT_NAME,
    suite_from_scenario,
    suite_pairs,
    validate_suite,
)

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
    """Freeze independent members, or paired counterfactual roles per seed.

    Saved member YAMLs remain directly runnable by run.simulation_main.
    Ordinary ensembles vary only the seed; suites append control groups.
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

    suite = suite_from_scenario(scenario)
    roles = suite.roles if suite is not None else (None,)
    if suite is not None and count * len(roles) > 999999:
        raise ValueError("Counterfactual suite exceeds the member namespace")

    # Verify inputs before creating output folders; never fetch or regenerate in workers.
    prepared = copy.deepcopy(scenario)
    prepared.pop("output_dir", None)
    prepared.pop("counterfactual_suite", None)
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
            seed = base_seed + index
            for role in roles:
                member_id = f"member_{len(members) + 1:06d}"
                yaml_path = source / f"{member_id}.yaml"
                if suite is None:
                    member_config = copy.deepcopy(prepared)
                    member_config["seed"] = seed
                else:
                    member_config = suite.config_for(prepared, role=role, seed=seed)
                yaml_path.write_text(
                    yaml.safe_dump(member_config, sort_keys=False), encoding="utf-8"
                )
                target = output / member_id
                target.mkdir(exist_ok=False)
                member = {
                    "member": member_id,
                    "seed": seed,
                    "config": str(yaml_path.relative_to(root / "input")).replace("\\", "/"),
                    "config_sha256": _sha256(yaml_path),
                    "run_dir": str(target.resolve()),
                    "status": "pending",
                }
                if suite is not None:
                    member.update(role=role, pair_index=index)
                    if role == "replay":
                        member["pause_after_day"] = suite.pause_after_day
                members.append(member)

        _write_json(
            output / "manifest.json",
            {
                "ensemble_id": identity,
                "source_root": str(root.resolve()),
                "historical_sha256": shared_hash,
                "dataset_id": dataset_from_config(scenario),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed_policy": (
                    "base_seed + zero_based_pair_index"
                    if suite is not None
                    else "base_seed + zero_based_member_index"
                ),
                "base_seed": base_seed,
                "members": members,
                **({"counterfactual_suite": suite.manifest(count)} if suite is not None else {}),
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
    if member.get("_resume_from_checkpoint"):
        command = [
            python,
            "-m",
            "run.simulation_main",
            "--continue",
            member["run_dir"],
            "--recover-checkpoint",
        ]
    # The replay crosses a real EOD checkpoint in a new interpreter.
    # Recovery of an already-paused member uses the existing resume path above.
    pause = member.get("pause_after_day") if not member.get("_resume_from_checkpoint") else None
    if pause is not None:
        command.extend(["--stop-after-day", str(pause)])
    environment = os.environ.copy()
    environment["DAEDALUS_ENSEMBLE_WORKER"] = "1"
    environment["DAEDALUS_CHECKPOINT_EVERY"] = str(member.get("_checkpoint_every", 10))
    environment["PYTHONHASHSEED"] = "0"
    # On Windows, redirected worker stdout may default to CP1250/CP1252.
    # The simulator progress bar uses Unicode block characters. Force UTF-8
    # inside each child without changing the user's console configuration.
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    log_path = Path(member["run_dir"]) / "worker_console.log"
    timing_path = Path(member["run_dir"]) / "worker_timing.json"
    previous = read_json(timing_path) if member.get("_resume_from_checkpoint") else {}
    started_at = utc_now().isoformat()
    stage_start = (
        previous.get("started_at") if member.get("_resume_from_checkpoint") else started_at
    )
    source_commit = (
        previous.get("source_commit")
        if member.get("_resume_from_checkpoint")
        else member.get("_source_commit")
    )
    previous_elapsed = (
        previous.get("elapsed_seconds") if member.get("_resume_from_checkpoint") else 0.0
    )
    process_started = time.monotonic()
    io_stage = "initial worker timing"
    try:
        # Persist the first launch boundary even if the worker is killed. A
        # killed attempt has unknown duration, not a fabricated zero duration.
        _write_json(
            timing_path,
            {
                "started_at": stage_start,
                "finished_at": None,
                "elapsed_seconds": None,
                "source_commit": source_commit,
                "wall_seconds": None,
                "exit_code": None,
            },
        )
        io_stage = "worker execution"
        with log_path.open(
            "a" if member.get("_resume_from_checkpoint") else "w", encoding="utf-8"
        ) as log:
            if member.get("_resume_from_checkpoint"):
                log.write("\n--- Ensemble recovery: resuming from last EoD checkpoint ---\n")
                log.flush()
            result = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            code = result.returncode
            if code == 0 and pause is not None:
                pointer = _checkpoint_pointer(Path(member["run_dir"]))
                if (
                    not pointer
                    or pointer.get("status") != "paused"
                    or pointer.get("next_day") != pause
                ):
                    log.write("\nReplay failed: expected the planned paused EOD checkpoint.\n")
                    code = 126
                else:
                    log.write(f"\n--- Counterfactual replay: resuming after EoD {pause} ---\n")
                    log.flush()
                    result = subprocess.run(
                        [python, "-m", "run.simulation_main", "--continue", member["run_dir"]],
                        cwd=root,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    code = result.returncode
        io_stage = "final worker timing"
        wall_seconds = round(time.monotonic() - process_started, 6)
        _write_json(
            timing_path,
            {
                "started_at": stage_start,
                "finished_at": utc_now().isoformat(),
                "elapsed_seconds": (
                    round(previous_elapsed + wall_seconds, 6)
                    if isinstance(previous_elapsed, (int, float))
                    else None
                ),
                "source_commit": source_commit,
                "wall_seconds": wall_seconds,
                "exit_code": code,
            },
        )
        return member["member"], code
    except OSError as exc:
        # Preserve any child output already written, including successful EODs.
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\nWorker I/O failed during {io_stage}: {exc!r}\n")
        return member["member"], 127


def run_ensemble(
    *,
    root: Path,
    config_file: str,
    size: int,
    workers: int,
    base_seed: int | None = None,
    register_results: bool = True,
    checkpoint_every: int = 10,
) -> Path:
    """Prepare immutable inputs and execute members in separate processes.

    Only the parent writes the master run registry, after each worker exits.
    A failed member does not interrupt or corrupt another member's outputs.
    """
    from input.config import load_config
    from marketsim.market.historical_prices import load_historical_prices, load_simulation_dates

    if type(checkpoint_every) is not int or checkpoint_every < 0:
        raise ValueError(
            "checkpoint-every must be a nonnegative integer (0 disables periodic checkpoints)"
        )
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(size) is not int or size < 1:
        raise ValueError("ensemble-size must be a positive integer")
    root = Path(root).resolve()
    scenario = load_config(config_file)
    suite = suite_from_scenario(scenario)
    role_count = len(suite.roles) if suite is not None else 1
    if workers > size * role_count:
        raise ValueError(
            "workers cannot exceed ensemble member count"
            if suite is not None
            else "workers cannot exceed ensemble-size"
        )
    # Inputs are validated in the orchestrator and never regenerated in workers.
    load_historical_prices(scenario, root / "input")
    load_simulation_dates(scenario)
    seed = scenario.get("seed", 67) if base_seed is None else base_seed
    output, members = prepare_members(root=root, scenario=scenario, count=size, base_seed=seed)
    total_members = len(members)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["workers"] = workers
    manifest["checkpoint_every"] = checkpoint_every
    manifest["source_config"] = config_file
    manifest["dataset_id"] = dataset_from_config(scenario, config_file)
    manifest["python_executable"] = sys.executable
    manifest["worker_pythonhashseed"] = "0"
    _write_json(manifest_path, manifest)
    source_commit = git_commit(root)
    for member in members:
        member["_checkpoint_every"] = checkpoint_every
        member["_source_commit"] = source_commit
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
        f"Ensemble {output.name}: {total_members} members, {workers} worker process(es), "
        f"seeds {seed}..{seed + size - 1}"
        + (f" ({size} counterfactual seed groups)" if suite is not None else ""),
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
                manifest["members"] = [_public_member(m) for m in members]
                _write_json(manifest_path, manifest)
                _write_timing_summary(output, members)
                if sys.stdout.isatty():
                    print()  # Finish the live status line before a result message.
                print(f"Ensemble {member_id}: {state['status']} (exit={code})", flush=True)
        _display_progress(
            output=output, members=members, tracks=tracks, started=started, final=True
        )
    suite_status = _finish_suite(output, manifest)
    if failures:
        raise RuntimeError(
            f"Ensemble {output.name}: {len(failures)}/{total_members} members failed. "
            f"Inspect {output / 'manifest.json'} and member worker_console.log files."
        )
    if suite_status not in (None, "PASS"):
        raise RuntimeError(f"Counterfactual suite {suite_status}: {output / REPORT_NAME}")
    return output


def _finish_suite(output: Path, manifest: dict) -> str | None:
    status = validate_suite(output, manifest)
    if status is not None:
        manifest["counterfactual_validation"] = {"status": status, "report": REPORT_NAME}
        _write_json(output / "manifest.json", manifest)
    return status


def _public_member(member: dict) -> dict:
    """Never persist worker-control switches in an immutable member record."""
    return {key: value for key, value in member.items() if not key.startswith("_")}


def _write_timing_summary(output: Path, members: list[dict]) -> None:
    """One comparison table for finished/in-progress members. No database writes."""
    columns = (
        "member",
        "seed",
        "status",
        "days_recorded",
        "trading_and_eod_seconds",
        "checkpoint_count",
        "checkpoint_seconds",
        "checkpoint_bytes",
        "checkpoint_overhead_fraction",
        "worker_wall_seconds",
    )
    summary = []
    for member in members:
        timing = Path(member["run_dir"]) / "ensemble_timings.jsonl"
        records = []
        if timing.is_file():
            try:
                records = [
                    json.loads(line)
                    for line in timing.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, ValueError):
                records = []
        trade = sum(float(r.get("trading_and_eod_seconds") or 0) for r in records)
        checkpoints = [r for r in records if r.get("checkpoint_seconds") is not None]
        cp_time = sum(float(r["checkpoint_seconds"]) for r in checkpoints)
        worker_timing_file = Path(member["run_dir"]) / "worker_timing.json"
        worker_timing = None
        # A running worker owns this file and atomically replaces it on exit.
        # On Windows, opening the destination in the parent can make os.replace
        # fail with a sharing violation in the worker. Final wall time is only
        # meaningful after the worker's future has been collected anyway.
        if member["status"] in {"completed", "failed"} and worker_timing_file.is_file():
            try:
                worker_timing = json.loads(worker_timing_file.read_text(encoding="utf-8")).get(
                    "wall_seconds"
                )
            except (OSError, ValueError):
                pass
        summary.append(
            {
                "member": member["member"],
                "seed": member["seed"],
                "status": member["status"],
                "days_recorded": len(records),
                "trading_and_eod_seconds": round(trade, 4),
                "checkpoint_count": len(checkpoints),
                "checkpoint_seconds": round(cp_time, 4),
                "checkpoint_bytes": sum(int(r.get("checkpoint_bytes") or 0) for r in checkpoints),
                "checkpoint_overhead_fraction": round(cp_time / (trade + cp_time), 5)
                if trade + cp_time
                else 0,
                "worker_wall_seconds": worker_timing,
            }
        )
    temp = output / "timing_summary.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    os.replace(temp, output / "timing_summary.csv")


def _checkpoint_pointer(directory: Path) -> dict | None:
    path = directory / "checkpoints" / "checkpoint_latest.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _member_is_complete(directory: Path) -> bool:
    pointer = _checkpoint_pointer(directory)
    return bool(
        pointer
        and pointer.get("status") == "complete"
        and (directory / "daedalus.duckdb").is_file()
    )


def _validate_recovery(root: Path, output: Path, manifest: dict) -> list[dict]:
    """Check every frozen YAML and source snapshot before modifying any run."""
    if not isinstance(manifest.get("members"), list) or not manifest["members"]:
        raise ValueError("Manifest has no ensemble members")
    suite_pairs(manifest)
    expected_source = (root / "input" / "ensembles" / output.name).resolve()
    historical = expected_source / "historical_ohlcv.csv"
    expected_hash = manifest.get("historical_sha256")
    if expected_hash is not None and (
        not historical.is_file() or _sha256(historical) != expected_hash
    ):
        raise ValueError("Frozen ensemble historical data changed or disappeared")
    seen: set[str] = set()
    members = manifest["members"]
    for member in members:
        name = member.get("member")
        if not isinstance(name, str) or re.fullmatch(r"member_\d{6}", name) is None or name in seen:
            raise ValueError("Invalid or duplicated ensemble member name")
        seen.add(name)
        folder = Path(member["run_dir"]).resolve()
        if folder != (output / name).resolve():
            raise ValueError(f"Ensemble member output path changed: {name}")
        config = (root / "input" / member["config"]).resolve()
        if config.parent != expected_source or not config.is_file():
            raise ValueError(f"Frozen scenario missing: {name}")
        if _sha256(config) != member["config_sha256"]:
            raise ValueError(f"Frozen scenario was modified: {name}")
        loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
        if loaded["seed"] != member["seed"]:
            raise ValueError(f"Frozen seed disagrees with manifest: {name}")
        if member.get("role") == "replay" and not 0 < member["pause_after_day"] < loaded["days"]:
            raise ValueError(f"Invalid replay pause boundary: {name}")
    return members


def resume_ensemble(
    *,
    root: Path,
    ensemble_dir: Path,
    workers: int = 2,
    checkpoint_every: int | None = None,
    register_results: bool = True,
) -> Path:
    """Recover an interrupted ensemble, preserving completed member directories.

    Incomplete members with a paused checkpoint resume after the last stored EoD.
    Those without a checkpoint restart from their original frozen scenario.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(root).resolve()
    output = Path(ensemble_dir)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    base = (root / "output" / "ensembles").resolve()
    if output.parent != base:
        raise ValueError("The ensemble directory must be directly under output/ensembles")
    path = output / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No ensemble manifest at {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    members = _validate_recovery(root, output, manifest)
    interval = (
        manifest.get("checkpoint_every", 10) if checkpoint_every is None else checkpoint_every
    )
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint-every must be a nonnegative integer")
    if workers > len(members):
        raise ValueError("workers cannot exceed ensemble member count")
    # Detect completed runs from actual durable state, not potentially stale manifest statuses.
    source_commit = git_commit(root)
    todo = []
    for member in members:
        directory = Path(member["run_dir"])
        if _member_is_complete(directory):
            member["status"] = "completed"
            continue
        pointer = _checkpoint_pointer(directory)
        if pointer and pointer.get("status") in {"paused", "terminal"}:
            member["_resume_from_checkpoint"] = True
            member["status"] = "pending"
            todo.append(member)
        else:
            # Preserve diagnostics and any partial database; restart in a clean member folder.
            directory.mkdir(parents=True, exist_ok=True)
            if any(directory.iterdir()):
                archive = output / "recovery_archive"
                archive.mkdir(exist_ok=True)
                candidate = archive / (member["member"] + "_" + uuid.uuid4().hex[:8])
                directory.rename(candidate)
                member["previous_attempt"] = str(candidate)
                directory.mkdir(exist_ok=False)
            member.pop("_resume_from_checkpoint", None)
            member["status"] = "pending"
            todo.append(member)
        member["_checkpoint_every"] = interval
        member["_source_commit"] = source_commit
    manifest["workers"] = workers
    manifest["checkpoint_every"] = interval
    manifest["members"] = [_public_member(m) for m in members]
    if todo and "counterfactual_suite" in manifest:
        manifest.pop("counterfactual_validation", None)
        (output / REPORT_NAME).unlink(missing_ok=True)
    _write_json(path, manifest)
    if not todo:
        _write_timing_summary(output, members)
        print(f"Ensemble {output.name}: all {len(members)} members already complete.", flush=True)
        suite_status = _finish_suite(output, manifest)
        if suite_status not in (None, "PASS"):
            raise RuntimeError(f"Counterfactual suite {suite_status}: {output / REPORT_NAME}")
        return output
    tracks = {
        m["member"]: _WorkerProgress(
            Path(m["run_dir"]) / "worker_console.log",
            days=int(
                yaml.safe_load((root / "input" / m["config"]).read_text(encoding="utf-8"))["days"]
            ),
        )
        for m in todo
    }
    started = time.monotonic()
    print(
        f"Recovering {output.name}: {len(todo)} unfinished of {len(members)} members, "
        f"{workers} workers, periodic checkpoint interval {interval} EoDs",
        flush=True,
    )
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(_execute_member, root=root, member=m, python=sys.executable): m
            for m in todo
        }
        last_report = 0.0
        while pending:
            finished, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            if time.monotonic() - last_report >= 5.0:
                _display_progress(output=output, members=todo, tracks=tracks, started=started)
                last_report = time.monotonic()
            for future in finished:
                member = pending.pop(future)
                name = member["member"]
                try:
                    _, code = future.result()
                except BaseException as exc:
                    code = 127
                    member["error"] = repr(exc)
                if code == 0 and not _member_is_complete(Path(member["run_dir"])):
                    code = 126
                    member["error"] = "Worker returned zero but final checkpoint is not complete"
                member["exit_code"] = code
                member["status"] = "completed" if code == 0 else "failed"
                if code:
                    failures.append(name)
                elif register_results and "PYTEST_CURRENT_TEST" not in os.environ:
                    try:
                        from marketsim.database.run_registry import observe_stage

                        observe_stage(
                            root=root,
                            stage_dir=Path(member["run_dir"]),
                            status="completed",
                            scenario_name=Path(
                                manifest.get("source_config") or member["config"]
                            ).name,
                        )
                    except Exception as exc:
                        member["registry_warning"] = str(exc)
                manifest["members"] = [_public_member(m) for m in members]
                _write_json(path, manifest)
                _write_timing_summary(output, members)
                if sys.stdout.isatty():
                    print()
                print(f"Recovered {name}: {member['status']} (exit={code})", flush=True)
    _display_progress(output=output, members=todo, tracks=tracks, started=started, final=True)
    suite_status = _finish_suite(output, manifest)
    if failures:
        raise RuntimeError(
            f"Ensemble recovery: {len(failures)} member(s) failed: {', '.join(failures)}"
        )
    if suite_status not in (None, "PASS"):
        raise RuntimeError(f"Counterfactual suite {suite_status}: {output / REPORT_NAME}")
    return output
