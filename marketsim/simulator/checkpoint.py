"""Portable, explicit EoD stop/resume support for local DuckDB simulations.

A checkpoint is written only between a fully completed EoD and the next SoD.
No simulator/market/agent constructors execute when reloading state. Data is
trusted local Python pickle; NEVER load checkpoints received from strangers.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import random
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from loguru import logger

from marketsim.database.checkpoint_storage import close_local_repository
from marketsim.database.repositories.factory import create_repository
from marketsim.loggers.basic import setup_agent_logger, setup_market_logger, terminal
from marketsim.utils.id_generator import id_generator

if TYPE_CHECKING:
    from marketsim.risk.daily_calibration import DailyCalibratedSimulator

SCHEMA_VERSION = 1
LATEST_FILE = "checkpoint_latest.json"


class CheckpointError(RuntimeError):
    """An incomplete, incompatible, or non-resumable checkpoint."""


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_digest() -> str:
    """Require the same application source on another machine, without Git."""
    root = _repo_root()
    digest = hashlib.sha256()
    for directory in (root / "marketsim", root / "run"):
        for path in sorted(directory.rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    for path in (root / "input" / "config.py", root / "pyproject.toml"):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    names = ("duckdb", "numpy", "pandas", "cloudpickle", "torch")
    found = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not-installed"
    return found


def _save_random_state() -> dict[str, Any]:
    rng: dict[str, Any] = {
        "python": random.getstate(),
        "numpy_legacy": np.random.get_state(),
        "next_id": id_generator.peek_next_id(),
    }
    # Torch is optional at checkpoint time. Preserve its RNG if already loaded.
    if "torch" in sys.modules:
        import torch

        rng["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_random_state(rng: dict[str, Any]) -> None:
    # Torch import may initialize its runtime. Restore global RNGs afterwards.
    if "torch_cpu" in rng:
        import torch

        torch.set_rng_state(rng["torch_cpu"])
        if "torch_cuda" in rng:
            if not torch.cuda.is_available():
                raise CheckpointError("Checkpoint requires CUDA to restore Torch RNG")
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy_legacy"])
    id_generator.restore_next_id(int(rng["next_id"]))


def _all_markets(simulator: DailyCalibratedSimulator) -> list[Any]:
    """Include expired markets still referenced by an agent."""
    seen: dict[int, Any] = {}
    for market in simulator.markets.values():
        seen[id(market)] = market
    for agent in simulator.agents.values():
        for collection in (agent.markets, agent.abandoned_markets):
            for market in collection.values():
                seen[id(market)] = market
        for attribute in ("option_markets", "underlying_markets", "hedge_futures"):
            for market in getattr(agent, attribute, {}).values():
                seen[id(market)] = market
    return list(seen.values())


def _check_eod(simulator: DailyCalibratedSimulator, next_day: int) -> None:
    if not 0 < next_day < simulator.days:
        raise CheckpointError("Checkpoint must be after EoD and before the final day")
    for agent in simulator.agents.values():
        if agent.eod_status != "closed" or agent.current_day != next_day:
            raise CheckpointError(f"Agent {agent.agent_id} is not closed at EoD {next_day}")
    for market in simulator.markets.values():
        if market.status == "active" and (
            market.eod_status != "closed" or market.current_day != next_day
        ):
            raise CheckpointError(f"Market {market.asset_id} is not closed at EoD {next_day}")
    calibration = getattr(simulator, "daily_risk_calibration", None)
    if calibration is not None and calibration.next_day != next_day:
        raise CheckpointError("Daily risk calibration was not persisted at EoD")


def _serialize_state(simulator: DailyCalibratedSimulator, next_day: int) -> bytes:
    """Detach external handles while preserving the shared agent/market graph.

    Orders and event queues are deliberately omitted: all active markets create
    fresh ones in sod(), and the completed day's orders already live in DuckDB.
    """
    try:
        import cloudpickle
    except ImportError as exc:
        raise CheckpointError("Install the project's cloudpickle dependency") from exc

    changed: list[tuple[Any, str, Any]] = []

    def detach(subject: Any, key: str, replacement: Any = None) -> None:
        if hasattr(subject, key):
            changed.append((subject, key, getattr(subject, key)))
            setattr(subject, key, replacement)

    rng = _save_random_state()
    try:
        detach(simulator, "repository")
        detach(simulator, "logger")
        calibration = getattr(simulator, "daily_risk_calibration", None)
        if calibration is not None:
            detach(calibration, "repository")
        for agent in simulator.agents.values():
            detach(agent, "repository")
            detach(agent, "logger")
            # Output paths are strings, not platform-specific WindowsPath/PosixPath.
            detach(agent, "output_dir", ".")
        for market in _all_markets(simulator):
            detach(market, "repository")
            detach(market, "logger")
            detach(market, "output_dir", ".")
            detach(market, "order_book")
            detach(market, "event_queue")
        detach(simulator, "output_dir", ".")
        try:
            return cloudpickle.dumps(
                {"simulator": simulator, "next_day": next_day, "rng": rng},
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            raise CheckpointError(f"EoD state could not be serialized: {exc}") from exc
    finally:
        for subject, key, original in reversed(changed):
            setattr(subject, key, original)


def validate_checkpoint_serializable(*, simulator: DailyCalibratedSimulator) -> None:
    """Fail early if a newly initialized strategy contains unsupported state.

    This is a preflight: the actual checkpoint is always made only after EoD.
    No DB connections are closed and the live objects are restored afterwards.
    """
    _serialize_state(simulator, next_day=0)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def prepare_run_inputs(*, config: dict, input_dir: Path, run_dir: Path) -> None:
    """Copy the exact Ikaros CSV to the run folder for offline portability.

    Called only when planned checkpoint/resume is enabled. Resolve paths from
    the source input directory, never from current working directory.
    """
    frozen = copy.deepcopy(config)
    frozen.pop("output_dir", None)
    history = frozen.get("historical_prices") or {}
    if history.get("enabled", False):
        raw_path = Path(history["path"])
        source = raw_path if raw_path.is_absolute() else input_dir / raw_path
        if not source.is_file():
            raise CheckpointError(f"Historical input file is missing: {source}")
        directory = run_dir / "inputs"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "historical_ohlcv.csv"
        shutil.copy2(source, target)
        history["path"] = "inputs/historical_ohlcv.csv"
    with (run_dir / "market_structure.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(frozen, stream, sort_keys=False)


def save_checkpoint(*, simulator: DailyCalibratedSimulator, next_day: int) -> Path:
    """Write self-contained checkpoint and consistent DuckDB copy; stop the run.

    On failure no latest pointer is published. No SoD is invoked here.
    """
    _check_eod(simulator, next_day)
    run_dir = Path(simulator.output_dir).resolve()
    db_path = run_dir / "daedalus.duckdb"
    if not db_path.is_file():
        raise CheckpointError("Planned checkpoint requires a local DuckDB repository")
    data = _serialize_state(simulator, next_day)
    snapshots = run_dir / "checkpoints"
    snapshots.mkdir(exist_ok=True)
    target = snapshots / f"day_{next_day:04d}"
    if target.exists():
        raise CheckpointError(f"Refusing to overwrite an existing checkpoint: {target}")
    temp = Path(tempfile.mkdtemp(prefix=".incomplete_", dir=snapshots))
    try:
        state_file = temp / "state.pickle"
        with state_file.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Complete all DB writes, including daily VaR, before making a copy.
        close_local_repository(repository=simulator.repository, flush=True)
        shutil.copy2(db_path, temp / "daedalus.duckdb")
        manifest = {
            "format": SCHEMA_VERSION,
            "boundary": "after_eod_before_sod",
            "next_day": next_day,
            "total_days": simulator.days,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "platform": platform.platform(),
            "source_sha256": _source_digest(),
            "packages": _versions(),
            "state_sha256": _hash_file(state_file),
            "db_sha256": _hash_file(temp / "daedalus.duckdb"),
        }
        _atomic_json(temp / "manifest.json", manifest)
        temp.rename(target)
        _atomic_json(
            snapshots / LATEST_FILE,
            {"checkpoint": target.name, "next_day": next_day, "status": "paused"},
        )
        terminal.write(f"\nCheckpoint saved after EoD {next_day}: {target}\n")
        return target
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def _load_manifest(run_dir: Path) -> tuple[Path, dict[str, Any]]:
    latest = run_dir / "checkpoints" / LATEST_FILE
    if not latest.is_file():
        raise CheckpointError(f"No checkpoint found in {run_dir}")
    pointer = json.loads(latest.read_text(encoding="utf-8"))
    if pointer.get("status") != "paused":
        raise CheckpointError("This run is already complete")
    name = pointer.get("checkpoint")
    if not isinstance(name, str) or not name.startswith("day_") or "/" in name or "\\" in name:
        raise CheckpointError("Invalid checkpoint pointer")
    directory = run_dir / "checkpoints" / name
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("format") != SCHEMA_VERSION
        or manifest.get("boundary") != "after_eod_before_sod"
        or manifest.get("next_day") != pointer.get("next_day")
    ):
        raise CheckpointError("Checkpoint manifest and pointer disagree")
    return directory, manifest


def load_checkpoint(
    *, run_dir: Path, recover: bool = False
) -> tuple[DailyCalibratedSimulator, int]:
    """Validate state and restore a simulator without any market/agent constructors.

    recover=True is an explicit rollback to the last consistent checkpoint,
    discarding work after that checkpoint (including partial trading days).
    """
    run_dir = run_dir.resolve()
    directory, manifest = _load_manifest(run_dir)
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if manifest["python"] != expected_python:
        raise CheckpointError(f"Python {expected_python} != checkpoint {manifest['python']}")
    if _source_digest() != manifest["source_sha256"]:
        raise CheckpointError("Daedalus source differs from the checkpoint version")
    for name, old_version in manifest.get("packages", {}).items():
        if _versions().get(name) != old_version:
            raise CheckpointError(f"{name} version differs from checkpoint: {old_version}")
    state_file = directory / "state.pickle"
    saved_db = directory / "daedalus.duckdb"
    if _hash_file(state_file) != manifest["state_sha256"]:
        raise CheckpointError("Checkpoint runtime state checksum mismatch")
    if _hash_file(saved_db) != manifest["db_sha256"]:
        raise CheckpointError("Checkpoint DuckDB copy checksum mismatch")
    active_db = run_dir / "daedalus.duckdb"
    if not active_db.is_file() or _hash_file(active_db) != manifest["db_sha256"]:
        if not recover:
            raise CheckpointError(
                "Active DuckDB has changed since checkpoint. "
                "Use --recover-checkpoint only to DISCARD later work and roll back."
            )
        # A previous interrupted resumed process may leave a WAL as well.
        for suffix in (".wal", ".tmp"):
            (run_dir / f"daedalus.duckdb{suffix}").unlink(missing_ok=True)
        shutil.copy2(saved_db, active_db)

    # Important: pickle is trusted code execution. The checksum is for accidental
    # corruption, NOT authentication. Only load run folders you created.
    with state_file.open("rb") as stream:
        payload = pickle.load(stream)
    simulator = payload["simulator"]
    next_day = int(payload["next_day"])
    if next_day != manifest["next_day"] or simulator.days != manifest["total_days"]:
        raise CheckpointError("Serialized runtime disagrees with EoD manifest")
    # Open an EXISTING DB. Repository.prepare_tables() is idempotent and does
    # not re-register initial instruments or agents; never construct Simulator.
    repository = create_repository(driver="duckdb", output_dir=run_dir)
    simulator.repository = repository
    simulator.output_dir = run_dir
    simulator.logger = logger.bind()
    calibration = getattr(simulator, "daily_risk_calibration", None)
    if calibration is not None:
        calibration.repository = repository
    (run_dir / "agent_logs").mkdir(exist_ok=True)
    for market in _all_markets(simulator):
        market.repository = repository
        market.output_dir = run_dir
        market.logger = setup_market_logger(market=market, output_dir=run_dir)
        # SoD must create new order queues; do not restore previous-day queues.
        market.order_book = None
        market.event_queue = None
    for agent in simulator.agents.values():
        agent.repository = repository
        agent.output_dir = run_dir
        agent.logger = setup_agent_logger(agent=agent, output_dir=run_dir)
    _restore_random_state(payload["rng"])
    _check_eod(simulator, next_day)
    return simulator, next_day


def mark_complete(*, run_dir: Path) -> None:
    latest = run_dir / "checkpoints" / LATEST_FILE
    if latest.is_file():
        pointer = json.loads(latest.read_text(encoding="utf-8"))
        pointer["status"] = "complete"
        _atomic_json(latest, pointer)


def run_days(
    *,
    simulator: DailyCalibratedSimulator,
    start_day: int = 0,
    stop_after_day: int | None = None,
) -> bool:
    """Return False after a clean EoD pause; True only after final summary."""
    if not 0 <= start_day < simulator.days:
        raise ValueError("Invalid resume start day")
    if stop_after_day is not None and not start_day < stop_after_day <= simulator.days:
        raise ValueError(f"--stop-after-day must be > {start_day} and <= {simulator.days}")
    terminal.write("\nStarting or resuming simulation...\n")
    for day in range(start_day, simulator.days):
        terminal.write(f"\nRunning day {day + 1} out of {simulator.days}\n")
        simulator.sod(day=day)
        for step in range(simulator.sim_time):
            simulator.logger.info("Simulation step start: {}.", step)
            simulator.step()
            simulator.show_progress_bar(step)
        simulator.eod(day=day)
        if simulator.market_realism_report is not None:
            simulator.market_realism_report.collect_day(simulator, day)
        if stop_after_day == day + 1 and day + 1 < simulator.days:
            save_checkpoint(simulator=simulator, next_day=day + 1)
            return False
    terminal.write("\nSimulation complete.\nPreparing summary...\n")
    simulator.end_sim()
    terminal.write("\nSummary complete.\n")
    return True


def resume_run(
    *,
    run_dir: Path,
    stop_after_day: int | None = None,
    recover: bool = False,
) -> bool:
    """Resume in the given existing run directory; never prepare fresh Ikaros."""
    run_dir = run_dir.resolve()
    simulator, next_day = load_checkpoint(run_dir=run_dir, recover=recover)
    finished = False
    try:
        finished = run_days(simulator=simulator, start_day=next_day, stop_after_day=stop_after_day)
        if finished and simulator.market_realism_report is not None:
            report = simulator.market_realism_report.generate(simulator, run_dir)
            terminal.write(f"\nMarket realism report: {report['symbol'].nunique()} assets\n")
    finally:
        close_local_repository(repository=simulator.repository)
    if finished:
        mark_complete(run_dir=run_dir)
    return finished
