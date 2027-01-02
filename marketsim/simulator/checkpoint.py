"""EOD checkpoints, deterministic resume, and immutable run extensions.

Checkpoint payloads use trusted local Python pickle. Never load a third-party
checkpoint: the SHA256 checks detect corruption, not malicious pickle code.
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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from loguru import logger

from marketsim.database.checkpoint_storage import close_local_repository
from marketsim.database.repositories.factory import create_repository
from marketsim.loggers.basic import SubjectLogger, setup_agent_logger, setup_market_logger, terminal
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


def _save_random_state(simulator=None) -> dict[str, Any]:
    # Production random streams and IDs live in the pickled Simulator graph.
    # Only legacy standalone fixtures require process-global state snapshots.
    if simulator is not None and hasattr(simulator, "id_generator"):
        return {"simulator_ids": simulator.id_generator.snapshot()}

    rng: dict[str, Any] = {
        "python": random.getstate(),
        "numpy_legacy": np.random.get_state(),
        "ids": id_generator.snapshot(),
    }
    if "torch" in sys.modules:
        import torch

        rng["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_random_state(rng: dict[str, Any], simulator=None) -> None:
    if simulator is not None and hasattr(simulator, "id_generator"):
        expected = rng.get("simulator_ids")
        if expected is None or simulator.id_generator.snapshot() != expected:
            raise CheckpointError("Simulator ID allocator disagrees with checkpoint")
        return  # Do not modify another simulation's global RNG or IDs.
    if "torch_cpu" in rng:
        import torch

        torch.set_rng_state(rng["torch_cpu"])
        if "torch_cuda" in rng:
            if not torch.cuda.is_available():
                raise CheckpointError("Checkpoint requires CUDA to restore Torch RNG")
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy_legacy"])
    id_generator.restore_snapshot(rng["ids"])


def _all_markets(simulator: DailyCalibratedSimulator) -> list[Any]:
    """Managed registry owns all venues, including expired ones."""
    if hasattr(simulator, "_lifecycle_views"):
        return list(simulator.markets.values())
    # Standalone legacy fixtures may still have venue references.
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
    # The original implementation forbade the final boundary. That restriction
    # prevented extending a completed simulation without replaying its final day.
    if not 0 < next_day <= simulator.days:
        raise CheckpointError("Checkpoint must follow a valid completed EoD")
    state = getattr(simulator, "_session_state", None)
    if state is not None and (
        state != "closed"
        or simulator.day != next_day - 1
        or simulator.current_time != simulator.sim_time
    ):
        raise CheckpointError(f"Simulator is not closed at EoD {next_day}")
    history = getattr(simulator, "_matching_backend_history", None)
    if history is not None and (
        type(history) is not list
        or len(history) != next_day
        or any(name not in ("python", "rust") for name in history)
    ):
        raise CheckpointError("Matching-engine history disagrees with completed EoD")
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
    """Detach handles, preserving shared agent/market references and RNG state."""
    try:
        import cloudpickle
    except ImportError as exc:
        raise CheckpointError("Install the project's cloudpickle dependency") from exc

    changed: list[tuple[Any, str, Any]] = []

    def detach(subject: Any, key: str, replacement: Any = None) -> None:
        if hasattr(subject, key):
            changed.append((subject, key, getattr(subject, key)))
            setattr(subject, key, replacement)

    rng = _save_random_state(simulator)
    try:
        # Idle workers are runtime-only; restore the live executor after
        # serializing so periodic checkpoints need not restart the pool.
        detach(simulator, "_agent_decision_executor")
        detach(simulator, "_market_execution_executor")
        # Deployment selection is not economic state. Re-resolve on continuation.
        detach(simulator, "_matching_backend_spec")
        detach(simulator, "_participant_order_view_cache")
        detach(simulator, "_hbl_belief_cache")
        detach(simulator, "_phase_timings")  # Completed CSVs own diagnostic state.
        detach(simulator, "repository")
        detach(simulator, "logger")
        calibration = getattr(simulator, "daily_risk_calibration", None)
        if calibration is not None:
            detach(calibration, "repository")
        for agent in simulator.agents.values():
            detach(agent, "repository")
            detach(agent, "logger")
            detach(agent, "output_dir", ".")
        for market in _all_markets(simulator):
            detach(market, "repository")
            detach(market, "logger")
            detach(market, "output_dir", ".")
            detach(market, "order_book")
            detach(market, "_session_matching_backend")
            detach(market, "event_queue")
            detach(market, "_completed_order_flow_index")
            detach(market, "_resting_observation_cache")
            detach(market, "_public_order_flow_cache", (None, None, {}))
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
    """Detect unsupported strategy state before executing trading days."""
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
    """Freeze Ikaros data and resolved config so a run is portable and extendable."""
    frozen = copy.deepcopy(config)
    frozen.pop("output_dir", None)
    history = frozen.get("historical_prices") or {}
    if history.get("enabled", False):
        raw_path = Path(history["path"])
        source = raw_path if raw_path.is_absolute() else input_dir / raw_path
        if not source.is_file():
            raise CheckpointError(f"Historical input file is missing: {source}")
        directory = run_dir / "inputs"
        directory.mkdir(exist_ok=True)
        target = directory / "historical_ohlcv.csv"
        shutil.copy2(source, target)
        history["path"] = "inputs/historical_ohlcv.csv"
    with (run_dir / "market_structure.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(frozen, stream, sort_keys=False)


def save_checkpoint(*, simulator: DailyCalibratedSimulator, next_day: int) -> Path:
    """Atomically publish a consistent EoD state and DuckDB snapshot.

    This works at *both* intermediate and terminal EOD boundaries.
    Never publishes the latest pointer until state and database are durable.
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
    terminal_eod = next_day == simulator.days
    try:
        state_file = temp / "state.pickle"
        with state_file.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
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
        history = getattr(simulator, "_matching_backend_history", None)
        if history is not None:
            # Provenance only: neither the past selection nor the optional
            # wheel version constrains the resumed deployment.
            manifest["matching_backend_by_day"] = list(history)
        _atomic_json(temp / "manifest.json", manifest)
        temp.rename(target)
        _atomic_json(
            snapshots / LATEST_FILE,
            {
                "checkpoint": target.name,
                "next_day": next_day,
                "status": "terminal" if terminal_eod else "paused",
            },
        )
        terminal.write(f"\nCheckpoint saved after EoD {next_day}: {target}\n")
        return target
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def _load_manifest(run_dir: Path) -> tuple[Path, dict[str, Any], str]:
    latest = run_dir / "checkpoints" / LATEST_FILE
    if not latest.is_file():
        raise CheckpointError(f"No checkpoint found in {run_dir}")
    pointer = json.loads(latest.read_text(encoding="utf-8"))
    status = pointer.get("status")
    if status not in {"paused", "terminal", "complete"}:
        raise CheckpointError(f"Checkpoint status is not resumable: {status!r}")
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
    return directory, manifest, status


def _close_checkpoint_loggers(*, simulator: DailyCalibratedSimulator) -> None:
    for actor in simulator.agents.values():
        SubjectLogger.close_actor(actor=actor)
    for market in _all_markets(simulator):
        SubjectLogger.close_actor(actor=market)


def _close_checkpoint_runtime(*, simulator: DailyCalibratedSimulator) -> None:
    try:
        _close_checkpoint_loggers(simulator=simulator)
    finally:
        if simulator.repository is not None:
            close_local_repository(repository=simulator.repository)


def _bind_live_repository(*, simulator: DailyCalibratedSimulator, run_dir: Path) -> None:
    _close_checkpoint_loggers(simulator=simulator)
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
        market.order_book = None
        market.event_queue = None
    for agent in simulator.agents.values():
        agent.repository = repository
        agent.output_dir = run_dir
        agent.logger = setup_agent_logger(agent=agent, output_dir=run_dir)


def _validate_detached_matching_state(*, simulator: DailyCalibratedSimulator) -> None:
    """A load must start with no session book, worker pool or engine selection."""
    if any(
        getattr(simulator, name, None) is not None
        for name in (
            "_agent_decision_executor",
            "_market_execution_executor",
            "_matching_backend_spec",
        )
    ):
        raise CheckpointError("Checkpoint retained a live execution backend")
    for market in _all_markets(simulator):
        if any(
            getattr(market, name, None) is not None
            for name in ("order_book", "event_queue", "_session_matching_backend")
        ):
            raise CheckpointError(
                f"Checkpoint retained a live book or queue for market {market.asset_id}"
            )


def load_checkpoint(
    *, run_dir: Path, recover: bool = False, allow_complete: bool = False
) -> tuple[DailyCalibratedSimulator, int]:
    """Restore a trusted checkpoint without invoking agent/market constructors.

    A completed checkpoint can only be loaded explicitly for a report or an
    extension stage. Ordinary --continue still requires a paused checkpoint.
    """
    run_dir = run_dir.resolve()
    directory, manifest, status = _load_manifest(run_dir)
    if status != "paused" and not allow_complete:
        raise CheckpointError("This run is already complete; use --extend-days or --report-only")
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if manifest["python"] != expected_python:
        raise CheckpointError(f"Python {expected_python} != checkpoint {manifest['python']}")
    if _source_digest() != manifest["source_sha256"]:
        raise CheckpointError("Daedalus source differs from the checkpoint version")
    installed = _versions()
    for name, old_version in manifest.get("packages", {}).items():
        if installed.get(name) != old_version:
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
        for suffix in (".wal", ".tmp"):
            (run_dir / f"daedalus.duckdb{suffix}").unlink(missing_ok=True)
        shutil.copy2(saved_db, active_db)

    with state_file.open("rb") as stream:
        payload = pickle.load(stream)
    simulator = payload["simulator"]
    next_day = int(payload["next_day"])
    if next_day != manifest["next_day"] or simulator.days != manifest["total_days"]:
        raise CheckpointError("Serialized runtime disagrees with EoD manifest")
    if manifest.get("matching_backend_by_day") != getattr(
        simulator, "_matching_backend_history", None
    ):
        raise CheckpointError("Matching-engine history disagrees with checkpoint manifest")
    _validate_detached_matching_state(simulator=simulator)
    try:
        _bind_live_repository(simulator=simulator, run_dir=run_dir)
        _restore_random_state(payload["rng"], simulator)
        _check_eod(simulator, next_day)
    except BaseException as error:
        try:
            _close_checkpoint_runtime(simulator=simulator)
        except Exception as cleanup_error:
            error.add_note(f"Checkpoint cleanup also failed: {cleanup_error}")
        raise
    return simulator, next_day


def mark_complete(*, run_dir: Path) -> None:
    latest = run_dir / "checkpoints" / LATEST_FILE
    if latest.is_file():
        pointer = json.loads(latest.read_text(encoding="utf-8"))
        if pointer.get("status") not in {"terminal", "complete"}:
            raise CheckpointError("Cannot mark an intermediate checkpoint complete")
        pointer["status"] = "complete"
        _atomic_json(latest, pointer)


def _finish_checkpointed_run(
    *, run_dir: Path, agent_only: bool = False, allow_intermediate: bool = False
) -> None:
    """Report from the persisted EoD graph; never reuse an invalidated live DB handle."""
    simulator, next_day = load_checkpoint(run_dir=run_dir, allow_complete=True)
    try:
        terminal_checkpoint = next_day == simulator.days
        if not terminal_checkpoint and not allow_intermediate:
            raise CheckpointError("Normal completion reports require a terminal EoD checkpoint")
        if not terminal_checkpoint:
            # A report of an intermediate pause is a snapshot *through that day*.
            # Plot routines that align candles with session dates must not see the
            # sessions that have not yet been simulated.
            simulator.days = next_day
            if simulator.simulation_dates is not None:
                simulator.simulation_dates = simulator.simulation_dates[:next_day]
                for market in _all_markets(simulator):
                    market.simulation_dates = simulator.simulation_dates
        if agent_only:
            from marketsim.plot.report_session import ReportSession
            from marketsim.utils.phase_timings import PhaseTimings

            timings = PhaseTimings.for_simulator(simulator, refresh=True)
            timings.begin_day(-1)
            with ReportSession(
                repository=simulator.repository, agent_ids=simulator.agents, timings=timings
            ):
                for agent in simulator.agents.values():
                    agent.show_summary()
        else:
            simulator.end_sim()
            realism = simulator.market_realism_report
            if realism is not None:
                report = realism.generate(simulator, run_dir)
                terminal.write(f"\nMarket realism report: {report['symbol'].nunique()} assets\n")
    finally:
        _close_checkpoint_runtime(simulator=simulator)
    if terminal_checkpoint:
        mark_complete(run_dir=run_dir)


def _reopen_periodic_repository(simulator: DailyCalibratedSimulator) -> None:
    """Rebind shared DuckDB after save_checkpoint closed it at the EoD barrier.

    This is deliberately not _bind_live_repository: that helper resets the
    agent/market books for loading a *serialized* simulator. Here the live
    simulator must retain its state until the next SoD.
    """
    from marketsim.database.repositories.factory import create_repository

    directory = Path(simulator.output_dir).resolve()
    repository = create_repository(driver="duckdb", output_dir=directory)
    simulator.repository = repository
    calibration = getattr(simulator, "daily_risk_calibration", None)
    if calibration is not None:
        calibration.repository = repository
    for agent in simulator.agents.values():
        agent.repository = repository
    for market in _all_markets(simulator):
        market.repository = repository


def _record_ensemble_timing(
    simulator: DailyCalibratedSimulator,
    *,
    day: int,
    trading_seconds: float,
    checkpoint_seconds: float | None,
    checkpoint_bytes: int | None,
) -> None:
    """Append one durable, comparable timing row per fully completed day."""
    if os.environ.get("DAEDALUS_ENSEMBLE_WORKER") != "1":
        return
    directory = Path(simulator.output_dir).resolve()
    record = {
        "day": day,
        "trading_and_eod_seconds": round(trading_seconds, 6),
        "checkpoint_seconds": round(checkpoint_seconds, 6)
        if checkpoint_seconds is not None
        else None,
        "checkpoint_bytes": checkpoint_bytes,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (directory / "ensemble_timings.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _trim_periodic_checkpoints(directory: Path, *, keep: int = 2) -> None:
    """Keep the active checkpoint plus its predecessor to bound disk usage."""
    snapshots = directory / "checkpoints"
    pointer = snapshots / LATEST_FILE
    if not pointer.is_file():
        return
    current = json.loads(pointer.read_text(encoding="utf-8")).get("checkpoint")
    all_days = sorted(
        (p for p in snapshots.glob("day_*") if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    )
    protected = {current} | {p.name for p in all_days[:keep]}
    for checkpoint in all_days:
        if checkpoint.name not in protected:
            shutil.rmtree(checkpoint)


def run_days(
    *,
    simulator: DailyCalibratedSimulator,
    start_day: int = 0,
    stop_after_day: int | None = None,
) -> bool:
    """Run sessions and checkpoint after *every* final EoD, before plotting."""
    if not 0 <= start_day < simulator.days:
        raise ValueError("Invalid resume start day")
    if stop_after_day is not None and not start_day < stop_after_day <= simulator.days:
        raise ValueError(f"--stop-after-day must be > {start_day} and <= {simulator.days}")
    raw_interval = os.environ.get("DAEDALUS_CHECKPOINT_EVERY", "0")
    try:
        interval = int(raw_interval)
    except ValueError as exc:
        raise ValueError("DAEDALUS_CHECKPOINT_EVERY must be an integer") from exc
    if interval < 0:
        raise ValueError("DAEDALUS_CHECKPOINT_EVERY cannot be negative")
    try:
        terminal.write("\nStarting or resuming simulation...\n")
        for day in range(start_day, simulator.days):
            day_started = time.perf_counter()
            terminal.write(f"\nRunning day {day + 1} out of {simulator.days}\n")
            simulator.sod(day=day)
            for step in range(simulator.sim_time):
                simulator.logger.info("Simulation step start: {}.", step)
                simulator.step()
                simulator.show_progress_bar(step)
            simulator.eod(day=day)
            if simulator.market_realism_report is not None:
                simulator.market_realism_report.collect_day(simulator, day)
            trading_seconds = time.perf_counter() - day_started
            is_last = day + 1 == simulator.days
            needs_checkpoint = not is_last and (
                stop_after_day == day + 1 or (interval and (day + 1) % interval == 0)
            )
            checkpoint_seconds = None
            checkpoint_bytes = None
            if needs_checkpoint:
                cp_started = time.perf_counter()
                checkpoint = save_checkpoint(simulator=simulator, next_day=day + 1)
                if stop_after_day != day + 1:
                    _reopen_periodic_repository(simulator)
                checkpoint_seconds = time.perf_counter() - cp_started
                checkpoint_bytes = sum(
                    p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()
                )
                _trim_periodic_checkpoints(Path(simulator.output_dir))
            if not is_last:
                _record_ensemble_timing(
                    simulator,
                    day=day + 1,
                    trading_seconds=trading_seconds,
                    checkpoint_seconds=checkpoint_seconds,
                    checkpoint_bytes=checkpoint_bytes,
                )
            else:
                final_trading_seconds = trading_seconds
            if stop_after_day == day + 1 and not is_last:
                return False

        run_dir = Path(simulator.output_dir).resolve()
        cp_started = time.perf_counter()
        checkpoint = save_checkpoint(simulator=simulator, next_day=simulator.days)
        _record_ensemble_timing(
            simulator,
            day=simulator.days,
            trading_seconds=final_trading_seconds,
            checkpoint_seconds=time.perf_counter() - cp_started,
            checkpoint_bytes=sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()),
        )
        _trim_periodic_checkpoints(run_dir)
        terminal.write("\nSimulation complete. Preparing summary from final checkpoint...\n")
        _close_checkpoint_loggers(simulator=simulator)
        _finish_checkpointed_run(run_dir=run_dir)
        terminal.write("\nSummary complete.\n")
        return True
    finally:
        try:
            simulator._close_workers()
        finally:
            _close_checkpoint_loggers(simulator=simulator)


def resume_run(
    *,
    run_dir: Path,
    stop_after_day: int | None = None,
    recover: bool = False,
) -> bool:
    """Resume a planned stop; do not reprepare market data."""
    _, run_dir = _root_and_source(run_dir, allow_incomplete=True)
    if (run_dir / "report_snapshot.json").exists():
        raise CheckpointError("A report snapshot cannot be resumed as a simulation")
    # A worker may crash after its terminal checkpoint, while building reports.
    # Recover the complete EoD state and finish reports rather than rerunning trading.
    _, _, checkpoint_status = _load_manifest(run_dir)
    if checkpoint_status == "terminal" and os.environ.get("DAEDALUS_ENSEMBLE_WORKER") == "1":
        restored, _ = load_checkpoint(run_dir=run_dir, recover=recover, allow_complete=True)
        _close_checkpoint_runtime(simulator=restored)
        _finish_checkpointed_run(run_dir=run_dir)
        return True
    simulator, next_day = load_checkpoint(run_dir=run_dir, recover=recover)
    try:
        if os.environ.get("DAEDALUS_ENSEMBLE_WORKER") == "1":
            # Timings beyond the restored EoD belong to discarded trading work.
            timings = run_dir / "ensemble_timings.jsonl"
            if timings.is_file():
                previous = timings.read_text(encoding="utf-8").splitlines()
                retained = []
                for line in previous:
                    row = json.loads(line)
                    if int(row["day"]) <= next_day:
                        retained.append(line)
                timings.write_text(
                    "\n".join(retained) + ("\n" if retained else ""), encoding="utf-8"
                )
        return run_days(simulator=simulator, start_day=next_day, stop_after_day=stop_after_day)
    finally:
        _close_checkpoint_runtime(simulator=simulator)


def _root_and_source(run_dir: Path, *, allow_incomplete: bool = False) -> tuple[Path, Path]:
    """Choose the latest completed extension of a root run, if present."""
    run_dir = run_dir.resolve()
    metadata_file = run_dir / "extension_state.json"
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        # A relocated run remains portable: infer the enclosing run directory
        # from extensions/<stage> before consulting the old absolute path.
        root = (
            run_dir.parent.parent
            if run_dir.parent.name == "extensions"
            else Path(metadata["root_run"]).resolve()
        )
        return root, run_dir
    root = run_dir
    extensions = root / "extensions"
    if not extensions.is_dir():
        return root, root
    children = sorted((p for p in extensions.iterdir() if p.is_dir()), reverse=True)
    if not children:
        return root, root
    # If the most recent stage is incomplete, refuse to skip it. The user can
    # resume that stage explicitly rather than accidentally forking stale data.
    newest = children[0]
    _, manifest, status = _load_manifest(newest)
    if status != "complete" and not allow_incomplete:
        raise CheckpointError(
            f"Most recent extension is not complete: {newest}. Resume it explicitly."
        )
    return root, newest


def latest_stage_dir(*, run_dir: Path) -> Path:
    """Return the active stage of a run for post-completion reporting."""
    return _root_and_source(run_dir, allow_incomplete=True)[1]


def _branch_from_checkpoint(*, source: Path, target: Path, allow_paused: bool = False) -> int:
    """Copy a validated, exact-EoD state into a new isolated run directory."""
    if target.exists():
        raise CheckpointError(f"Refusing to overwrite existing output: {target}")
    directory, manifest, status = _load_manifest(source)
    if status == "paused" and allow_paused:
        pass
    elif status not in {"terminal", "complete"}:
        raise CheckpointError("Run must reach its final EoD before extension")
    elif int(manifest["next_day"]) != int(manifest["total_days"]):
        raise CheckpointError(
            "This run has no final-EoD checkpoint (older Daedalus versions "
            "only checkpointed intermediate pauses). It cannot be extended safely."
        )
    # Verify the original checkpoint's source and checksums *before* copying.
    source_state = directory / "state.pickle"
    source_db = directory / "daedalus.duckdb"
    if _hash_file(source_state) != manifest["state_sha256"]:
        raise CheckpointError("Source checkpoint state checksum mismatch")
    if _hash_file(source_db) != manifest["db_sha256"]:
        raise CheckpointError("Source checkpoint database checksum mismatch")
    if _source_digest() != manifest["source_sha256"]:
        raise CheckpointError("Daedalus source differs from the checkpoint version")
    if manifest["python"] != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise CheckpointError("Python version differs from source checkpoint")
    if manifest.get("packages") != _versions():
        raise CheckpointError("Package versions differ from source checkpoint")

    try:
        target.mkdir(parents=True)
        snapshot_target = target / "checkpoints" / directory.name
        shutil.copytree(directory, snapshot_target)
        shutil.copy2(source_db, target / "daedalus.duckdb")
        _atomic_json(
            target / "checkpoints" / LATEST_FILE,
            {
                "checkpoint": directory.name,
                "next_day": manifest["next_day"],
                "status": "paused" if status == "paused" else "terminal",
            },
        )
        # A branched run needs the same scenario and existing actor identity
        # audit for counterfactual validation. Neither may be regenerated from
        # a changed configuration or the currently installed matching engine.
        for filename in ("market_structure.yaml", "actor_id_plan.json"):
            if (source / filename).is_file():
                shutil.copy2(source / filename, target / filename)
        if (source / "inputs").is_dir():
            shutil.copytree(source / "inputs", target / "inputs")
        return int(manifest["next_day"])
    except BaseException:
        if target.exists():
            shutil.rmtree(target)
        raise


def extend_run(*, run_dir: Path, additional_days: int) -> Path:
    """Extend the last completed stage without modifying its DB or reports."""
    if additional_days <= 0:
        raise CheckpointError("--extend-days must be positive")
    root, source = _root_and_source(run_dir)
    if (source / "report_snapshot.json").exists():
        raise CheckpointError("A report snapshot cannot be extended as a simulation")
    _, manifest, status = _load_manifest(source)
    if status != "complete":
        raise CheckpointError("Cannot extend a run before completing its final EoD reports")
    if int(manifest["next_day"]) != int(manifest["total_days"]):
        raise CheckpointError("Cannot extend an old run without a terminal-EoD checkpoint")
    old_days = int(manifest["next_day"])
    new_days = old_days + additional_days
    target = root / "extensions" / f"through_day_{new_days:04d}"
    _branch_from_checkpoint(source=source, target=target)

    simulator = None
    committed = False
    try:
        # Do not call Simulator.__init__(), or reinitialize strategies or the RNG.
        simulator, next_day = load_checkpoint(run_dir=target, allow_complete=True)
        if next_day != old_days or simulator.days != old_days:
            raise CheckpointError("Source checkpoint does not match the requested extension")
        cfg_path = target / "market_structure.yaml"
        if not cfg_path.exists():
            raise CheckpointError("Frozen market_structure.yaml is missing")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        old_dates = simulator.simulation_dates
        if old_dates is not None:
            from marketsim.market.historical_prices import load_simulation_dates

            new_dates = load_simulation_dates({**cfg, "days": new_days})
            if new_dates is None or list(new_dates[:old_days]) != list(old_dates):
                raise CheckpointError("Extended calendar does not preserve prior trading sessions")
            simulator.simulation_dates = new_dates
            for market in _all_markets(simulator):
                market.simulation_dates = new_dates
        simulator.days = new_days
        # FX rates must be explicit for every new day; silently carrying the
        # previous rate would break portfolio valuation and determinism.
        for agent in simulator.agents.values():
            provider = getattr(agent, "fx_rate_provider", None)
            base = getattr(agent, "base_currency", "PLN")
            currencies = {
                str(getattr(market, "currency", base))
                for market in getattr(agent, "markets", {}).values()
            }
            currencies.update(
                str(currency) for currency, balance in getattr(agent, "cash", {}).items() if balance
            )
            for currency in currencies - {base}:
                for day in range(old_days, new_days):
                    try:
                        if provider is None:
                            raise KeyError("No FXRateProvider")
                        provider.get_rate(day=day, base=currency, quote=base)
                    except (KeyError, ValueError) as exc:
                        raise CheckpointError(
                            f"Missing {currency}/{base} FX rate for extension day {day}: {exc}"
                        ) from exc
        cfg["days"] = new_days
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        _atomic_json(
            target / "extension_state.json",
            {
                "root_run": str(root),
                "source_run": str(source),
                "from_day": old_days,
                "to_day": new_days,
            },
        )
        # Publish a new, internally consistent *paused* checkpoint at the
        # extension boundary. This makes an interrupted extension resumable
        # without touching the 40-day source checkpoint or replaying trading.
        boundary_dir = target / "checkpoints" / f"day_{old_days:04d}"
        shutil.rmtree(boundary_dir)
        save_checkpoint(simulator=simulator, next_day=old_days)
        committed = True
        _close_checkpoint_runtime(simulator=simulator)
        simulator, next_day = load_checkpoint(run_dir=target)
        run_days(simulator=simulator, start_day=next_day)
        return target
    finally:
        if simulator is not None:
            _close_checkpoint_runtime(simulator=simulator)
        if not committed and target.exists():
            # Calendar/FX/preflight errors happen before the extension can be
            # resumed; never leave a phantom newest stage hiding older runs.
            shutil.rmtree(target)


def report_from_checkpoint(*, run_dir: Path, agent_only: bool = False) -> Path:
    """Create a fresh report version from the latest complete EOD snapshot.

    Original trading data and plots are left entirely untouched; all reports
    are generated against a private copy of the EOD database.
    """
    _, source = _root_and_source(run_dir, allow_incomplete=True)
    reports = source / "reports"
    version = 1
    while (reports / f"rebuild_{version:04d}").exists():
        version += 1
    target = reports / f"rebuild_{version:04d}"
    _branch_from_checkpoint(source=source, target=target, allow_paused=True)
    _atomic_json(
        target / "report_snapshot.json",
        {"source_run": str(source), "agent_only": agent_only},
    )
    _finish_checkpointed_run(run_dir=target, agent_only=agent_only, allow_intermediate=True)
    return target
