"""Single entry point for Daedalus simulations and prepared datasets."""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import yaml
from dotenv import load_dotenv

from input.config import (
    ScenarioConfigurationError,
    create_run_directory,
    load_config,
)
from marketsim.analysis.report import MarketRealismReport
from marketsim.database.ikaros.complete_cutoff import (
    CappedIkarosConnection,
    freshness_only_issues,
    latest_complete_wig20_cutoff,
)
from marketsim.database.ikaros.ikaros_local import (
    CachedIkarosConnection,
    stage_local_ikaros,
    validate_wig20_snapshot,
)
from marketsim.database.ikaros.ikaros_queries import connect
from marketsim.database.prepared_snapshot_restore import restore_historical_csv
from marketsim.ensemble.runner import resume_ensemble, run_ensemble
from marketsim.market.historical_prices import load_historical_prices, load_simulation_dates
from marketsim.risk.calibration_sync import (
    GreeksCalibrationSetupError,
    sync_greeks_calibration,
)
from marketsim.risk.daily_calibration import DailyCalibratedSimulator
from marketsim.scenarios.gpw import prepare as prepare_gpw
from marketsim.scenarios.prepared_cache import PreparedDatasetCache
from marketsim.scenarios.wig20 import prepare as prepare_wig20
from marketsim.scenarios.wig20_options import derivative_coverage_destination
from marketsim.simulator import Simulator
from marketsim.simulator.checkpoint import (
    CheckpointError,
    extend_run,
    latest_stage_dir,
    prepare_run_inputs,
    report_from_checkpoint,
    resume_run,
    run_days,
    validate_checkpoint_serializable,
)
from run.reporting import report_after_completion

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
DATASETS = {
    "wig20": ("wig20.yaml", "wig20_auto.yaml", prepare_wig20),
    "gpw": ("gpw.yaml", "gpw_auto.yaml", prepare_gpw),
    "newconnect": ("newconnect.yaml", "newconnect_auto.yaml", prepare_gpw),
}


def kwargs_for(func: Callable, config: dict) -> dict:
    params = inspect.signature(func).parameters
    return {key: value for key, value in config.items() if key in params}


def _promote_prepared_files(
    *,
    work_root: Path,
    generated_file: str,
    cache: PreparedDatasetCache,
    dataset: str,
    settings: dict,
) -> None:
    """Publish a prepared YAML/CSV pair and roll back on cache-store failure."""
    sources = [
        (
            work_root / "input" / "market_data" / f"{dataset}_auto.ohlcv.csv",
            INPUT_DIR / "market_data" / f"{dataset}_auto.ohlcv.csv",
        ),
        (work_root / "input" / generated_file, INPUT_DIR / generated_file),
    ]
    # Keep stock-selection diagnostics for the same prepared data revision.
    excluded = work_root / "input" / "market_data" / f"{dataset}_excluded.csv"
    if excluded.is_file():
        sources.append((excluded, INPUT_DIR / "market_data" / excluded.name))
    backups: list[tuple[Path, Path | None]] = []
    try:
        for index, (source, target) in enumerate(sources):
            if not source.is_file():
                raise FileNotFoundError(f"Preparatory output missing: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = None
            if target.is_file():
                backup = work_root / f"backup_{index}"
                shutil.copy2(target, backup)
            backups.append((target, backup))
            temporary_target = target.with_name(target.name + ".incoming")
            try:
                shutil.copy2(source, temporary_target)
                os.replace(temporary_target, target)
            finally:
                temporary_target.unlink(missing_ok=True)
        cache.record_preparation(dataset=dataset, settings=settings, yaml_name=generated_file)
    except Exception:
        for target, backup in reversed(backups):
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                os.replace(backup, target)
        raise


def prepare_dataset(
    name: str,
    *,
    refresh_data: bool = False,
    source: str = "duckdb",
    ikaros_db: Path | None = None,
    run_dir: Path | None = None,
) -> tuple[str, bool]:
    """Prepare a dataset once; save derivative diagnostics to this run only."""
    settings_file, generated_file, prepare = DATASETS[name]
    settings = load_config(settings_file)

    cache = PreparedDatasetCache(root=ROOT)
    realism_enabled = settings.get("market_realism", {}).get("enabled", True)
    # Reuse a complete snapshot before trying to open Ikaros.  This also
    # preserves the generated market universe while agent settings evolve.
    if not refresh_data and cache.use_if_fresh(
        dataset=name, settings=settings, yaml_name=generated_file
    ):
        return generated_file, realism_enabled
    if source == "duckdb":
        if name not in {"wig20", "newconnect"}:
            raise ValueError(
                "Local Ikaros preparation is currently implemented for WIG20 and NewConnect only"
            )
        snapshot = stage_local_ikaros(
            source_path=ikaros_db or (INPUT_DIR / "market_data" / "ikaros.duckdb"),
            cache_path=cache.db_path,
        )
        print(f"Ikaros market-data snapshot imported: {cache.db_path}")
        if name == "newconnect":
            if "SECURITIES" not in snapshot.table_rows:
                raise ValueError(
                    "Ikaros's SECURITIES venue catalog is missing. "
                    "NewConnect requires active securities with VENUE='NC'."
                )
            with TemporaryDirectory(prefix="daedalus_local_prepare_", dir=ROOT) as temp:
                work_root = Path(temp)
                with CachedIkarosConnection(cache_path=cache.db_path) as connection:
                    _, cutoff, count = prepare(connection, settings, work_root, dataset=name)
                _promote_prepared_files(
                    work_root=work_root,
                    generated_file=generated_file,
                    cache=cache,
                    dataset=name,
                    settings=settings,
                )
            print(f"Prepared NewConnect locally: {generated_file}; cutoff={cutoff}; stocks={count}")
            return generated_file, realism_enabled
        cutoff, issues = validate_wig20_snapshot(
            cache_path=cache.db_path,
            settings=settings,
            previous_yaml=INPUT_DIR / generated_file,
        )
        latest_index_date = cutoff
        if cutoff is None or (issues and not freshness_only_issues(issues)):
            details = "\n  - ".join(issues)
            raise RuntimeError(
                f"Ikaros local snapshot through {cutoff} is not yet a complete "
                f"WIG20 input. Prepared simulation cache is untouched.\n  - {details}"
            )
        rejected: list[str] = []
        if issues:
            cutoff, rejected = latest_complete_wig20_cutoff(
                cache_path=cache.db_path,
                latest_index_date=latest_index_date,
                settings=settings,
            )
        with TemporaryDirectory(prefix="daedalus_local_prepare_", dir=ROOT) as temp:
            work_root = Path(temp)
            with CachedIkarosConnection(cache_path=cache.db_path) as connection:
                source_connection = (
                    CappedIkarosConnection(connection=connection, cutoff=cutoff)
                    if cutoff < latest_index_date
                    else connection
                )
                with derivative_coverage_destination(
                    run_dir / "wig20_derivative_coverage.csv" if run_dir is not None else None
                ):
                    _, prepared_cutoff, detail = prepare(source_connection, settings, work_root)
                if prepared_cutoff != cutoff:
                    raise RuntimeError(
                        "Prepared cutoff differs from validated complete cutoff: "
                        f"expected {cutoff}, got {prepared_cutoff}"
                    )
            _promote_prepared_files(
                work_root=work_root,
                generated_file=generated_file,
                cache=cache,
                dataset=name,
                settings=settings,
            )
        if cutoff < latest_index_date:
            simulation_start = load_simulation_dates(
                {**settings, "start_date": (cutoff + timedelta(days=1)).isoformat()}
            )[0]
            explanation = "; ".join(issues[:3] or rejected[:3]) or (
                "incomplete newer stock/index trading sessions"
            )
            print(
                f"WARNING: Newer Ikaros data through {latest_index_date} are not fully "
                f"aligned ({explanation}). Using latest complete WIG20 cutoff "
                f"{cutoff}; first simulation session {simulation_start}."
            )
        print(f"Prepared WIG20 locally: {generated_file}; cutoff={cutoff}; index={detail:.2f}")
        return generated_file, realism_enabled

    try:
        connection = connect()
    except Exception as exc:
        raise RuntimeError(f"Cannot connect to Ikaros Snowflake: {exc}") from exc

    try:
        with derivative_coverage_destination(
            run_dir / "wig20_derivative_coverage.csv"
            if run_dir is not None and name == "wig20"
            else None
        ):
            if name == "newconnect":
                prepared_path, cutoff, detail = prepare(connection, settings, ROOT, dataset=name)
            else:
                prepared_path, cutoff, detail = prepare(connection, settings, ROOT)
    finally:
        connection.close()

    cache.record_preparation(dataset=name, settings=settings, yaml_name=generated_file)

    if name == "wig20":
        print(f"Prepared WIG20: {prepared_path}; cutoff={cutoff}; index close={detail:.2f}")
    elif name == "newconnect":
        print(f"Prepared NewConnect: {prepared_path}; cutoff={cutoff}; stocks={detail}")
    else:
        print(f"Prepared GPW: {prepared_path}; cutoff={cutoff}; markets={detail}")

    return generated_file, realism_enabled


class ScenarioInputError(Exception):
    """A normal, actionable setup problem rather than a simulator exception."""


def _historical_input_path(*, scenario: dict) -> Path | None:
    """Get an enabled scenario's historical CSV path without opening it."""
    settings = scenario.get("historical_prices") or {}
    if not settings.get("enabled", False):
        return None
    configured = settings.get("path")
    if not configured or not isinstance(configured, (str, Path)):
        raise ScenarioInputError(
            "Historical prices are enabled, but their CSV path is missing in the YAML."
        )
    path = Path(configured)
    return path if path.is_absolute() else INPUT_DIR / path


def _local_ikaros_sources() -> list[Path]:
    """Look only in conventional locations; never scan arbitrary user files."""
    candidates = (
        INPUT_DIR / "market_data" / "ikaros.duckdb",
        ROOT.parent / "Ikaros" / "input" / "market_data" / "ikaros.duckdb",
        ROOT.parent / "ikaros" / "input" / "market_data" / "ikaros.duckdb",
    )
    return [path for path in candidates if path.is_file()]


def _has_snowflake_settings() -> bool:
    """Do not attempt an interactive or unauthenticated external connection."""
    if not os.getenv("SNOWFLAKE_ACCOUNT") or not os.getenv("SNOWFLAKE_USER"):
        return False
    authenticator = os.getenv("SNOWFLAKE_AUTHENTICATOR", "snowflake")
    return authenticator not in {"snowflake", "username_password_mfa"} or bool(
        os.getenv("SNOWFLAKE_PASSWORD")
    )


def ensure_historical_input(*, config_file: str, scenario: dict) -> bool:
    """Prepare a missing generated dataset CSV; return True if YAML was rebuilt.

    No Ikaros input or Snowflake login is required when the file is present.
    A dated, matching prepared cache is accepted even when it is old: the
    explicit generated YAML is a reproducible snapshot, not a latest-data query.
    """
    path = _historical_input_path(scenario=scenario)
    if path is None or (path.is_file() and path.stat().st_size > 0):
        return False

    generated_names = {f"{name}_auto.yaml": name for name in ("wig20", "newconnect")}
    dataset = generated_names.get(Path(config_file).name)
    if dataset is None:
        raise ScenarioInputError(
            f"Required historical prices are missing: {path.name}. "
            "Provide the file specified by historical_prices.path and try again."
        )

    label = "WIG20" if dataset == "wig20" else "NewConnect"
    print(f"{label} historical prices are not installed. Checking reusable market data...")
    cache = PreparedDatasetCache(root=ROOT)
    try:
        if restore_historical_csv(
            cache_path=cache.db_path,
            output_path=path,
            dataset=dataset,
            scenario=scenario,
        ):
            print(f"Restored matching {label} history from the local DuckDB cache.")
            return False
    except (OSError, ValueError, duckdb.Error):
        print("The local market cache is unavailable; checking other data sources.")

    failures: list[str] = []
    for source in _local_ikaros_sources():
        print(f"Preparing {dataset} from local Ikaros data: {source}")
        try:
            prepare_dataset(dataset, source="duckdb", ikaros_db=source)
        except (OSError, RuntimeError, ValueError, duckdb.Error) as exc:
            detail = str(exc).splitlines()[0][:140]
            failures.append(f"Local Ikaros data need an update: {detail}")
        else:
            if path.is_file() and path.stat().st_size > 0:
                return True

    if _has_snowflake_settings():
        print(f"Preparing {dataset} from configured Snowflake market data...")
        try:
            prepare_dataset(dataset, source="snowflake")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            detail = str(exc).splitlines()[0][:140]
            failures.append(f"Snowflake preparation needs attention: {detail}")
        else:
            if path.is_file() and path.stat().st_size > 0:
                return True

    reason = "\n".join(failures)
    if reason:
        reason += "\n"
    raise ScenarioInputError(
        f"{reason}A real {label} simulation needs historical Ikaros data. "
        "Put a complete ikaros.duckdb in input/market_data/ or configure "
        "Snowflake in .env. Then run the same command again. "
        "No empty simulation was started."
    )


def _verify_simulation_config(*, config_file: str, config: dict) -> None:
    """Reject preparation-only YAMLs before any run directory is created."""
    if not isinstance(config.get("markets"), dict) or not config["markets"]:
        name = Path(config_file).name
        if name == "wig20.yaml":
            instruction = "Use: python -m run.simulation_main --dataset wig20"
        elif name == "gpw.yaml":
            instruction = "Use: python -m run.simulation_main --dataset gpw"
        else:
            instruction = "Choose a market scenario from input/, e.g. market_structure.yaml"
        raise ScenarioConfigurationError(
            f"'{name}' contains no markets, so it cannot be simulated directly. {instruction}"
        )


def check_scenarios() -> bool:
    """Check every input YAML and include without starting a simulation.

    This is a configuration preflight, not a guarantee of available market data
    or a substitute for actually executing each scenario.
    """
    filenames = sorted(path.name for path in INPUT_DIR.glob("*.yaml"))
    ready = 0
    needs_history: list[str] = []
    settings_only: list[str] = []
    invalid: list[tuple[str, str]] = []

    for name in filenames:
        try:
            config = load_config(name)
            if not isinstance(config.get("markets"), dict) or not config["markets"]:
                settings_only.append(name)
                continue
            history = _historical_input_path(scenario=config)
            if history is not None and (not history.is_file() or history.stat().st_size == 0):
                needs_history.append(name)
            ready += 1
        except (ScenarioConfigurationError, ScenarioInputError) as exc:
            invalid.append((name, str(exc)))

    print(f"Scenario check: {ready} runnable YAML configurations parsed successfully.")
    print(f"Preparation/settings YAMLs: {len(settings_only)} (not run directly).")
    if needs_history:
        print(
            f"Historical input needed: {len(needs_history)} scenarios "
            "(their YAML is valid, but its CSV is not installed)."
        )
        print("  " + ", ".join(needs_history))
    if invalid:
        print(f"Configuration problems: {len(invalid)}")
        for name, message in invalid:
            print(f"  {name}: {message}")
    else:
        print("All top-level YAML files and referenced templates loaded successfully.")
    print("No simulations, database writes, or external connections were started.")
    return not invalid


def _print_extension_hint(*, run_dir: Path, additional_days: int = 10) -> None:
    """Show a ready-to-run extension command after completed checkpointed runs."""
    directory = Path(run_dir).resolve()
    print(f"\nTo continue this simulation for another {additional_days} trading sessions:")
    print(f'python -m run.simulation_main --continue "{directory}" --extend-days {additional_days}')


def run_simulation(
    config_file: str,
    *,
    realism_enabled: bool = False,
    stop_after_day: int | None = None,
    run_dir: Path | None = None,
) -> None:
    config = load_config(config_file)
    _verify_simulation_config(config_file=config_file, config=config)
    if ensure_historical_input(config_file=config_file, scenario=config):
        config = load_config(config_file)
        _verify_simulation_config(config_file=config_file, config=config)

    try:
        historical = load_historical_prices(config=config, config_dir=INPUT_DIR)
    except (OSError, ValueError) as exc:
        raise ScenarioInputError(
            f"Cannot load historical prices for '{Path(config_file).name}': "
            f"{str(exc).splitlines()[0] if str(exc).splitlines() else type(exc).__name__}. "
            "Check the CSV in input/market_data/. No simulation was started."
        ) from exc
    try:
        simulation_dates = load_simulation_dates(config)
    except ValueError as exc:
        raise ScenarioConfigurationError(
            f"Invalid simulation calendar in '{Path(config_file).name}': {exc}"
        ) from exc

    if stop_after_day is not None and not 1 <= stop_after_day <= int(config["days"]):
        raise ScenarioConfigurationError(f"--stop-after-day must be between 1 and {config['days']}")

    output_dir = run_dir if run_dir is not None else create_run_directory()
    with (output_dir / "market_structure.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, default_flow_style=False)

    config["output_dir"] = output_dir
    local_checkpointing = (config.get("database") or {}).get("driver", "duckdb") == "duckdb"
    if local_checkpointing:
        # Freeze the historical inputs for every checkpointed run, not only planned pauses.
        persisted = {key: value for key, value in config.items() if key != "output_dir"}
        prepare_run_inputs(config=persisted, input_dir=INPUT_DIR, run_dir=output_dir)
    elif stop_after_day is not None:
        raise CheckpointError("--stop-after-day currently requires a local DuckDB repository")

    sim_kwargs = kwargs_for(Simulator, config)
    sim_kwargs["historical_ohlcv_by_symbol"] = historical
    sim_kwargs["simulation_dates"] = simulation_dates

    realism_enabled = realism_enabled or config.get("market_realism", {}).get("enabled", False)
    realism_report = MarketRealismReport() if realism_enabled else None
    sim_kwargs["market_realism_report"] = realism_report

    print(f"Historical series loaded: {len(historical)} instruments")
    if simulation_dates is not None and len(simulation_dates) > 0:
        print(
            f"Simulation calendar: {len(simulation_dates)} sessions, "
            f"{simulation_dates[0]} to {simulation_dates[-1]}"
        )
    print("Output directory:", output_dir)

    simulator = DailyCalibratedSimulator(risk_var=config.get("risk_var"), **sim_kwargs)
    original_greeks_id = (config.get("risk_greeks") or {}).get("calibration_id")
    completed = False
    try:
        sync_greeks_calibration(simulator, config)
        if (config.get("risk_greeks") or {}).get("calibration_id") != original_greeks_id:
            persisted = {key: value for key, value in config.items() if key != "output_dir"}
            if local_checkpointing:
                prepare_run_inputs(config=persisted, input_dir=INPUT_DIR, run_dir=output_dir)
            else:
                with (output_dir / "market_structure.yaml").open("w", encoding="utf-8") as stream:
                    yaml.safe_dump(persisted, stream, sort_keys=False, default_flow_style=False)
        if local_checkpointing:
            validate_checkpoint_serializable(simulator=simulator)
            completed = run_days(simulator=simulator, stop_after_day=stop_after_day)
        else:
            simulator.run()
            completed = True
            if realism_report is not None:
                report = realism_report.generate(simulator, output_dir)
                print(f"Market realism report: {report['symbol'].nunique()} instruments analyzed")
    finally:
        try:
            simulator.close_loggers()
        finally:
            close = getattr(simulator.repository, "close", None)
            if callable(close):
                close()

    if not completed:
        print(
            f"Simulation paused; resume with: python -m run.simulation_main --continue {output_dir}"
        )
        return

    report_after_completion(run_dir=output_dir)
    if local_checkpointing:
        _print_extension_hint(run_dir=output_dir)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Daedalus market simulations")
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="YAML file in input (default: market_structure.yaml)",
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        help="Prepare and simulate a market dataset from Ikaros",
    )
    parser.add_argument(
        "--check-scenarios",
        action="store_true",
        help="Check all scenario YAMLs and included templates without simulating",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare the selected dataset without running the simulation",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Ignore the local market-data cache and fetch again from Snowflake",
    )
    parser.add_argument(
        "--source",
        choices=("snowflake", "duckdb"),
        default="duckdb",
        help="For --dataset, prepare from Snowflake or staged local Ikaros DuckDB",
    )
    parser.add_argument(
        "--ikaros-db",
        type=Path,
        help="Optional immutable Ikaros DuckDB snapshot (default: input/market_data/ikaros.duckdb)",
    )
    parser.add_argument(
        "--continue",
        dest="continue_run",
        type=Path,
        help="Resume, extend or report from an existing checkpointed run directory",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Private output directory for a standalone simulation/replay",
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        help="Run this many independently seeded simulations",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Maximum concurrent ensemble worker processes (default: 1)",
    )
    parser.add_argument(
        "--ensemble-seed",
        type=int,
        help="First member seed (default: seed from selected YAML)",
    )
    parser.add_argument(
        "--resume-ensemble",
        type=Path,
        help="Complete unfinished members of an existing ensemble in place",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Ensemble EoD checkpoint interval (default: 10, 0 disables)",
    )
    parser.add_argument(
        "--stop-after-day",
        type=int,
        help="Pause immediately after this 1-based EoD; resume in the same run directory",
    )
    parser.add_argument(
        "--recover-checkpoint",
        action="store_true",
        help="On resume, DISCARD later DB changes and roll back to the checkpoint copy",
    )
    parser.add_argument(
        "--extend-days",
        type=int,
        help="Extend a completed simulation by N more trading sessions, preserving old reports",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate complete reports from the latest EoD checkpoint without trading",
    )
    parser.add_argument(
        "--agent-report-only",
        action="store_true",
        help="Regenerate agent plots from the latest EoD checkpoint without trading",
    )
    args = parser.parse_args(argv)
    if args.checkpoint_every is not None and args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be 0 or a positive integer")
    if args.resume_ensemble is not None:
        if (
            args.config
            or args.dataset
            or args.continue_run is not None
            or args.ensemble_size is not None
            or args.ensemble_seed is not None
            or args.run_dir is not None
            or args.stop_after_day is not None
            or args.prepare_only
            or args.check_scenarios
            or args.refresh_data
            or args.ikaros_db is not None
            or args.recover_checkpoint
            or args.extend_days is not None
            or args.report_only
            or args.agent_report_only
        ):
            parser.error("--resume-ensemble accepts only --workers and --checkpoint-every")
        try:
            output = resume_ensemble(
                root=ROOT,
                ensemble_dir=args.resume_ensemble,
                workers=args.workers,
                checkpoint_every=args.checkpoint_every,
            )
        except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
            parser.exit(2, f"Ensemble recovery failed: {exc}\n")
        print(f"Ensemble complete: {output}")
        return
    if args.checkpoint_every is not None and args.ensemble_size is None:
        parser.error("--checkpoint-every requires --ensemble-size or --resume-ensemble")
    if args.continue_run is not None and (
        args.run_dir is not None
        or args.ensemble_size is not None
        or args.workers != 1
        or args.ensemble_seed is not None
    ):
        parser.error("--continue cannot be combined with ensemble or --run-dir")
    if args.ensemble_size is None and (args.workers != 1 or args.ensemble_seed is not None):
        parser.error("--workers and --ensemble-seed require --ensemble-size")
    if args.ensemble_size is not None and args.run_dir is not None:
        parser.error("--run-dir is managed automatically for ensemble members")
    if args.ensemble_size is not None and args.stop_after_day is not None:
        parser.error("--stop-after-day is not supported in ensemble mode yet")
    if args.ensemble_size is not None and args.prepare_only:
        parser.error("--prepare-only cannot be combined with --ensemble-size")
    if args.run_dir is not None and (args.run_dir / "market_structure.yaml").exists():
        parser.error(f"Run directory already contains a simulation: {args.run_dir}")

    if args.continue_run is not None:
        continue_dir = args.continue_run
        if not continue_dir.is_dir() and continue_dir.parent == Path("."):
            continue_dir = ROOT / "output" / continue_dir
        if (
            args.config
            or args.dataset
            or args.prepare_only
            or args.check_scenarios
            or args.refresh_data
            or args.ikaros_db is not None
            or args.source != "duckdb"
        ):
            parser.error("--continue cannot be combined with a scenario or dataset selection")
        actions = sum((args.extend_days is not None, args.report_only, args.agent_report_only))
        if actions > 1:
            parser.error("Choose only one of --extend-days, --report-only, --agent-report-only")
        if actions and args.recover_checkpoint:
            parser.error("--recover-checkpoint is only for resuming a paused run")
        if args.extend_days is not None and args.extend_days <= 0:
            parser.error("--extend-days must be a positive number of sessions")
        if actions and args.stop_after_day is not None:
            parser.error("--stop-after-day is only for resuming an existing paused simulation")
        try:
            if args.extend_days is not None:
                target = extend_run(run_dir=continue_dir, additional_days=args.extend_days)
                print(f"Extended simulation: {target}")
                report_after_completion(run_dir=target)
                _print_extension_hint(run_dir=target)
            elif args.report_only or args.agent_report_only:
                target = report_from_checkpoint(
                    run_dir=continue_dir,
                    agent_only=args.agent_report_only,
                )
                print(f"Reports generated in {target}")
                if args.report_only:
                    report_after_completion(run_dir=target)
            else:
                finished = resume_run(
                    run_dir=continue_dir,
                    stop_after_day=args.stop_after_day,
                    recover=args.recover_checkpoint,
                )
                if finished:
                    completed_stage = latest_stage_dir(run_dir=continue_dir)
                    report_after_completion(run_dir=completed_stage)
                    _print_extension_hint(run_dir=completed_stage)
        except (CheckpointError, ValueError, OSError) as exc:
            parser.exit(2, f"Checkpoint operation failed: {exc}\n")
        return
    if (
        args.recover_checkpoint
        or args.extend_days is not None
        or args.report_only
        or args.agent_report_only
    ):
        parser.error("--extend-days, --report-only and --recover-checkpoint require --continue")

    if args.check_scenarios:
        if (
            args.config
            or args.dataset
            or args.prepare_only
            or args.refresh_data
            or args.stop_after_day is not None
            or args.ensemble_size is not None
            or args.run_dir is not None
        ):
            parser.error("--check-scenarios cannot be combined with a simulation or dataset")
        try:
            success = check_scenarios()
        except OSError as exc:
            parser.exit(2, f"Scenario check could not read input/: {exc}\n")
        if not success:
            parser.exit(2, "Scenario check found configuration problems.\n")
        return

    if args.dataset and args.config:
        parser.error("Specify either a YAML configuration or --dataset, not both")
    if args.prepare_only and not args.dataset:
        parser.error("--prepare-only requires --dataset")
    if args.prepare_only and args.stop_after_day is not None:
        parser.error("--stop-after-day cannot be combined with --prepare-only")
    if args.refresh_data and not args.dataset:
        parser.error("--refresh-data requires --dataset")
    if args.source == "duckdb" and args.refresh_data:
        parser.error("--source duckdb imports local data automatically; omit --refresh-data")
    if args.ikaros_db is not None and args.source != "duckdb":
        parser.error("--ikaros-db requires --source duckdb")

    prepared_run_dir: Path | None = None
    if args.dataset:
        if not args.prepare_only and args.ensemble_size is None:
            prepared_run_dir = args.run_dir or create_run_directory()
            if args.run_dir is not None:
                prepared_run_dir.mkdir(parents=True, exist_ok=True)
        try:
            config_file, realism_enabled = prepare_dataset(
                args.dataset,
                refresh_data=args.refresh_data,
                source=args.source,
                ikaros_db=args.ikaros_db,
                run_dir=prepared_run_dir,
            )
        except ScenarioConfigurationError as exc:
            if prepared_run_dir is not None and not any(prepared_run_dir.iterdir()):
                prepared_run_dir.rmdir()
            parser.exit(2, f"Daedalus setup: {exc}\n")
        except (FileNotFoundError, RuntimeError, ValueError, duckdb.Error) as exc:
            if prepared_run_dir is not None and not any(prepared_run_dir.iterdir()):
                prepared_run_dir.rmdir()
            if args.source != "duckdb":
                raise
            parser.exit(2, f"Local Ikaros preparation failed:\n{exc}\n")
        if args.prepare_only:
            return
    else:
        config_file = args.config or "market_structure.yaml"
        realism_enabled = False

    try:
        if args.ensemble_size is not None:
            try:
                output = run_ensemble(
                    root=ROOT,
                    config_file=config_file,
                    size=args.ensemble_size,
                    workers=args.workers,
                    base_seed=args.ensemble_seed,
                    checkpoint_every=(
                        10 if args.checkpoint_every is None else args.checkpoint_every
                    ),
                )
            except (ValueError, RuntimeError, FileNotFoundError) as exc:
                parser.exit(2, f"Ensemble failed: {exc}\n")
            print(f"Ensemble complete: {output}")
            return
        if args.run_dir is not None and prepared_run_dir is None:
            prepared_run_dir = args.run_dir
            if (prepared_run_dir / "market_structure.yaml").exists():
                parser.error(f"Run directory already contains a simulation: {prepared_run_dir}")
            prepared_run_dir.mkdir(parents=True, exist_ok=True)
        if args.stop_after_day is None:
            run_simulation(config_file, realism_enabled=realism_enabled, run_dir=prepared_run_dir)
        else:
            run_simulation(
                config_file,
                realism_enabled=realism_enabled,
                stop_after_day=args.stop_after_day,
                run_dir=prepared_run_dir,
            )
    except (
        ScenarioConfigurationError,
        ScenarioInputError,
        GreeksCalibrationSetupError,
        CheckpointError,
    ) as exc:
        parser.exit(2, f"Daedalus setup: {exc}\n")


if __name__ == "__main__":
    main()
