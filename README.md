# Daedalus — agent-based financial market simulator

Daedalus is a Python research sandbox for simulating financial markets with heterogeneous trading agents, limit order books, stocks, indices, futures, and options. It builds on PyMarketSim and supports both synthetic scenarios and historical market data from Ikaros.

## Quick start (Windows PowerShell)

You can run a synthetic simulation without a Snowflake account.

```powershell
git clone https://github.com/basschrust/daedalus.git
cd daedalus
py -3.12 -m venv Daedalus
.\Daedalus\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m run.simulation_main
```

The editable installation (`-e`) installs Daedalus and its dependencies from `pyproject.toml`; `[dev]` also installs the testing and linting tools. You do **not** need a separate `pip install -r requirements.txt` command.

The last command runs `input/market_structure.yaml`. Each run creates its own directory under `output/run_YYYYMMDD_HHMMSS/` with its configuration and simulation outputs. The available plots and database artifacts depend on the scenario.

If PowerShell blocks activation, use `.\Daedalus\Scripts\python.exe` instead of `python` in the commands above.

### Optional: install Snowflake support

If you plan to use Snowflake as a historical market-data source or simulation backend, install its optional Python connector alongside the development tools:

```powershell
python -m pip install -e ".[dev,snowflake]"
```

This can be run instead of `python -m pip install -e ".[dev]"` on a fresh environment, or later in the same activated environment. No separate Snowflake CLI installation is required by Daedalus. Snowflake is **not** needed to run synthetic scenarios or a WIG20 simulation using a complete local Ikaros DuckDB snapshot.

## Try another scenario

Choose a YAML configuration from `input/`:

```powershell
python -m run.simulation_main WT_3_markets_1000_2000_by_vol.yaml
```

To run your own scenario, create a YAML configuration in `input/` and pass its filename as the positional argument. Existing YAML-based commands remain supported.

## Run real-market scenarios with Ikaros

The optional `--dataset` argument prepares historical market data from Ikaros, generates the simulation configuration, and runs it through the **same simulator** as synthetic scenarios. The WIG20 dataset uses **local Ikaros DuckDB by default**; select `--source snowflake` explicitly to prepare from Ikaros's Snowflake tables.

```powershell
# WIG20 from a complete local Ikaros DuckDB snapshot (default source)
python -m run.simulation_main --dataset wig20

# WIG20 from Ikaros's Snowflake market-data tables
python -m run.simulation_main --dataset wig20 --source snowflake

# Prepare WIG20 locally without running the simulation
python -m run.simulation_main --dataset wig20 --prepare-only
```

`--dataset gpw` is available for GPW preparation from Snowflake; local Ikaros DuckDB preparation is currently implemented for WIG20 only:

```powershell
python -m run.simulation_main --dataset gpw --source snowflake
```

Dataset settings live in `input/wig20.yaml` and `input/gpw.yaml`. Preparation creates `wig20_auto.yaml` or `gpw_auto.yaml`, respectively, in `input/`. The generated scenario is a resolved snapshot of the market and agent settings.

### Before the first WIG20 run using Snowflake

**No Daedalus-specific SQL setup is necessary when Snowflake already contains the Ikaros source data.** You do need the following:

1. A Snowflake account and user with permission to sign in, use the configured warehouse, and read the Ikaros market-data schema.
2. An existing warehouse, database, and market-data schema. The source connection defaults are `DAEDALUS_WH`, `DAEDALUS`, and `MARKET_DATA`, respectively; change the environment variables if your account uses different names.
3. Ikaros's required **populated** tables: WIG20 constituents, stock prices, official WIG20 index history, and metadata/history for the selected futures and option contracts. The selected lookback, contract count, and risk calibration requirements must be satisfiable from the data. Daedalus does **not** ingest this historical data or create the Ikaros source tables.
4. Python Snowflake support installed with `python -m pip install -e ".[dev,snowflake]"`.
5. A `.env` file in the project root (not committed to Git) with the connection settings, for example:

```dotenv
SNOWFLAKE_ACCOUNT=your_account_identifier
SNOWFLAKE_USER=your_user
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_WAREHOUSE=DAEDALUS_WH
SNOWFLAKE_DATABASE=DAEDALUS
SNOWFLAKE_SCHEMA=MARKET_DATA
# Optional, if needed by your organization:
# SNOWFLAKE_ROLE=your_role
# SNOWFLAKE_AUTHENTICATOR=snowflake
```

The defaults above are used by Daedalus's **Ikaros source** connection. If your organization requires a different supported authenticator, configure `SNOWFLAKE_AUTHENTICATOR` accordingly; password requirements depend on the chosen authenticator. Never commit `.env` or credentials.

A Snowflake administrator may need to provision the warehouse, database, schema, user/role and access privileges beforehand. The source user needs permission to use the warehouse/database/schema and `SELECT` the necessary source tables. **You do not need to install Python packages inside Snowflake** for this workflow; the connector runs on your computer.

To verify that the source is suitable without running trading sessions:

```powershell
python -m run.simulation_main --dataset wig20 --source snowflake --prepare-only
```

Preparation can fail if the required market data, derivative metadata, trading sessions, or calibrated risk inputs are missing, even if the Snowflake connection itself works. Prepare or backfill those records in Ikaros first.

**Snowflake as a simulation database is a separate choice.** The default simulation repository is local DuckDB, even when Ikaros history was prepared from Snowflake. If a custom scenario configures `database.driver: snowflake`, Daedalus's Snowflake repository creates a separate run-specific schema (derived from `SIMULATION` and the run directory name) and its simulation tables. That account/role therefore also needs schema-creation and table-creation privileges in the target database. A read-only Ikaros source role is insufficient for this optional simulation backend. Local-DuckDB checkpoint/extension commands documented below do not apply to a Snowflake-backed run.

### Run WIG20 with one command

```powershell
python -m run.simulation_main wig20_auto.yaml
```

`wig20_auto.yaml` is a generated **description of a real-market snapshot**, not the price data itself. The OHLCV CSV is intentionally not committed to Git. When that CSV is missing, Daedalus tries these steps automatically:

1. Restore the **matching**, dated historical snapshot from `input/market_data/market_cache.duckdb` without downloading anything.
2. If available, prepare from `input/market_data/ikaros.duckdb` or the sibling `Ikaros` project's snapshot.
3. If Snowflake credentials are already configured, prepare using Ikaros in Snowflake.

The command then runs the simulation with the resulting input. A genuine WIG20 simulation is not possible if **none** of those historical sources is available; in that case, the command explains which source is needed and stops before creating an empty run directory. It does **not** substitute made-up market prices.

For explicit local preparation, you can still use:

```powershell
python -m run.simulation_main --dataset wig20 --source duckdb
```

A complete local Ikaros source must contain the WIG20 constituent calendar, securities, index prices, futures, options and their historical prices. Greek calibration also requires the configured immutable L2 statistics, either already cached or accessible through Snowflake.

## Market realism reports

When enabled in the scenario settings, Daedalus compares simulated stock prices and trading volumes with historical observations. Reports are saved under the run's `market_realism/` directory:

- `market_realism_metrics.csv` — detailed historical versus simulated statistics.
- `market_realism_scorecard.csv` — volatility, volume and turnover ratios, plus differences in correlations.
- `market_realism_diagnostics.csv` — instruments processed and validation errors.

For a custom YAML scenario, enable the report with:

```yaml
market_realism:
  enabled: true
```

The report requires historical OHLCV and sufficient simulated observations. This version generates reports after the simulation; regenerating them from a saved run without simulation is planned separately.

## Pause, checkpoint, and continue a simulation

Long simulations can be **paused safely after a completed end-of-day (EOD)** and resumed later from the same run directory. Checkpointing is currently supported for **local DuckDB** runs; it does not require new YAML settings.

### Stop at a planned day

For example, start a 40-day WIG20 run and stop after the **10th completed simulation day**:

```powershell
python -m run.simulation_main --dataset wig20 --source duckdb --stop-after-day 10
```

`--stop-after-day` uses **1-based completed-day counts**, even though internal day indices start at zero. The simulator completes that day's EOD processing, saves its state and a consistent copy of `daedalus.duckdb`, then stops **before the following start-of-day (SOD)**. It prints the resume command and the run directory, such as `output/run_YYYYMMDD_HHMMSS/`.

Inside that run directory, checkpoints are stored under `checkpoints/day_0010/`, with a `checkpoint_latest.json` pointer in `checkpoints/`. Do not modify or delete these files while the run is paused.

### Continue a paused run

Use the **same run directory**, not a new scenario or dataset:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS
```

Replace `run_YYYYMMDD_HHMMSS` with the directory printed when your simulation paused. A bare run directory name (for example `--continue run_20261203_150000`) is also supported and resolves beneath `output/`.

You can pause the continuation again at a later EOD:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --stop-after-day 20
```

For a 40-day run, this continues from day 11 through day 20 and writes the next checkpoint. Resume again without `--stop-after-day` to finish the remaining days. If the selected stop day is the **final** simulation day, the run finishes normally, saves a terminal EOD checkpoint, and generates its reports.

### Recovery after an interrupted continuation

If a resumed process crashes or is terminated **after** it starts running, the active DuckDB may have changed since the saved checkpoint. Normal `--continue` refuses to overwrite a changed database. When you deliberately want to **discard all work after the latest saved checkpoint**, use:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --recover-checkpoint
```

**Warning:** `--recover-checkpoint` rolls the database back to the last consistent checkpoint and loses any later progress. It does **not** make arbitrary interruption equivalent to a planned `--stop-after-day`; work done since the last checkpoint must be simulated again.

Checkpoint loading verifies the stored state, database checksums, **Python major/minor version, source-code fingerprint, and dependency versions**. Use the same environment and keep the code unchanged while the simulation is paused. Only resume checkpoints you created yourself: the saved runtime state uses Python pickle, which is not safe to load from untrusted sources.

The `--continue` command cannot be combined with `--dataset`, a YAML scenario argument, `--prepare-only`, or a non-DuckDB source. It may be combined with `--stop-after-day`; `--recover-checkpoint` is only valid together with `--continue`.

## Final EOD checkpoints, report snapshots, and extensions

**Only `python -m run.simulation_main` is an entry point.** The checkpoint and reporting modules are internal. For local DuckDB runs, Daedalus automatically saves a **terminal EOD checkpoint before generating any reports**, including for simulations that were not configured with `--stop-after-day`. This preserves the fully settled agent and market state and allows the run to be extended later.

### Extend a completed simulation

Suppose `output/run_YYYYMMDD_HHMMSS` has finished 40 trading sessions. Add **10 more sessions** without replaying the first 40:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --extend-days 10
```

The extension preserves agent inventories, cash, risk calibration, stochastic state, existing trading observations, and original calendar dates. The new simulation continues on days **41–50** and generates reports covering all 50 days. You can run the same command again against the **original** run directory to extend the latest completed stage by another 10 sessions (to day 60).

The original database, configuration, reports, and EOD-40 checkpoint are **not overwritten**. Each extension is stored independently, for example:

```text
output/run_YYYYMMDD_HHMMSS/
  daedalus.duckdb                         # original 40-day database
  checkpoints/day_0040/                  # original terminal EOD state
  agents_multimarket/                    # original 40-day reports
  extensions/
    through_day_0050/
      daedalus.duckdb                     # continued 50-day database
      checkpoints/day_0040/              # extension starting boundary
      checkpoints/day_0050/              # terminal EOD state
      agents_multimarket/                # new full-history reports
      risk_report/
      market_realism/
```

If an extension is interrupted, its separate directory remains recoverable through the **same entry point**. You may specify the extension directory explicitly or pass the original run path to continue the latest paused extension:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --recover-checkpoint
```

Recovery intentionally discards only trading work performed **after the last checkpoint of the selected stage**. It does not roll back or overwrite previous completed stages. You should only use it after checking that no other process is writing to the stage's DuckDB.

### Generate reports without trading

You can render a fresh, **versioned report snapshot** from a paused or completed EOD checkpoint:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --report-only
```

For **agent portfolio plots only**, use:

```powershell
python -m run.simulation_main --continue output/run_YYYYMMDD_HHMMSS --agent-report-only
```

Each invocation creates a distinct directory such as `reports/rebuild_0001/`, `reports/rebuild_0002/` within the selected latest stage. Reporting uses a separate copy of the EOD database and does not execute SOD/EOD trading or change the original checkpoint. The original reports and trading history remain untouched.

**Limitations:** Extensions require a checkpoint created by this version at the **final EOD** of a local DuckDB simulation. Older completed runs with only an intermediate checkpoint cannot safely be extended. The same Python version, dependency versions, and Daedalus source fingerprint are required. Dates follow the original trading calendar; existing derivative contracts are preserved, but additional listings are not created automatically. For instruments denominated in a foreign currency, corresponding FX rates must also cover the added sessions. Extension stages store independent DuckDB copies, so plan for extra disk space.

## Concurrent agent decisions (within a simulation)

The default remains sequential. To enable the decision worker pool on Windows:

```powershell
$env:DAEDALUS_AGENT_WORKERS = "4"
python -m run.simulation_main --dataset wig20
```

Or set `DAEDALUS_AGENT_WORKERS=4` in the local `.env`. The stage 5.a
`DAEDALUS_AGENT_BACKEND` setting optionally selects the implementation:

| Backend | Behaviour |
| --- | --- |
| `auto` (default) | One effective worker: in-process; more than one: spawned process pool |
| `serial` | Always in-process, even when the configured worker count exceeds one |
| `process` | Always spawned; a count of one starts one subprocess for nonempty batches |

Worker counts must be positive integers and process workers are capped by the
number of registered actors. The backend is selected once per run/restore.
Observations, order routing and accounting remain coordinator-owned; every
decision completes before routing begins. Matching can independently be
assigned to market workers (see below). The existing ensemble `--workers`
option continues to control independent simulation processes, not the
in-simulation decision pool.

Spawned processes remain alive across trading sessions. Each session refreshes
detached strategy replicas and observation caches from authoritative state.
Profile before enabling multiple workers in production. See
[Stage 5.a agent execution backends](docs/stage5a_agent_backends.md).

## Shared public observations (Stage 5.c)

Spawned agent workers can receive the same immutable incremental public frame
through a reusable, coordinator-owned shared-memory slot, instead of embedding
the entire public payload in every request. Private participant observations,
strategy state, and outboxes continue to use addressed pipes. Set
`DAEDALUS_PUBLIC_OBSERVATION_TRANSPORT=auto` (default: shared for multiple
effective subprocess workers; pipe for one), `shared`, or `pipe` (the Stage 5.b
transport). Serial decisions do not need IPC. With phase profiling enabled,
`decision_ipc_timings.csv` records public payload copies, actual pipe request
bytes, and peak shared allocation by session. See
[Stage 5.c shared public observations](docs/stage5c_shared_public_observations.md)
for lifecycle, limitations and the frozen-input A/B acceptance procedure.

## Scalable end-of-day processing (Stage 5.d)

`DAEDALUS_EOD_MODE=optimized` (default) groups managed DuckDB market and
participant persistence into single-writer transactions, uses bulk inserts for
risk results, and reuses daily VaR scenario revaluations across portfolios.
Detailed order-flow audit retains its independently committed market path.
The economic phases, portfolio arithmetic, calibration and random streams are
unchanged. Set `DAEDALUS_EOD_MODE=legacy` for frozen-input comparisons.
See [Stage 5.d EoD scalability](docs/stage5d_eod_scalability.md) for boundaries,
timing instrumentation and acceptance tests.

## Risk reproducibility validation (Stage 5.e)

Strict replay and worker matrices validate canonical fingerprints of persisted
calibration, VaR, Greeks, scenario exposures and portfolio performance. The
existing economic hashes remain unchanged. Completed runs can be compared
read-only, without simulating again. See
[Stage 5.e risk reproducibility](docs/stage5e_risk_reproducibility.md) for
coverage rules, retrospective commands and passive-control validation.

## Concurrent market matching (within a simulation)

The default remains the sequential Python matching path. The market execution
backend and worker count are independent of the agent backend and worker count:

```dotenv
DAEDALUS_AGENT_BACKEND=auto
DAEDALUS_AGENT_WORKERS=4
DAEDALUS_MARKET_BACKEND=auto
DAEDALUS_MARKET_WORKERS=4
DAEDALUS_PROFILE_PHASES=true
```

On Windows PowerShell, the equivalent temporary market setting is:

```powershell
$env:DAEDALUS_MARKET_BACKEND = "auto"
$env:DAEDALUS_MARKET_WORKERS = "4"
python -m run.simulation_main --dataset wig20
```

| Market execution backend | Behaviour |
| --- | --- |
| `auto` (default) | One effective worker: in-process; more than one: spawned process pool |
| `serial` | Always in-process; positive configured worker count is validated but ignored |
| `process` | Always spawned for nonempty tradable rosters, including one worker |

Process workers are capped by the number of active tradable markets at pool
creation and persist across sessions. Non-tradable indices retain their local
instrument lifecycle. Expiry finishes before observations; decisions finish
before the global seal; matching finishes before the coordinator publishes
traded prices and dependent marks, settles and values portfolios. Only the
closed tick's unordered arrivals and its logical priority seed are transferred;
future instructions remain in the coordinator's EventQueue. Workers send net
resting-order changes, exact quotes and incremental audit receipts to the
coordinator's read-only book replicas. Worker counts do not enter economic
identity, order priority or RNG generation.

The market pool, agent decision pool and ensemble pool remain separate. The
existing single-market `MatchingBackend` is a distinct interface from the
execution scheduler; both execution backends continue to use
`PythonMatchingBackend`. See [Stage 5.b market execution backends](docs/stage5b_market_backends.md)
for configuration, barriers, the Rust integration boundary and acceptance.
Profiling still writes `market_ipc_timings.csv`; profile before expecting a speedup.

## Stage 4.g worker-scaling acceptance

Run the controlled worker matrix from an existing frozen-input simulation:

```powershell
python -m run.benchmark_workers "output\run_20261221_193737"
```

The example directory must be replaced with your chosen completed run.
The command runs 1/1, 4/1, 4/4, 4/8, 8/4 and 8/8 agent/market workers
sequentially plus an EoD checkpoint replay from 8/8 to 1/1. It uses identical
resolved inputs, enables profiling and full accounting reconciliation, and
compares traded ledgers, all published marks, calibration and daily audit
fingerprints. No fresh market-data preparation or .env edits are needed.
See [Stage 4.g acceptance](docs/stage4g_acceptance.md) for the matrix,
custom worker counts, interpretation and completion criteria.

## Parallel ensembles (independent processes)

### Recovering an interrupted ensemble

The orchestrator records the original seed, frozen YAML, and private output
path for every member. After a Windows restart, recover the **same ensemble**:

```powershell
python -m run.simulation_main --resume-ensemble "output\ensembles\ensemble_<id>" --workers 2
```

Completed members are not rerun or overwritten. A member with a valid paused
EoD checkpoint resumes at that boundary, rolling back any later incomplete DB
changes. A member whose final EoD checkpoint is already terminal completes
report generation without repeating trading. A member without a checkpoint
starts again with its original frozen
YAML and root seed. Its previous partial outputs are archived under
`output/ensembles/<id>/recovery_archive/` for diagnostics.

New ensembles create a periodic checkpoint after every **10 completed trading
sessions** (default), plus the final EoD checkpoint. Override with:

```powershell
python -m run.simulation_main --dataset wig20 --ensemble-size 10 --workers 2 --ensemble-seed 10001 --checkpoint-every 5
```

Set `--checkpoint-every 0` to disable periodic snapshots. The checkpoint
operation serializes the simulator and copies its DuckDB, so smaller intervals
trade more I/O for less computation lost after interruption. The current and
previous periodic checkpoints are retained; completed runs keep their final
checkpoint. Existing member YAMLs remain replayable using the existing
standalone CLI.

Every ensemble worker writes `ensemble_timings.jsonl` in its private run
directory. Each JSON line records a completed trading day, time spent in
trading/EoD, checkpoint duration (when performed), checkpoint size in bytes,
and UTC record timestamp. The orchestrator also produces
`output/ensembles/<id>/timing_summary.csv`, including checkpoint overhead
fraction and subprocess wall time, for comparing checkpoint intervals. Timing
does not affect the random state.


An **ensemble** runs the same frozen market structure and historical inputs many times,
changing only the root `seed`. Each member runs in **its own Python process**, with its
own agent RNGs, ID allocator, DuckDB, logs, checkpoints, and reports. The supervising
orchestrator may use threads to monitor workers, but simulations do not share memory.

### Start with two workers (Windows PowerShell)

If `wig20_auto.yaml` and the historical data are already prepared:

```powershell
python -m run.simulation_main wig20_auto.yaml --ensemble-size 2 --workers 2 --ensemble-seed 10001
```

Or prepare WIG20 from Ikaros **once**, then launch the same two members:

```powershell
python -m run.simulation_main --dataset wig20 --ensemble-size 2 --workers 2 --ensemble-seed 10001
```

The first member uses seed `10001`, the second `10002`. All other scenario
settings are identical. To check **sequential versus parallel reproducibility**:

```powershell
python -m run.simulation_main wig20_auto.yaml --ensemble-size 2 --workers 1 --ensemble-seed 10001
python -m run.simulation_main wig20_auto.yaml --ensemble-size 2 --workers 2 --ensemble-seed 10001
```

Both commands create new ensemble directories and should produce identical market
results for the same member seed. The first runs one member at a time; the second
runs two subprocesses concurrently. Do **not** compare generated timestamps,
log durations, or output directory names.

### Live progress and logs

The orchestrator prints a compact live progress bar every few seconds, including
overall completion, each active worker's trading day and progress through the
current day's steps, elapsed time and an approximate ETA. Example:

```text
Ensemble ensemble_20261210_135210_...: 2 members, 2 worker process(es), seeds 10001..10002
Progress updates every 5 seconds; worker details: .../output/ensembles/ensemble_.../
Ensemble [#######-------------] 35.1% | 0/2 done | 01:d11/30 5%, 02:d10/30 100% | elapsed 00:14:30 | ETA 00:26:49
Ensemble member_000001: completed (exit=0)
Ensemble member_000002: completed (exit=0)
```

The ETA is a rough extrapolation and will become more useful once sufficient
progress is observed. On an interactive terminal the status line refreshes in
place; redirected terminal output receives periodic separate status lines.
Complete individual progress and errors are retained in each member's
`worker_console.log`. Failed members are recorded in `manifest.json`; their
existing output directories are never overwritten by a retry or a new ensemble.

### Input/output structure

The orchestrator stores replayable YAML files under `input/ensembles/` and results
under `output/ensembles/`. A representative layout:

```text
input/
  ensembles/
    ensemble_20261210_135210_.../
      historical_ohlcv.csv     # frozen once, shared read-only by members
      member_000001.yaml       # root seed: 10001
      member_000002.yaml       # root seed: 10002
output/
  ensembles/
    ensemble_20261210_135210_.../
      manifest.json            # seeds, config hashes, statuses and paths
      member_000001/
        market_structure.yaml  # member configuration copied into the run
        worker_console.log
        daedalus.duckdb
        checkpoints/
        ... reports and plots ...
      member_000002/
        market_structure.yaml
        worker_console.log
        daedalus.duckdb
        checkpoints/
        ... reports and plots ...
```

Members never write concurrently to the master `daedalus_master.duckdb`. The
orchestrator registers results in the master registry serially after successful
completion. Dataset preparation runs once before workers launch. Freeze and retain
both `input/ensembles/<id>` and `output/ensembles/<id>` for later reproducibility.

### Replay one member independently

Use the exact `ensemble_id` found in the manifest and a **new output directory**:

```powershell
$env:PYTHONHASHSEED = "0"
python -m run.simulation_main ensembles\<ensemble_id>\member_000001.yaml --run-dir output\replay_member_000001
```

The standalone replay uses the same root seed and the frozen CSV, and should match
its ensemble member's trading results on the same Daedalus and dependency versions.
Do not overwrite existing run directories. `--ensemble-size` is not used for a
standalone replay.

### Inner risk-model random seeds

`risk_var.montecarlo_seed` is a stable **stream identifier/salt**, not a second
independent ensemble seed. During every simulation's end-of-day VaR calculation,
the actual 128-bit Monte Carlo seed is deterministically derived from the
simulation root `seed`, the `risk_var_montecarlo` namespace, and the configured
`risk_var.montecarlo_seed`. Thus, changing the ensemble root seed also changes
its VaR scenarios without modifying other market or risk settings.
The VaR horizon models still share the same daily innovation stream within one
member; standalone `EodVaR` construction retains its existing explicit seed API.

### Operational notes

- Use `--workers 1` first to establish a reproducibility baseline, then increase
  worker processes according to memory and CPU capacity.
- Running two complete WIG20 simulations may require substantially more than
  twice the memory of one worker while their reports are generated.
- Keep the Daedalus source and dependency versions unchanged during each run.
  EoD checkpoint manifests verify the application source. **Do not install code
  updates while an ensemble is still running.**
- Each member's saved YAML differs only in the root seed. The historical data
  and calibration settings must remain frozen for meaningful comparisons.
- The current release supervises independent simulations; it does not yet
  parallelize agents or matching inside an individual simulation.

## Developer commands

```powershell
make test
make lint-check
make lint
make format
```

The main application entry point is `python -m run.simulation_main`. Dataset-specific modules in `scenarios/` prepare market inputs; the simulator itself is shared.

## Core concepts

- **Limit order books:** order matching and execution statistics.
- **Trading agents:** noise, market making, momentum, and other configurable strategies.
- **Financial instruments:** stocks, indices, futures, and options.
- **Data backends:** DuckDB for local simulations and configurable Snowflake integration.
- **Configuration:** YAML files under `input/`, including reusable agent profiles.

You can implement new trading policies by subclassing `marketsim.agent.agent.Agent` and referencing them from your simulation configuration.

## License

See the repository's license file for the applicable terms.
