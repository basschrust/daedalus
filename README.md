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
pip install -r requirements.txt
pip install -e .
python -m run.simulation_main
```

The last command runs `input/market_structure.yaml`. Each run creates its own directory under `output/run_YYYYMMDD_HHMMSS/` with its configuration and simulation outputs. The available plots and database artifacts depend on the scenario.

If PowerShell blocks activation, use `.\Daedalus\Scripts\python.exe` instead of `python` in the commands above.

## Try another scenario

Choose a YAML configuration from `input/`:

```powershell
python -m run.simulation_main WT_3_markets_1000_2000_by_vol.yaml
```

To run your own scenario, create a YAML configuration in `input/` and pass its filename as the positional argument. Existing YAML-based commands remain supported.

## Run real-market scenarios with Ikaros

The optional `--dataset` argument prepares a historical dataset from Ikaros in Snowflake, generates the simulation configuration, and runs it through the **same simulator** as the synthetic scenarios.

```powershell
# WIG20 constituents, index, and configured futures
python -m run.simulation_main --dataset wig20

# Full GPW scenario
python -m run.simulation_main --dataset gpw

# Prepare the WIG20 input without running the simulation
python -m run.simulation_main --dataset wig20 --prepare-only
```

These commands require access to the Ikaros Snowflake market-data tables and a configured `.env` file. The connection uses `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, and, for password authentication, `SNOWFLAKE_PASSWORD`. Optional settings include `SNOWFLAKE_WAREHOUSE` (default `DAEDALUS_WH`), `SNOWFLAKE_DATABASE` (default `DAEDALUS`), `SNOWFLAKE_SCHEMA` (default `MARKET_DATA`), `SNOWFLAKE_AUTHENTICATOR`, and `SNOWFLAKE_ROLE`. Never commit `.env` or credentials.

Dataset settings live in `input/wig20.yaml` and `input/gpw.yaml`. Preparation creates `wig20_auto.yaml` or `gpw_auto.yaml`, respectively, in `input/`.

### Run WIG20 with one command

```powershell
python -m run.simulation_main wig20_auto.yaml
```

`wig20_auto.yaml` is a generated **description of a real-market snapshot**, not the price data itself. The OHLCV CSV is intentionally not committed to Git. When that CSV is missing, Daedalus now tries these steps automatically:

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
