# Daedalus — deep-OTM option liquidity tuning

Copy-in package. No patches, installers, or source-code edits required.

## Why

All WIG20 options previously used the same `OptionMMZOHAgent` quote spread and
`noise_wide` activity regardless of strike distance. Very cheap deep-OTM series
could therefore trade almost as readily as ATM options.

## What changed

- **New:** `marketsim/agent/helpers/option_liquidity.py` computes OTM distance
  `max(0, signed log(K/S) / (volatility * sqrt(max(5, remaining trading days)/252)))`.
  The sign is positive for OTM calls (K > S) and OTM puts (K < S). Distances are
  capped at 6. This is a risk-scale proxy, not a quoted implied-volatility smile.
- **Complete replacement:** `marketsim/agent/option_market_maker_zoh.py` widens
  the quote spread and reduces each ladder order's size for deep-OTM series.
  Near-the-money and ITM policies are unchanged.
- **Complete replacement:** `marketsim/agent/noise_agent.py` reduces both option
  order-arrival probability and quantity based on the same OTM distance. Stock
  and future behavior is unchanged.
- **Complete replacement:** `input/templates/agents/wig20_agents.yaml` enables
  the behavior for the WIG20 scenario only. Other scenarios retain their old
  behavior by default (`strength = 0`).
- **New regression tests:** `tests/agent/test_option_otm_liquidity.py`.

## Current WIG20 policy

| Parameter | Value | Effect |
| --- | --- | --- |
| `option_otm_threshold` | 0.75 | No penalty through 0.75 sigma OTM |
| MM `option_otm_spread_strength` | 1.5 | Multiplies absolute maker spread by `1 + 1.5 * excess²` |
| MM `option_otm_size_strength` | 0.8 | Divides maker resting order size by `1 + 0.8 * excess²` |
| Noise `option_otm_activity_strength` | 1.2 | Divides option arrival probability by `1 + 1.2 * excess²` |
| Noise `option_otm_size_strength` | 0.8 | Divides option order quantity by `1 + 0.8 * excess²` |

`excess = max(0, standardized_otm_distance - 0.75)`.
The remaining-maturity floor avoids explosive penalties on the last trading days.
Minimum positive quantities stay at one contract; existing inventory and daily
volume limits remain in force.

The strategy prices still anchor to current option theoretical value. This is a
liquidity penalty, not a change to the Black-Scholes pricing formula or an
arbitrary forced market price. A wider quote does not guarantee any fills.

## Installation

Unzip into the **Daedalus project root**, preserving directories, and overwrite
corresponding files. This package is built on the previously delivered
`daedalus_option_market_fixes_copy_in.zip` for `noise_agent.py` and the WIG20
agent YAML, preserving those price-anchor and untraded-option fixes. The
option-market-maker module matches the current `risk_s` branch at commit
`bd232f9214bda87479783e376de9ba22963e51ac` before modifications.

Check locally:

```powershell
python -m pytest tests/agent/test_option_otm_liquidity.py -q
make test
make lint
```

Start a fresh short simulation for comparison. The modified trading rules will
change simulation trajectories; **do not resume a checkpoint created with the
previous model version**. A simulation already running cannot be modified
retroactively.

## Suggested acceptance check

Compare execution volume, average bid/ask spread, and market-maker submitted
volume by OTM-distance bucket: <=0.75, (0.75,1.5], (1.5,2.5], >2.5. We want
lower arrival/execution intensity and wider quotations farther OTM, without
losing ATM market making. Verify calls and puts separately.

The package was syntax-checked and the standalone OTM calculations smoke-tested.
It has **not** been run against the full Windows Daedalus test suite or real
WIG20 simulation output in this environment.
