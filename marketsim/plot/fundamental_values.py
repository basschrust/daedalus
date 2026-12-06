"""Optional post-run visualization of traded and hidden fundamental prices."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from marketsim.database.risk.fundamental_values import load_fundamental_values

plt.switch_backend("Agg")


def plot_fundamental_values(*, repository, output_dir: Path | str) -> list[Path]:
    """One two-panel figure per stock; no connection or settings needed."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in load_fundamental_values(repository=repository):
        grouped[int(row["asset_id"])].append(row)
    if not grouped:
        return []
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for asset_id, values in sorted(grouped.items()):
        first = values[0]
        days = [int(row["day"]) for row in values]
        hidden = [float(row["fundamental_price"]) for row in values]
        traded = [float(row["market_close"]) for row in values]
        gap = [float(row["gap_pct"]) for row in values]
        fig, (price_axis, gap_axis) = plt.subplots(
            2,
            1,
            figsize=(10, 6),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        price_axis.plot(days, traded, label="Market close")
        price_axis.plot(days, hidden, linestyle="--", label="Hidden fundamental")
        price_axis.set_title(f"{first['symbol']}: price discovery")
        price_axis.set_ylabel("Price")
        price_axis.grid(alpha=0.25)
        price_axis.legend()
        gap_axis.plot(days, gap, label="Market premium / discount")
        gap_axis.axhline(0, linewidth=1)
        gap_axis.set_ylabel("Gap (%)")
        gap_axis.set_xlabel("Simulation day")
        gap_axis.grid(alpha=0.25)
        fig.tight_layout()
        path = target / f"fundamental_{asset_id}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        created.append(path)
    return created
