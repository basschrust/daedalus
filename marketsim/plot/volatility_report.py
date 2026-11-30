"""Volatility curves used by BS option pricing, VaR and EoD Greeks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from marketsim.database.risk.volatility_reporting import load_volatility_history


def write_volatility_report(
    *, db_path: Path, output_dir: Path, symbol: str = "WIG20"
) -> Path | None:
    """Write reproducible raw CSV and a comparison plot from the run DuckDB."""
    # Unit tests and risk-disabled scenarios can supply placeholder DB paths.
    # No volatility history can exist in an empty file.
    if not Path(db_path).is_file() or Path(db_path).stat().st_size == 0:
        return None
    data = load_volatility_history(db_path=db_path, symbol=symbol)
    if data.empty:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{symbol.lower()}_volatility_history.csv"
    data.to_csv(csv_path, index=False)

    fig, axis = plt.subplots(figsize=(12, 5))
    line_count = 0
    for (method, variant, lookback, annual_days), group in data.groupby(
        ["method", "variant", "lookback_sessions", "annualization_days"],
        dropna=False,
        sort=True,
    ):
        label = f"{method}: {variant}"
        if pd.notna(lookback):
            label += f" | {int(lookback)} sessions"
        if pd.notna(annual_days):
            label += f" | sqrt({int(annual_days)})"
        # Distinct option configurations can legitimately use distinct sigmas.
        # Collapse identical values, but plot divergent assets individually;
        # never average them into an assumption no option actually used.
        grouped = group.groupby("date")["annual_sigma"]
        divergence = (grouped.max() - grouped.min()).fillna(0.0)
        if (divergence > 1e-10).any():
            for asset_id, option in group.groupby("option_asset_id", dropna=False):
                curve = option.set_index("date")["annual_sigma"].sort_index()
                suffix = f" | option {int(asset_id)}" if pd.notna(asset_id) else ""
                axis.plot(
                    curve.index, curve.to_numpy() * 100.0, label=label + suffix, linewidth=1.6
                )
                line_count += 1
            continue
        curve = grouped.first().sort_index()
        axis.plot(curve.index, curve.to_numpy() * 100.0, label=label, linewidth=1.6)
        line_count += 1
    if not line_count:
        plt.close(fig)
        return None
    axis.set(
        title=f"{symbol}: volatilities used by pricing and risk",
        ylabel="Annualized volatility (%)",
        xlabel="As-of market date",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.tight_layout()
    image = output_dir / f"{symbol.lower()}_volatility_history.png"
    fig.savefig(image, dpi=150)
    plt.close(fig)
    return image
