from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _active_cash_currencies(cash_history: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if cash_history.empty or "currency" not in cash_history.columns:
        return {}

    active: dict[str, pd.DataFrame] = {}
    for currency, frame in cash_history.groupby("currency", sort=True):
        ordered = frame.sort_values("time_step").copy()
        if ordered.empty:
            continue
        if ordered["cash"].nunique(dropna=False) > 1 or float(ordered["cash"].abs().max()) > 0.0:
            active[str(currency)] = ordered
    return active


def _infer_asset_class(label: str) -> str:
    name = str(label or "").strip().upper()
    if not name:
        return "other"
    if name.endswith(".WA"):
        return "stock"
    if name.startswith(("FW", "FUT")) or "FUTURE" in name:
        return "future"
    if name.startswith(("OW", "OP", "OI")):
        return "option"
    if any(token in name for token in ("CALL", "PUT")) and any(ch.isdigit() for ch in name):
        return "option"
    return "other"


def _prepare_position_matrix(position_history: pd.DataFrame) -> pd.DataFrame:
    if position_history.empty:
        return pd.DataFrame()
    frame = position_history[["time_step", "asset_id", "position"]].copy()
    return (
        frame.pivot_table(index="time_step", columns="asset_id", values="position", aggfunc="last")
        .sort_index()
        .sort_index(axis=1)
        .fillna(0)
    )


def _active_asset_ids(position_history: pd.DataFrame) -> list[int]:
    matrix = _prepare_position_matrix(position_history)
    if matrix.empty:
        return []
    return [
        int(asset_id) for asset_id in matrix.columns if float(matrix[asset_id].abs().max()) > 0.0
    ]


def _activity_matrix(position_matrix: pd.DataFrame) -> pd.DataFrame:
    if position_matrix.empty:
        return pd.DataFrame()
    return position_matrix.diff().fillna(position_matrix.iloc[0]).abs()


def _label_for(asset_id: int, labels_map: dict | None) -> str:
    return str((labels_map or {}).get(asset_id, asset_id))


def _chunked(items: list[int], chunk_size: int) -> list[list[int]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _rank_assets(value_matrix: pd.DataFrame, asset_ids: list[int]) -> list[int]:
    return sorted(
        asset_ids,
        key=lambda asset_id: (
            -float(value_matrix[asset_id].abs().max()) if asset_id in value_matrix.columns else 0.0,
            str(asset_id),
        ),
    )


def _filter_active_positions(position_history: pd.DataFrame, asset_ids: list[int]) -> pd.DataFrame:
    if position_history.empty or not asset_ids:
        return position_history.iloc[0:0].copy()
    return position_history.loc[position_history["asset_id"].isin(asset_ids)].copy()


def _extract_market_series(market: Any) -> dict[int, float]:
    candidates = [
        "eod_price_history",
        "close_price_history",
        "closing_price_history",
        "price_history",
        "traded_prices",
        "historical_prices",
        "historical_closes",
    ]
    for attr in candidates:
        if not hasattr(market, attr):
            continue
        history = getattr(market, attr)
        if history is None:
            continue
        if isinstance(history, dict):
            series = {}
            for key, value in history.items():
                if value is None:
                    continue
                try:
                    series[int(key)] = float(value)
                except Exception:
                    continue
            if series:
                return series
        elif isinstance(history, (list, tuple)):
            series = {}
            for index, value in enumerate(history):
                if value is None:
                    continue
                try:
                    series[index] = float(value)
                except Exception:
                    continue
            if series:
                return series
    if hasattr(market, "last_traded_price"):
        try:
            return {0: float(getattr(market, "last_traded_price"))}
        except Exception:
            return {}
    return {}


def _market_multiplier(market: Any) -> float:
    try:
        multiplier = float(getattr(market, "multiplier", 1.0))
    except Exception:
        multiplier = 1.0
    if multiplier == 0:
        return 1.0
    return multiplier


def _value_matrix(
    position_matrix: pd.DataFrame,
    markets_map: dict[int, Any] | None,
) -> tuple[pd.DataFrame, bool]:
    if position_matrix.empty:
        return position_matrix.copy(), False

    values = position_matrix.copy().astype(float)
    used_price_history = False
    for asset_id in values.columns:
        market = (markets_map or {}).get(int(asset_id))
        if market is None:
            continue
        price_series = _extract_market_series(market)
        multiplier = _market_multiplier(market)
        if not price_series:
            continue
        used_price_history = True
        default_price = next(iter(price_series.values()))
        for time_step in values.index:
            price = price_series.get(int(time_step), default_price)
            values.at[time_step, asset_id] = (
                float(values.at[time_step, asset_id]) * float(price) * multiplier
            )
    return values, used_price_history


def _calendar_frame(calendar_dates: list[str] | None, time_steps: list[int]) -> pd.DataFrame | None:
    if not calendar_dates:
        return None
    rows = []
    for idx, raw in enumerate(calendar_dates[: len(time_steps)]):
        try:
            dt = datetime.fromisoformat(str(raw)).date()
        except ValueError:
            continue
        rows.append({"time_step": time_steps[idx], "date": pd.Timestamp(dt)})
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _decorate_time_axis(
    ax: plt.Axes, *, time_label: str, calendar_dates: list[str] | None, time_steps: list[int]
) -> None:
    ax.set_xlabel(time_label)
    calendar_frame = _calendar_frame(calendar_dates, time_steps)
    if calendar_frame is None or calendar_frame.empty:
        return
    month_starts = calendar_frame.loc[calendar_frame["date"].dt.day == 1].copy()
    if month_starts.empty:
        month_starts = calendar_frame.groupby(
            calendar_frame["date"].dt.to_period("M"), as_index=False
        ).first()
    ylim = ax.get_ylim()
    span = ylim[1] - ylim[0] if ylim[1] != ylim[0] else 1.0
    for _, row in month_starts.iterrows():
        x = row["time_step"]
        dt = row["date"]
        ax.axvline(x=x, linestyle="--", linewidth=0.7, alpha=0.25)
        ax.text(
            x,
            ylim[1] + 0.03 * span,
            dt.strftime("%Y-%m"),
            rotation=90,
            va="bottom",
            ha="center",
            fontsize=8,
            alpha=0.8,
            clip_on=False,
        )


def plot_agent_history_multicurrency(
    position_history: pd.DataFrame,
    cash_history: pd.DataFrame,
    value_history: pd.DataFrame,
    output_file: str | Path,
    title: str = "Agent Portfolio history",
    labels_map: dict | None = None,
    time_label: str = "Simulation day",
    markets_map: dict[int, Any] | None = None,
    calendar_dates: list[str] | None = None,
) -> None:
    labels_map = labels_map or {}
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active_assets = _active_asset_ids(position_history)
    active_positions = _filter_active_positions(position_history, active_assets)

    if len(active_assets) < 8:
        _plot_simple_multicurrency(
            position_history=active_positions,
            cash_history=cash_history,
            value_history=value_history,
            output_path=output_path,
            title=title,
            labels_map=labels_map,
            time_label=time_label,
            markets_map=markets_map,
            calendar_dates=calendar_dates,
        )
        return

    overview_path = output_path.with_name(f"{output_path.stem}_overview.png")
    _plot_overview(
        position_history=active_positions,
        cash_history=cash_history,
        value_history=value_history,
        output_path=overview_path,
        title=title,
        labels_map=labels_map,
        time_label=time_label,
        calendar_dates=calendar_dates,
    )

    position_matrix = _prepare_position_matrix(active_positions)
    value_matrix, _ = _value_matrix(position_matrix, markets_map)

    class_groups: dict[str, list[int]] = {"stock": [], "future": [], "option": [], "other": []}
    for asset_id in active_assets:
        class_groups[_infer_asset_class(_label_for(asset_id, labels_map))].append(asset_id)

    stock_assets = class_groups["stock"] + class_groups["other"]
    if stock_assets:
        _plot_grouped_assets(
            value_matrix=value_matrix,
            output_path=output_path.with_name(f"{output_path.stem}_stocks.png"),
            title=f"{title} — Stocks",
            time_label=time_label,
            labels_map=labels_map,
            asset_ids=stock_assets,
            chunk_size=5,
            value_ylabel="Position value",
            calendar_dates=calendar_dates,
        )

    if class_groups["future"]:
        _plot_grouped_assets(
            value_matrix=value_matrix,
            output_path=output_path.with_name(f"{output_path.stem}_futures.png"),
            title=f"{title} — Futures",
            time_label=time_label,
            labels_map=labels_map,
            asset_ids=class_groups["future"],
            chunk_size=5,
            value_ylabel="Position value",
            calendar_dates=calendar_dates,
        )

    if class_groups["option"]:
        _plot_grouped_assets(
            value_matrix=value_matrix,
            output_path=output_path.with_name(f"{output_path.stem}_options.png"),
            title=f"{title} — Options",
            time_label=time_label,
            labels_map=labels_map,
            asset_ids=class_groups["option"],
            chunk_size=6,
            value_ylabel="Position value",
            calendar_dates=calendar_dates,
        )


def _plot_simple_multicurrency(
    *,
    position_history: pd.DataFrame,
    cash_history: pd.DataFrame,
    value_history: pd.DataFrame,
    output_path: Path,
    title: str,
    labels_map: dict,
    time_label: str,
    markets_map: dict[int, Any] | None,
    calendar_dates: list[str] | None,
) -> None:
    position_matrix = _prepare_position_matrix(position_history)
    value_matrix, _ = _value_matrix(position_matrix, markets_map)
    assets = list(value_matrix.columns) if not value_matrix.empty else []
    currencies = _active_cash_currencies(cash_history)
    n = max(1, len(assets) + len(currencies) + 1)

    fig, axes = plt.subplots(n, 1, figsize=(11, max(4, 2.8 * n)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    idx = 0

    for asset_id in assets:
        axes[idx].plot(value_matrix.index, value_matrix[asset_id], linewidth=1.8)
        axes[idx].axhline(0, color="black", linewidth=0.7, alpha=0.4)
        axes[idx].set_ylabel(_label_for(int(asset_id), labels_map))
        axes[idx].grid(alpha=0.3)
        idx += 1

    for currency, frame in currencies.items():
        axes[idx].plot(frame["time_step"], frame["cash"], linewidth=1.8, color="green")
        axes[idx].set_ylabel(f"Cash ({currency})")
        axes[idx].grid(alpha=0.3)
        idx += 1

    if not value_history.empty:
        ordered = value_history.sort_values("time_step")
        axes[idx].plot(ordered["time_step"], ordered["portfolio_value"], linewidth=2.0)
    axes[idx].set_ylabel("Portfolio value")
    axes[idx].grid(alpha=0.3)
    _decorate_time_axis(
        axes[idx],
        time_label=time_label,
        calendar_dates=calendar_dates,
        time_steps=list(value_matrix.index)
        if not value_matrix.empty
        else list(value_history.get("time_step", [])),
    )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_overview(
    *,
    position_history: pd.DataFrame,
    cash_history: pd.DataFrame,
    value_history: pd.DataFrame,
    output_path: Path,
    title: str,
    labels_map: dict,
    time_label: str,
    calendar_dates: list[str] | None,
) -> None:
    position_matrix = _prepare_position_matrix(position_history)
    activity_matrix = _activity_matrix(position_matrix)
    class_map = {
        asset_id: _infer_asset_class(_label_for(int(asset_id), labels_map))
        for asset_id in position_matrix.columns
    }
    categories = ["stock", "future", "option", "other"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True, squeeze=False)
    axes = axes[:, 0]

    if not value_history.empty:
        ordered = value_history.sort_values("time_step")
        axes[0].plot(ordered["time_step"], ordered["portfolio_value"], linewidth=2.2)
    axes[0].set_ylabel("Portfolio value")
    axes[0].grid(alpha=0.3)

    currencies = _active_cash_currencies(cash_history)
    for currency, frame in currencies.items():
        axes[1].plot(frame["time_step"], frame["cash"], linewidth=1.8, label=currency)
    axes[1].set_ylabel("Cash")
    if currencies:
        axes[1].legend(title="Currency", loc="best")
    axes[1].grid(alpha=0.3)

    for category in categories:
        asset_ids = [asset_id for asset_id, kind in class_map.items() if kind == category]
        if not asset_ids:
            continue
        series = activity_matrix[asset_ids].sum(axis=1)
        axes[2].plot(series.index, series.values, linewidth=1.6, label=category.title())
    axes[2].set_ylabel("Trade activity")
    axes[2].set_title("Approximate trades = sum of absolute EOD value changes in position count")
    if axes[2].lines:
        axes[2].legend(loc="best")
    axes[2].grid(alpha=0.3)

    for category in categories:
        asset_ids = [asset_id for asset_id, kind in class_map.items() if kind == category]
        if not asset_ids:
            continue
        counts = (position_matrix[asset_ids] != 0).sum(axis=1)
        axes[3].plot(counts.index, counts.values, linewidth=1.6, label=category.title())
    axes[3].set_ylabel("Open positions")
    if axes[3].lines:
        axes[3].legend(loc="best")
    axes[3].grid(alpha=0.3)

    time_steps = (
        list(position_matrix.index)
        if not position_matrix.empty
        else list(value_history.get("time_step", []))
    )
    _decorate_time_axis(
        axes[3], time_label=time_label, calendar_dates=calendar_dates, time_steps=time_steps
    )
    fig.suptitle(f"{title} — Overview")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_grouped_assets(
    *,
    value_matrix: pd.DataFrame,
    output_path: Path,
    title: str,
    time_label: str,
    labels_map: dict,
    asset_ids: list[int],
    chunk_size: int,
    value_ylabel: str,
    calendar_dates: list[str] | None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if value_matrix.empty or not asset_ids:
        return

    ranked = _rank_assets(value_matrix, asset_ids)
    groups = _chunked(ranked, chunk_size)
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(12, max(4, 3.2 * len(groups))), sharex=True, squeeze=False
    )
    axes = axes[:, 0]

    for idx, group in enumerate(groups):
        ax = axes[idx]
        for asset_id in group:
            ax.plot(
                value_matrix.index,
                value_matrix[asset_id],
                linewidth=1.5,
                label=_label_for(int(asset_id), labels_map),
            )
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.4)
        span = f"{(idx * chunk_size) + 1}–{(idx * chunk_size) + len(group)}"
        ax.set_title(f"Group {idx + 1} (ranked positions {span})")
        ax.set_ylabel(value_ylabel)
        ax.legend(loc="best", fontsize=8, ncol=1 if len(group) < 4 else 2)
        ax.grid(alpha=0.3)

    _decorate_time_axis(
        axes[-1],
        time_label=time_label,
        calendar_dates=calendar_dates,
        time_steps=list(value_matrix.index),
    )
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
