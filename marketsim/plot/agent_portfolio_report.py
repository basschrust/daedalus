from __future__ import annotations

from pathlib import Path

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
    if any(token in name for token in (" CALL ", " PUT ", " C ", " P ")) and any(
        ch.isdigit() for ch in name
    ):
        return "option"
    return "other"


def _prepare_position_matrix(position_history: pd.DataFrame) -> pd.DataFrame:
    if position_history.empty:
        return pd.DataFrame()
    frame = position_history[["time_step", "asset_id", "position"]].copy()
    matrix = (
        frame.pivot_table(index="time_step", columns="asset_id", values="position", aggfunc="last")
        .sort_index()
        .sort_index(axis=1)
        .fillna(0)
    )
    return matrix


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


def _rank_assets(position_matrix: pd.DataFrame, asset_ids: list[int]) -> list[int]:
    ranked = sorted(
        asset_ids,
        key=lambda asset_id: (
            -float(position_matrix[asset_id].abs().max())
            if asset_id in position_matrix.columns
            else 0.0,
            str(asset_id),
        ),
    )
    return ranked


def _filter_active_positions(position_history: pd.DataFrame, asset_ids: list[int]) -> pd.DataFrame:
    if position_history.empty or not asset_ids:
        return position_history.iloc[0:0].copy()
    return position_history.loc[position_history["asset_id"].isin(asset_ids)].copy()


# Backward-compatible public entry point used by Agent.show_summary.
def plot_agent_history_multicurrency(
    position_history: pd.DataFrame,
    cash_history: pd.DataFrame,
    value_history: pd.DataFrame,
    output_file: str | Path,
    title: str = "Agent Portfolio history",
    labels_map: dict | None = None,
    time_label: str = "Simulation day",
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
        )
        return

    _plot_overview(
        position_history=active_positions,
        cash_history=cash_history,
        value_history=value_history,
        output_path=output_path,
        title=title,
        labels_map=labels_map,
        time_label=time_label,
    )

    class_groups: dict[str, list[int]] = {"stock": [], "future": [], "option": [], "other": []}
    for asset_id in active_assets:
        class_groups[_infer_asset_class(_label_for(asset_id, labels_map))].append(asset_id)

    _plot_grouped_assets(
        position_history=active_positions,
        output_path=output_path.with_name(f"{output_path.stem}_stocks.png"),
        title=f"{title} — Stocks",
        time_label=time_label,
        labels_map=labels_map,
        asset_ids=class_groups["stock"] + class_groups["other"],
        empty_message="No active stock positions",
        chunk_size=5,
    )
    _plot_grouped_assets(
        position_history=active_positions,
        output_path=output_path.with_name(f"{output_path.stem}_futures.png"),
        title=f"{title} — Futures",
        time_label=time_label,
        labels_map=labels_map,
        asset_ids=class_groups["future"],
        empty_message="No active futures positions",
        chunk_size=5,
    )
    _plot_grouped_assets(
        position_history=active_positions,
        output_path=output_path.with_name(f"{output_path.stem}_options.png"),
        title=f"{title} — Options",
        time_label=time_label,
        labels_map=labels_map,
        asset_ids=class_groups["option"],
        empty_message="No active option positions",
        chunk_size=6,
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
) -> None:
    assets = (
        sorted(position_history["asset_id"].dropna().unique()) if not position_history.empty else []
    )
    currencies = _active_cash_currencies(cash_history)
    n = max(1, len(assets) + len(currencies) + 1)

    fig, axes = plt.subplots(n, 1, figsize=(11, max(4, 2.8 * n)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    idx = 0

    for asset_id in assets:
        frame = position_history.loc[position_history["asset_id"] == asset_id].sort_values(
            "time_step"
        )
        axes[idx].plot(frame["time_step"], frame["position"], linewidth=1.8)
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
    axes[idx].set_xlabel(time_label)
    axes[idx].grid(alpha=0.3)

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
    axes[2].set_title("Approximate trade activity = sum of absolute EOD position changes")
    if any(len([a for a, kind in class_map.items() if kind == c]) for c in categories):
        axes[2].legend(loc="best")
    axes[2].grid(alpha=0.3)

    for category in categories:
        asset_ids = [asset_id for asset_id, kind in class_map.items() if kind == category]
        if not asset_ids:
            continue
        counts = (position_matrix[asset_ids] != 0).sum(axis=1)
        axes[3].plot(counts.index, counts.values, linewidth=1.6, label=category.title())
    axes[3].set_ylabel("Open positions")
    axes[3].set_xlabel(time_label)
    if any(len([a for a, kind in class_map.items() if kind == c]) for c in categories):
        axes[3].legend(loc="best")
    axes[3].grid(alpha=0.3)

    fig.suptitle(f"{title} — Overview")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_grouped_assets(
    *,
    position_history: pd.DataFrame,
    output_path: Path,
    title: str,
    time_label: str,
    labels_map: dict,
    asset_ids: list[int],
    empty_message: str,
    chunk_size: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    position_matrix = _prepare_position_matrix(position_history)

    if not asset_ids:
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.text(0.5, 0.5, empty_message, ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    ranked = _rank_assets(position_matrix, asset_ids)
    groups = _chunked(ranked, chunk_size)

    fig, axes = plt.subplots(
        len(groups), 1, figsize=(12, max(4, 3.2 * len(groups))), sharex=True, squeeze=False
    )
    axes = axes[:, 0]

    for idx, group in enumerate(groups):
        ax = axes[idx]
        for asset_id in group:
            frame = position_history.loc[position_history["asset_id"] == asset_id].sort_values(
                "time_step"
            )
            ax.plot(
                frame["time_step"],
                frame["position"],
                linewidth=1.5,
                label=_label_for(int(asset_id), labels_map),
            )
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.4)
        group_no = idx + 1
        span = f"{(idx * chunk_size) + 1}–{(idx * chunk_size) + len(group)}"
        ax.set_title(f"Group {group_no} (ranked positions {span})")
        ax.set_ylabel("Position")
        ax.legend(loc="best", fontsize=8, ncol=1 if len(group) < 4 else 2)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(time_label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
