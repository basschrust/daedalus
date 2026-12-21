from __future__ import annotations

import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from marketsim.utils.phase_timings import PhaseTimings

plt.switch_backend("Agg")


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
    with PhaseTimings.report_measure("plot.position_matrix"):
        if position_history.empty:
            return pd.DataFrame()
        frame = position_history[["time_step", "asset_id", "position"]].copy()
        return (
            frame.pivot_table(
                index="time_step", columns="asset_id", values="position", aggfunc="last"
            )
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


def _executed_turnover(
    *,
    trade_activity: pd.DataFrame | None,
    markets_map: dict[int, Any] | None,
    reporting_currency: str,
    fx_rate_provider: Any | None,
) -> pd.DataFrame:
    """Compute daily BUY/SELL trade value in reporting currency.

    The database returns the sum of fill quantity times executed price.
    Futures are valued at *notional*; options use the *premium* paid/received.
    Applying the instrument multiplier is essential for both.
    """
    columns = ["day", "class", "side", "turnover"]
    if trade_activity is None or trade_activity.empty:
        return pd.DataFrame(columns=columns)
    required = {"day", "asset_id", "order_side", "native_turnover"}
    if not required.issubset(trade_activity.columns):
        raise ValueError("Incomplete daily agent execution data")
    result = []
    for row in trade_activity.itertuples(index=False):
        asset_id = int(row.asset_id)
        market = (markets_map or {}).get(asset_id)
        if market is None:
            raise ValueError(f"Missing market for executed asset {asset_id}")
        instrument_class = getattr(market, "instrument_class", None)
        if instrument_class not in {"stock", "future", "option"}:
            continue
        side = int(row.order_side)
        if side not in {-1, 1}:
            raise ValueError(f"Invalid executed trade side: {side}")
        day = int(row.day)
        native_currency = str(getattr(market, "currency", reporting_currency)).upper()
        report_currency = reporting_currency.upper()
        fx_rate = 1.0
        if native_currency != report_currency:
            if fx_rate_provider is None:
                raise ValueError(
                    f"No FX provider for {native_currency}/{report_currency} on day {day}"
                )
            fx_rate = float(
                fx_rate_provider.get_rate(day=day, base=native_currency, quote=report_currency)
            )
        value = float(row.native_turnover) * _market_multiplier(market) * fx_rate
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid turnover for asset {asset_id} on day {day}")
        result.append((day, instrument_class, side, value))
    if not result:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(result, columns=columns)
        .groupby(["day", "class", "side"], as_index=False)["turnover"]
        .sum()
    )


def _instrument_class(asset_id: int, labels_map: dict, markets_map: dict[int, Any] | None) -> str:
    market = (markets_map or {}).get(asset_id)
    instrument_class = getattr(market, "instrument_class", None)
    if instrument_class in {"stock", "future", "option"}:
        return instrument_class
    return _infer_asset_class(_label_for(asset_id, labels_map))


def _sum_complete(frame: pd.DataFrame) -> pd.Series:
    """Never conceal a missing individual option mark in aggregated exposure."""
    return frame.sum(axis=1, min_count=frame.shape[1])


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
    """Fetch simulated *daily* closing marks, never the final market price.

    An instrument's ``traded_prices`` attribute contains intraday ticks for
    just the most recently simulated session.  It is not a multi-day EOD
    series.  The historical close series lives in the repository's eod_prices
    table and is the same series used to draw market candlesticks.
    """
    repository = getattr(market, "repository", None)
    get_prices = getattr(repository, "get_eod_prices", None)
    if callable(get_prices):
        with PhaseTimings.report_measure("plot.db_price_query"):
            frame = get_prices(asset_id=market.asset_id)
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"EOD prices for asset {market.asset_id} must be a DataFrame")
        if frame.empty:
            return {}
        if not {"day", "close"}.issubset(frame.columns):
            raise ValueError(f"EOD prices for asset {market.asset_id} lack day/close")
        if frame["day"].isna().any() or frame["day"].duplicated().any():
            raise ValueError(f"Duplicate or missing EOD days for asset {market.asset_id}")
        return {int(day): float(close) for day, close in zip(frame["day"], frame["close"])}

    # Lightweight tests or explicitly provided precomputed EOD marks may not
    # have a repository.  These attributes are day-indexed by convention.
    for attr in (
        "eod_price_history",
        "close_price_history",
        "closing_price_history",
        "price_history",
    ):
        history = getattr(market, attr, None)
        if isinstance(history, dict) and history:
            return {int(day): float(close) for day, close in history.items()}
        if isinstance(history, (list, tuple)) and history:
            return {day: float(close) for day, close in enumerate(history)}

    # Never substitute market.last_traded_price or market.traded_prices: doing
    # so creates the spurious long straight horizontal lines in position charts.
    return {}


def _market_multiplier(market: Any) -> float:
    multiplier = float(getattr(market, "multiplier", 1.0))
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError(f"Invalid multiplier for asset {getattr(market, 'asset_id', '?')}")
    return multiplier


def _value_matrix(
    position_matrix: pd.DataFrame,
    markets_map: dict[int, Any] | None,
    *,
    missing_policy: str = "error",
) -> tuple[pd.DataFrame, bool]:
    """Return daily EOD-marked exposures (not quantity times the final price).

    ``missing_policy='error'`` retains strict validation for direct callers.
    Plot generation uses ``'gap'``: unknown marks become NaN, breaking the
    plotted line and emitting a warning, instead of aborting all summaries.

    Zero is a valid quoted premium for an option but not for a stock/future.
    Futures are shown as signed notional exposure, not their cash collateral.
    """
    if missing_policy not in {"error", "gap"}:
        raise ValueError(f"Unsupported missing EOD price policy: {missing_policy}")
    if position_matrix.empty:
        return position_matrix.copy(), False

    values = position_matrix.copy().astype(float)
    used_price_history = False
    for asset_id in values.columns:
        position = values[asset_id]
        if not position.ne(0).any():
            values[asset_id] = 0.0
            continue
        market = (markets_map or {}).get(int(asset_id))
        if market is None:
            raise ValueError(f"Cannot value nonzero asset {asset_id}: market information missing")
        price_series = _extract_market_series(market)
        multiplier = _market_multiplier(market)
        if not price_series and missing_policy == "error":
            raise ValueError(
                f"Cannot value asset {asset_id}: missing simulated EOD closes. "
                "Check eod_prices; do not substitute the final traded price."
            )
        used_price_history |= bool(price_series)
        option = getattr(market, "instrument_class", None) == "option"
        skipped_days: list[int] = []
        for time_step, quantity in position.items():
            if quantity == 0:
                values.at[time_step, asset_id] = 0.0
                continue
            day = int(time_step)
            price = price_series.get(day)
            valid = (
                price is not None
                and math.isfinite(price)
                and (price > 0 or (option and price == 0))
            )
            if not valid:
                if missing_policy == "error":
                    raise ValueError(
                        f"Cannot value asset {asset_id} on simulation day {day}: "
                        "missing or nonpositive EOD close"
                    )
                values.at[time_step, asset_id] = math.nan
                skipped_days.append(day)
                continue
            values.at[time_step, asset_id] = float(quantity) * price * multiplier
        if skipped_days:
            days = ", ".join(str(day) for day in skipped_days[:12])
            if len(skipped_days) > 12:
                days += f", ... ({len(skipped_days)} total)"
            warnings.warn(
                f"Asset {asset_id} ({getattr(market, 'short_name', 'unknown')}): "
                f"missing or invalid EOD close on simulation day(s) {days}; "
                "position value will be shown as a gap, not as zero or a stale mark.",
                RuntimeWarning,
                stacklevel=2,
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
    agent_type: str | None = None,
    trade_activity: pd.DataFrame | None = None,
    reporting_currency: str = "PLN",
    fx_rate_provider: Any | None = None,
) -> None:
    labels_map = labels_map or {}
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active_assets = _active_asset_ids(position_history)
    active_positions = _filter_active_positions(position_history, active_assets)

    # Even a maker with only one or two EOD positions needs a separate
    # option-series detail plot.  The normal <8-instrument shortcut would
    # otherwise put every option on the same tall cash/equity summary image.
    maker_label = f"{output_path.stem} {title}".lower()
    option_maker = agent_type == "OptionMMZOHAgent" or any(
        name in maker_label for name in ("option_market_makers", "optionsmmzoh", "optionmmzoh")
    )
    if option_maker:
        option_ids = [
            asset_id
            for asset_id in active_assets
            if _instrument_class(asset_id, labels_map, markets_map) == "option"
        ]
        position_matrix = _prepare_position_matrix(active_positions)
        with PhaseTimings.report_measure("plot.valuation"):
            value_matrix, _ = _value_matrix(position_matrix, markets_map, missing_policy="gap")
        overview_path = output_path.with_name(f"{output_path.stem}_overview.png")
        _plot_option_maker_overview(
            position_matrix=position_matrix,
            value_matrix=value_matrix,
            option_ids=option_ids,
            cash_history=cash_history,
            value_history=value_history,
            output_path=overview_path,
            title=title,
            time_label=time_label,
            calendar_dates=calendar_dates,
        )
        options_path = output_path.with_name(f"{output_path.stem}_options.png")
        if option_ids:
            _plot_grouped_assets(
                value_matrix=value_matrix,
                output_path=options_path,
                title=f"{title} — Option series",
                time_label=time_label,
                labels_map=labels_map,
                asset_ids=option_ids,
                chunk_size=6,
                value_ylabel="Option value",
                calendar_dates=calendar_dates,
            )
        elif options_path.exists():
            options_path.unlink()

        # Option makers can hold futures hedges (or underlying stock hedges).
        # Keep these in their own figures when actually held, as for other
        # multi-instrument agents, instead of hiding them in the overview.
        for kind, suffix, per_panel in (
            ("future", "futures", 5),
            ("stock", "stocks", 5),
        ):
            held_ids = [
                asset_id
                for asset_id in active_assets
                if _instrument_class(asset_id, labels_map, markets_map) == kind
            ]
            detail_path = output_path.with_name(f"{output_path.stem}_{suffix}.png")
            if held_ids:
                _plot_grouped_assets(
                    value_matrix=value_matrix,
                    output_path=detail_path,
                    title=f"{title} — {suffix.title()}",
                    time_label=time_label,
                    labels_map=labels_map,
                    asset_ids=held_ids,
                    chunk_size=per_panel,
                    value_ylabel="Position value",
                    calendar_dates=calendar_dates,
                )
            elif detail_path.exists():
                detail_path.unlink()
        # Do not leave an obsolete one-file view after regenerating plots.
        if output_path.exists():
            output_path.unlink()
        return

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
        trade_activity=trade_activity,
        markets_map=markets_map,
        reporting_currency=reporting_currency,
        fx_rate_provider=fx_rate_provider,
    )

    position_matrix = _prepare_position_matrix(active_positions)
    with PhaseTimings.report_measure("plot.valuation"):
        value_matrix, _ = _value_matrix(position_matrix, markets_map, missing_policy="gap")

    class_groups: dict[str, list[int]] = {"stock": [], "future": [], "option": [], "other": []}
    for asset_id in active_assets:
        class_groups[_instrument_class(asset_id, labels_map, markets_map)].append(asset_id)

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


def _plot_option_maker_overview(
    *,
    position_matrix: pd.DataFrame,
    value_matrix: pd.DataFrame,
    option_ids: list[int],
    cash_history: pd.DataFrame,
    value_history: pd.DataFrame,
    output_path: Path,
    title: str,
    time_label: str,
    calendar_dates: list[str] | None,
) -> None:
    """Compact option-maker overview: net/gross exposure, never series lines."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, squeeze=False)
    axes = axes[:, 0]

    if not value_history.empty:
        ordered = value_history.sort_values("time_step")
        axes[0].plot(
            ordered["time_step"],
            ordered["portfolio_value"],
            linewidth=2,
            label="Portfolio value",
        )
    axes[0].set_ylabel("Portfolio value")
    axes[0].grid(alpha=0.3)

    currencies = _active_cash_currencies(cash_history)
    for currency, frame in currencies.items():
        axes[1].plot(frame["time_step"], frame["cash"], linewidth=1.7, label=currency)
    axes[1].set_ylabel("Cash")
    if currencies:
        axes[1].legend(title="Currency", loc="best")
    axes[1].grid(alpha=0.3)

    if option_ids:
        option_values = value_matrix[option_ids]
        net = _sum_complete(option_values)
        gross = _sum_complete(option_values.abs())
        axes[2].plot(net.index, net, linewidth=1.9, label="Net option value")
        axes[2].plot(
            gross.index,
            gross,
            linewidth=1.7,
            linestyle="--",
            label="Gross option exposure",
        )
        axes[2].legend(loc="best")
    else:
        axes[2].text(
            0.5,
            0.5,
            "No open EOD option positions",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
    axes[2].axhline(0, color="black", linewidth=0.7, alpha=0.4)
    axes[2].set_ylabel("Options value")
    axes[2].set_title("All option series aggregated · net and gross")
    axes[2].grid(alpha=0.3)

    time_steps = (
        list(position_matrix.index)
        if not position_matrix.empty
        else list(value_history.get("time_step", []))
    )
    _decorate_time_axis(
        axes[2],
        time_label=time_label,
        calendar_dates=calendar_dates,
        time_steps=time_steps,
    )
    fig.suptitle(f"{title} — Overview")
    fig.tight_layout()
    with PhaseTimings.report_measure("plot.savefig"):
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
    with PhaseTimings.report_measure("plot.valuation"):
        value_matrix, _ = _value_matrix(position_matrix, markets_map, missing_policy="gap")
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
    with PhaseTimings.report_measure("plot.savefig"):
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
    trade_activity: pd.DataFrame | None = None,
    markets_map: dict[int, Any] | None = None,
    reporting_currency: str = "PLN",
    fx_rate_provider: Any | None = None,
) -> None:
    position_matrix = _prepare_position_matrix(position_history)
    class_map = {
        asset_id: _instrument_class(int(asset_id), labels_map, markets_map)
        for asset_id in position_matrix.columns
    }
    # The former third panel was a quantity-based approximation from EOD
    # inventory differences. Its three replacements show actual executed value
    # and have independent scales (all in the same reporting currency).
    fig, axes = plt.subplots(
        6,
        1,
        figsize=(12, 17),
        sharex=True,
        squeeze=False,
        gridspec_kw={"height_ratios": [2.0, 1.5, 1.4, 1.4, 1.4, 1.5]},
    )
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

    with PhaseTimings.report_measure("plot.turnover"):
        executed = _executed_turnover(
            trade_activity=trade_activity,
            markets_map=markets_map,
            reporting_currency=reporting_currency,
            fx_rate_provider=fx_rate_provider,
        )
    if not value_history.empty:
        days = sorted(set(value_history["time_step"].astype(int)))
    elif not position_matrix.empty:
        days = sorted(set(int(t) for t in position_matrix.index))
    else:
        days = sorted(set(executed["day"].astype(int))) if not executed.empty else []

    for axis, kind, label in zip(
        axes[2:5], ("stock", "future", "option"), ("Stocks", "Futures", "Options")
    ):
        subset = executed.loc[executed["class"] == kind] if not executed.empty else executed
        buys = subset.loc[subset["side"] == 1].set_index("day")["turnover"]
        sells = subset.loc[subset["side"] == -1].set_index("day")["turnover"]
        if days:
            axis.bar(days, buys.reindex(days, fill_value=0.0), label="Buys", color="tab:green")
            axis.bar(days, -sells.reindex(days, fill_value=0.0), label="Sells", color="tab:red")
        axis.axhline(0, linewidth=0.8, color="black", alpha=0.6)
        axis.set_ylabel(f"{label} ({reporting_currency.upper()})")
        axis.grid(axis="y", alpha=0.25)
        if kind == "stock":
            axis.set_title("Executed turnover — buys (+) / sells (−); independent scales")
        if not subset.empty:
            axis.legend(loc="upper right", fontsize=8, ncol=2)

    for category in ("stock", "future", "option", "other"):
        asset_ids = [asset_id for asset_id, kind in class_map.items() if kind == category]
        if not asset_ids:
            continue
        counts = (position_matrix[asset_ids] != 0).sum(axis=1)
        axes[5].plot(counts.index, counts.values, linewidth=1.6, label=category.title())
    axes[5].set_ylabel("Open positions")
    if axes[5].lines:
        axes[5].legend(loc="best")
    axes[5].grid(alpha=0.3)

    time_steps = (
        list(position_matrix.index)
        if not position_matrix.empty
        else list(value_history.get("time_step", []))
    )
    _decorate_time_axis(
        axes[5], time_label=time_label, calendar_dates=calendar_dates, time_steps=time_steps
    )
    fig.suptitle(f"{title} — Overview")
    fig.tight_layout()
    with PhaseTimings.report_measure("plot.savefig"):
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
    with PhaseTimings.report_measure("plot.savefig"):
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
