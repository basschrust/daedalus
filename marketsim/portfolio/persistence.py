"""Persist the authoritative portfolio through the existing repository API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from marketsim.portfolio.account import Portfolio


class PortfolioPersistence:
    @staticmethod
    def persist(*, portfolio: Portfolio, repository: Any, logger: Any, day: int) -> None:
        # make position history a DF to enable quick filtering
        portfolio.position_history_df = (
            pd.DataFrame.from_dict(portfolio.position_history, orient="index")
            .rename_axis("time_tick")
            .reset_index()
            .melt(
                id_vars="time_tick",
                var_name="asset_id",
                value_name="position",
            )
        )

        portfolio.position_history_df["agent_id"] = portfolio.agent_id
        portfolio.position_history_df["day"] = day

        logger.info(f"Position_history_df: {portfolio.position_history_df.head()}")
        repository.save_position_history(position_history_df=portfolio.position_history_df)

        # and futures history
        portfolio.futures_position_history_df = (
            pd.DataFrame.from_dict(portfolio.futures_position_history, orient="index")
            .rename_axis("time_tick")
            .reset_index()
            .melt(
                id_vars="time_tick",
                var_name="asset_id",
                value_name="position",
            )
        )

        portfolio.futures_position_history_df["agent_id"] = portfolio.agent_id
        portfolio.futures_position_history_df["day"] = day

        logger.info(f"futures_position_history_df: {portfolio.futures_position_history_df.head()}")
        repository.save_futures_position_history(
            position_history_df=portfolio.futures_position_history_df
        )

        futures_position_df = pd.DataFrame(
            portfolio.futures_position.items(),
            columns=["asset_id", "position"],
        )
        futures_position_df["agent_id"] = portfolio.agent_id
        futures_position_df["day"] = day
        repository.save_eod_futures_position(eod_position_df=futures_position_df)

        # saving the values of futures
        rows = []
        for time_tick, contracts in portfolio.futures_value_history.items():
            for asset_id, values in contracts.items():
                rows.append(
                    {
                        "day": day,
                        "time_tick": time_tick,
                        "agent_id": portfolio.agent_id,
                        "asset_id": asset_id,
                        "position": portfolio.futures_position_history.get(time_tick, {}).get(
                            asset_id, 0
                        ),
                        **values,
                    }
                )
        if rows:
            # unbelievable - can this happen for agents not trading futures?
            futures_value_history_df = pd.DataFrame(rows)
            repository.save_futures_value_history(futures_value_df=futures_value_history_df)

        eod_futures_value_df = pd.DataFrame(
            [
                {
                    "day": day,
                    "agent_id": portfolio.agent_id,
                    "asset_id": asset_id,
                    "position": portfolio.futures_position.get(asset_id, 0),
                    **values,
                }
                for asset_id, values in portfolio.futures_value.items()
            ]
        )
        if not eod_futures_value_df.empty:
            logger.info(f"Save eod_futures_value_df: {eod_futures_value_df}")
            repository.save_eod_futures_value(eod_futures_value_df=eod_futures_value_df)

        eod_position_df = pd.DataFrame(
            portfolio.position.items(),
            columns=["asset_id", "position"],
        )
        eod_position_df["agent_id"] = portfolio.agent_id
        eod_position_df["day"] = day
        repository.save_eod_position(eod_position_df=eod_position_df)

        # portfolio_value_history:
        # by SQL or in Python?

        value_history_df = pd.DataFrame.from_dict(
            portfolio.portfolio_value_history, orient="index", columns=["portfolio_value"]
        )
        value_history_df["time_tick"] = value_history_df.index
        value_history_df["day"] = day
        value_history_df["agent_id"] = portfolio.agent_id
        logger.info(f"Portfolio value history: {value_history_df.head()}")

        repository.save_portfolio_value_history(portfolio_value_history_df=value_history_df)

        # cash history
        cash_history_df = pd.DataFrame.from_dict(
            portfolio.cash_history, orient="index", columns=["cash", "currency"]
        )
        cash_history_df["time_tick"] = cash_history_df.index
        cash_history_df["day"] = day
        cash_history_df["agent_id"] = portfolio.agent_id

        logger.info(f"Cash history: {cash_history_df.head()}")

        repository.save_cash_history(cash_history_df=cash_history_df)

        # save eod_cash and eod_portfolio_value
        rows = []
        for ccy, amount in portfolio.get_cash_balance_all_currencies().items():
            rows.append(
                {
                    "day": day,
                    "agent_id": portfolio.agent_id,
                    "cash": amount,
                    "currency": ccy,
                }
            )
        eod_cash_df = pd.DataFrame(rows)
        logger.info(f"eod_cash_df: {eod_cash_df.head()}")
        repository.save_eod_cash(eod_cash_df=eod_cash_df)

        # Persist the value computed at the portfolio valuation barrier.
        eod_portfolio_value_df = pd.DataFrame(
            [
                {
                    "day": day,
                    "agent_id": portfolio.agent_id,
                    "portfolio_value": portfolio.portfolio_value,
                }
            ]
        )
        logger.info(f"eod_portfolio_value_df: {eod_portfolio_value_df.head()}")
        repository.save_eod_portfolio_value(eod_portfolio_value_df=eod_portfolio_value_df)
