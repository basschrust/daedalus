"""Read executed agent turnover for plots, without additional EOD tables.

One row in ``trades`` describes one *agent side* of an execution. We do not
halve or deduplicate it when reporting one agent's buys and sells.
"""

from __future__ import annotations

import pandas as pd

COLUMNS = ["day", "asset_id", "order_side", "native_turnover"]


def load_agent_daily_trade_value(*, repository, agent_id: int) -> pd.DataFrame:
    """Return daily gross executed turnover by instrument and side, in local currency.

    Do not use order submissions or differences in EOD positions: a round trip
    can have zero EOD inventory change while generating substantial turnover.
    Contract multipliers and currency conversion are applied by the plot layer.
    """
    sql = """
        SELECT day, asset_id, order_side,
               SUM(executed_volume * executed_price) AS native_turnover
        FROM market_trades
        WHERE agent_id = {param} AND order_side IN (-1, 1)
        GROUP BY day, asset_id, order_side
        ORDER BY day, asset_id, order_side
    """
    if hasattr(repository, "_read"):
        frame = repository._read(sql.format(param="%s"), (agent_id,), COLUMNS)
    else:
        frame = repository.connection.execute(
            sql.format(param="?"), parameters=[agent_id]
        ).fetchdf()
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Agent trade activity query must return a DataFrame")
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    if set(COLUMNS) - set(frame.columns):
        raise ValueError("Agent trade activity query has missing columns")
    return frame[COLUMNS]
