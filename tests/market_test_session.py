"""Small test coordinator for isolated exchange fixtures.

Markets receive only registration metadata and detached batches/aggregates,
just as in Simulator. The fixture owns the participants and their accounts.
"""

from collections.abc import Iterable

from marketsim.agent.agent import Agent
from marketsim.market.fourheap import MatchedOrder
from marketsim.market.instruments.security import Security
from marketsim.market.market_data.lifecycle_view import MarketClosingMetrics
from marketsim.market.price import Price
from marketsim.settlement.daily import ExpiryBatch
from marketsim.settlement.engine import SettlementEngine


class MarketTestSession:
    @staticmethod
    def register(*, market: Security, agents: Iterable[Agent]) -> None:
        for agent in agents:
            market.register_participant(agent_id=agent.agent_id, group=agent.group)

    @staticmethod
    def settle_matches(
        *, market: Security, matched_orders: list[MatchedOrder], agents: Iterable[Agent], tick: int
    ) -> None:
        actors = {agent.agent_id: agent for agent in agents}
        batch = market.publish_execution_batch(matched_orders=matched_orders, tick=tick)
        SettlementEngine(day=market.current_day, tick=tick).settle_batch(
            batch=batch, portfolios={i: actor.portfolio for i, actor in actors.items()}
        )
        for leg in batch.legs:
            actors[leg.agent_id].on_execution(execution=leg, terms=batch.terms)

    @staticmethod
    def settle_expiry(*, market: Security, agents: Iterable[Agent] = ()) -> ExpiryBatch | None:
        actors = {agent.agent_id: agent for agent in agents}
        batch = market.prepare_expiry()
        if batch is not None:
            SettlementEngine(day=market.current_day).settle_batch(
                batch=batch, portfolios={i: actors[i].portfolio for i in batch.participant_ids}
            )
            market.complete_expiry(batch=batch)
            if batch.terms.instrument_class == "future":
                for i in batch.participant_ids:
                    actors[i].retire_expired_future(contract=actors[i].markets[market.asset_id])
        return batch

    @staticmethod
    def exercise(*, market: Security) -> Price | int:
        batch = MarketTestSession.settle_expiry(market=market)
        if batch is None:
            return 0
        assert batch.premium is not None
        return Price(batch.premium)

    @staticmethod
    def close(*, market: Security, agents: Iterable[Agent] = ()) -> None:
        if market.eod_status == "closed":
            return
        actors = {agent.agent_id: agent for agent in agents}
        market.close_session()
        market.finalize_session_prices()
        MarketTestSession.settle_expiry(market=market, agents=actors.values())
        market.publish_participant_metrics(
            metrics=MarketClosingMetrics.capture(
                asset_id=market.asset_id,
                day=market.current_day,
                instrument_class=market.instrument_class,
                participants={i: actors[i] for i in market.agents},
            )
        )
        market.persist_eod()
