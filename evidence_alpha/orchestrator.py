import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from evidence_alpha import database
from evidence_alpha.agents.base import BaseAgent
from evidence_alpha.agents.financial_news import FinancialNewsAgent
from evidence_alpha.agents.market_data import MarketDataAgent
from evidence_alpha.agents.reasoning import MarketReasoningAgent
from evidence_alpha.agents.sec_filings import SecFilingAgent
from evidence_alpha.agents.sentiment import SentimentAgent
from evidence_alpha.config import Settings, get_settings
from evidence_alpha.health import HealthMonitor
from evidence_alpha.models import (
    AgentHealth,
    AgentResult,
    EvidenceItem,
    ResearchBundle,
    ResearchReport,
)


class RunnableAgent(Protocol):
    agent_name: str
    source_name: str

    async def run(
        self, ticker: str, context: dict[str, Any] | None = None
    ) -> AgentResult: ...


class ResearchOrchestrator:
    """Coordinate agents while preserving individual failure boundaries."""

    def __init__(
        self,
        settings: Settings | None = None,
        market_agent: RunnableAgent | None = None,
        news_agent: RunnableAgent | None = None,
        sec_agent: RunnableAgent | None = None,
        sentiment_agent: RunnableAgent | None = None,
        reasoning_agent: RunnableAgent | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.market_agent = market_agent or MarketDataAgent(self.settings)
        self.news_agent = news_agent or FinancialNewsAgent(self.settings)
        self.sec_agent = sec_agent or SecFilingAgent(self.settings)
        self.sentiment_agent = sentiment_agent or SentimentAgent(self.settings)
        self.reasoning_agent = reasoning_agent or MarketReasoningAgent(self.settings)

    async def run(self, ticker: str) -> ResearchBundle:
        normalized = BaseAgent.normalize_ticker(ticker)
        source_agents = [self.market_agent, self.news_agent, self.sec_agent]
        source_outputs = await asyncio.gather(
            *(agent.run(normalized) for agent in source_agents),
            return_exceptions=True,
        )
        source_results = [
            self._coerce_result(agent, output)
            for agent, output in zip(source_agents, source_outputs, strict=True)
        ]
        market, news, sec = source_results
        evidence = [item for result in source_results for item in result.evidence]

        sentiment = await self._run_isolated(
            self.sentiment_agent,
            normalized,
            {"evidence": evidence},
        )
        reasoning = await self._run_isolated(
            self.reasoning_agent,
            normalized,
            {
                "ticker": normalized,
                "market_result": market,
                "news_result": news,
                "sec_result": sec,
                "sentiment_result": sentiment,
            },
        )
        self._mark_contributions(evidence, reasoning)

        all_results = [market, news, sec, sentiment, reasoning]
        generated_at = datetime.now(UTC)
        health = HealthMonitor.evaluate(all_results, generated_at)
        report = self._build_report(
            normalized, generated_at, reasoning, evidence, health
        )
        warnings = self._persist(all_results, evidence, report, health)
        return ResearchBundle(
            ticker=normalized,
            generated_at=generated_at,
            market=market,
            news=news,
            sec=sec,
            sentiment=sentiment,
            reasoning=reasoning,
            health=health,
            warnings=warnings,
        )

    async def _run_isolated(
        self,
        agent: RunnableAgent,
        ticker: str,
        context: dict[str, Any],
    ) -> AgentResult:
        try:
            output = await agent.run(ticker, context)
        except Exception as exc:
            return self._unexpected_failure(agent, exc)
        return self._coerce_result(agent, output)

    @staticmethod
    def _coerce_result(agent: RunnableAgent, output: object) -> AgentResult:
        if isinstance(output, AgentResult):
            return output
        if isinstance(output, BaseException):
            return ResearchOrchestrator._unexpected_failure(agent, output)
        return ResearchOrchestrator._unexpected_failure(
            agent, TypeError("Agent returned an invalid result")
        )

    @staticmethod
    def _unexpected_failure(
        agent: RunnableAgent, exception: BaseException
    ) -> AgentResult:
        del exception
        timestamp = datetime.now(UTC)
        return AgentResult(
            agent_name=agent.agent_name,
            source_name=agent.source_name,
            status="failed",
            started_at=timestamp,
            completed_at=timestamp,
            latency_ms=0,
            error=f"Unexpected {agent.agent_name} failure was isolated safely.",
        )

    @staticmethod
    def _mark_contributions(
        evidence: list[EvidenceItem], reasoning: AgentResult
    ) -> None:
        raw_ids = reasoning.data.get("supporting_evidence_ids", [])
        requested_ids = (
            {item for item in raw_ids if isinstance(item, str)}
            if isinstance(raw_ids, list)
            else set()
        )
        valid_ids = {item.evidence_id for item in evidence}
        used_ids = requested_ids & valid_ids
        for item in evidence:
            item.used_in_final_summary = item.evidence_id in used_ids

    @staticmethod
    def _build_report(
        ticker: str,
        generated_at: datetime,
        reasoning: AgentResult,
        evidence: list[EvidenceItem],
        health: list[AgentHealth],
    ) -> ResearchReport:
        summary = reasoning.data.get("market_summary")
        if not isinstance(summary, str) or not summary:
            summary = "No market summary was produced."
        confidence = reasoning.data.get("confidence", 0.0)
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            confidence = 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        used_ids = [item.evidence_id for item in evidence if item.used_in_final_summary]
        report_id = f"{ticker}-{generated_at.strftime('%Y%m%dT%H%M%S%fZ')}"
        return ResearchReport(
            report_id=report_id,
            ticker=ticker,
            generated_at=generated_at,
            summary=summary,
            confidence=confidence,
            evidence_ids=used_ids,
            metadata={
                "reasoning": reasoning.data,
                "health": [item.model_dump(mode="json") for item in health],
            },
        )

    def _persist(
        self,
        results: list[AgentResult],
        evidence: list[EvidenceItem],
        report: ResearchReport,
        health: list[AgentHealth],
    ) -> list[str]:
        database_path = Path(self.settings.database_path)
        warnings: list[str] = []
        try:
            database.initialize_schema(database_path)
        except Exception as exc:
            return [self._persistence_warning("schema initialization", exc)]

        for result in results:
            try:
                database.save_agent_result(database_path, result)
            except Exception as exc:
                warnings.append(
                    self._persistence_warning(f"agent run {result.agent_name}", exc)
                )
        for operation, callback in (
            ("evidence", lambda: database.save_evidence_items(database_path, evidence)),
            (
                "research report",
                lambda: database.save_research_report(database_path, report),
            ),
            ("agent health", lambda: database.save_agent_health(database_path, health)),
        ):
            try:
                callback()
            except Exception as exc:
                warnings.append(self._persistence_warning(operation, exc))
        return warnings

    @staticmethod
    def _persistence_warning(operation: str, exception: Exception) -> str:
        return (
            f"Database persistence failed during {operation}: "
            f"{type(exception).__name__}."
        )


async def run_research(ticker: str) -> ResearchBundle:
    """Run a complete EvidenceAlpha research sequence."""

    return await ResearchOrchestrator().run(ticker)
