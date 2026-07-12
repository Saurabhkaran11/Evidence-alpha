from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from evidence_alpha import database
from evidence_alpha.agents.financial_news import FinancialNewsAgent
from evidence_alpha.agents.market_data import MarketDataAgent
from evidence_alpha.agents.reasoning import MarketReasoningAgent
from evidence_alpha.agents.sec_filings import SecFilingAgent
from evidence_alpha.agents.sentiment import SentimentAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult, ResearchBundle
from evidence_alpha.orchestrator import ResearchOrchestrator


class RaisingAgent:
    agent_name = "FinancialNewsAgent"
    source_name = "Raising Test Source"

    async def run(
        self, ticker: str, context: dict[str, Any] | None = None
    ) -> AgentResult:
        del ticker, context
        raise RuntimeError("unexpected secret-bearing failure")


class DisabledAgent:
    def __init__(self, agent_name: str) -> None:
        self.agent_name = agent_name
        self.source_name = "Disabled Test Source"

    async def run(
        self, ticker: str, context: dict[str, Any] | None = None
    ) -> AgentResult:
        del ticker, context
        now = datetime.now(UTC)
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status="disabled",
            started_at=now,
            completed_at=now,
            latency_ms=0,
            warnings=["Test integration is not configured."],
        )


def settings(database_path: Path) -> Settings:
    return Settings(
        mock_mode=True,
        sentiment_backend="lexical",
        openai_api_key=None,
        openai_model=None,
        database_path=database_path,
        _env_file=None,
    )


def orchestrator(config: Settings, **overrides: Any) -> ResearchOrchestrator:
    return ResearchOrchestrator(
        settings=config,
        market_agent=overrides.get("market_agent") or MarketDataAgent(config),
        news_agent=overrides.get("news_agent") or FinancialNewsAgent(config),
        sec_agent=overrides.get("sec_agent") or SecFilingAgent(config),
        sentiment_agent=SentimentAgent(config),
        reasoning_agent=MarketReasoningAgent(config),
    )


@pytest.mark.asyncio
async def test_successful_complete_mock_research_and_persistence(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path / "research.db")
    bundle = await orchestrator(config).run("nvda")
    assert isinstance(bundle, ResearchBundle)
    assert bundle.ticker == "NVDA"
    assert bundle.market and bundle.market.status == "healthy"
    assert bundle.news and bundle.news.status == "healthy"
    assert bundle.sec and bundle.sec.status == "healthy"
    assert bundle.sentiment and bundle.sentiment.status == "healthy"
    assert bundle.reasoning and bundle.reasoning.status == "degraded"
    assert len(bundle.health) == 5
    assert bundle.warnings == []

    runs = database.list_recent_agent_runs(config.database_path)
    stored_evidence = database.list_recent_evidence_for_ticker(
        config.database_path, "NVDA"
    )
    report = database.latest_research_report_for_ticker(config.database_path, "NVDA")
    health = database.list_recent_agent_health(config.database_path)
    assert len(runs) == 5
    assert len(stored_evidence) == 6
    assert report is not None
    assert report.evidence_ids == ["mock-market-nvda"]
    assert any(item.used_in_final_summary for item in stored_evidence)
    assert len(health) == 5
    assert database.list_available_report_tickers(config.database_path) == ["NVDA"]


@pytest.mark.asyncio
async def test_one_source_failure_is_isolated(tmp_path: Path) -> None:
    config = settings(tmp_path / "failure.db")
    bundle = await orchestrator(config, news_agent=RaisingAgent()).run("NVDA")
    assert bundle.news and bundle.news.status == "failed"
    assert "secret-bearing" not in (bundle.news.error or "")
    assert bundle.market and bundle.market.status == "healthy"
    assert bundle.sec and bundle.sec.status == "healthy"
    assert bundle.reasoning is not None
    news_health = next(
        item for item in bundle.health if item.agent_name == "FinancialNewsAgent"
    )
    assert news_health.quality_score == 0


@pytest.mark.asyncio
async def test_all_source_agents_unavailable_still_runs_reasoning(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path / "unavailable.db")
    runner = ResearchOrchestrator(
        settings=config,
        market_agent=DisabledAgent("MarketDataAgent"),
        news_agent=DisabledAgent("FinancialNewsAgent"),
        sec_agent=DisabledAgent("SecFilingAgent"),
        sentiment_agent=SentimentAgent(config),
        reasoning_agent=MarketReasoningAgent(config),
    )
    bundle = await runner.run("NVDA")
    assert bundle.sentiment and bundle.sentiment.status == "healthy"
    assert bundle.reasoning and bundle.reasoning.status == "degraded"
    assert bundle.reasoning.data["insufficient_evidence"] is True
    assert all(
        item.status == "disabled"
        for item in [bundle.market, bundle.news, bundle.sec]
        if item
    )


@pytest.mark.asyncio
async def test_database_error_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = settings(tmp_path / "broken.db")

    def fail_schema(path: str | Path) -> None:
        del path
        raise OSError("disk unavailable")

    monkeypatch.setattr(database, "initialize_schema", fail_schema)
    bundle = await orchestrator(config).run("NVDA")
    assert bundle.market and bundle.market.status == "healthy"
    assert bundle.reasoning is not None
    assert bundle.warnings == [
        "Database persistence failed during schema initialization: OSError."
    ]


@pytest.mark.asyncio
async def test_mock_execution_data_is_deterministic(tmp_path: Path) -> None:
    first = await orchestrator(settings(tmp_path / "first.db")).run("NVDA")
    second = await orchestrator(settings(tmp_path / "second.db")).run("NVDA")
    assert first.market and second.market and first.market.data == second.market.data
    assert first.news and second.news and first.news.data == second.news.data
    assert first.sec and second.sec and first.sec.data == second.sec.data
    assert first.sentiment and second.sentiment
    assert first.sentiment.data == second.sentiment.data
    assert first.reasoning and second.reasoning
    assert first.reasoning.data == second.reasoning.data
