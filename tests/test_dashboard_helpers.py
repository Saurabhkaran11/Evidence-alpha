from datetime import UTC, datetime

from evidence_alpha.dashboard_helpers import (
    empty_state,
    format_evidence_rows,
    format_health_rows,
    format_overview,
    redact_safe_text,
)
from evidence_alpha.models import AgentHealth, AgentResult, EvidenceItem, ResearchBundle


def result(
    agent_name: str,
    data: dict[str, object] | None = None,
    evidence: list[EvidenceItem] | None = None,
) -> AgentResult:
    now = datetime.now(UTC)
    return AgentResult(
        agent_name=agent_name,
        source_name="Mock Test Source",
        status="healthy",
        started_at=now,
        completed_at=now,
        latency_ms=12,
        data=data or {},
        evidence=evidence or [],
    )


def bundle_with_missing_data() -> ResearchBundle:
    return ResearchBundle(ticker="NVDA", generated_at=datetime.now(UTC))


def test_overview_values_handle_missing_data() -> None:
    overview = format_overview(bundle_with_missing_data())
    assert overview["Ticker"] == "NVDA"
    assert overview["Current price"] == "—"
    assert overview["Percentage change"] == "—"
    assert overview["Final confidence"] == "—"
    assert overview["Unique news"] == "0"
    assert overview["Recent filings"] == "0"


def test_evidence_rows_include_sentiment_and_mock_label() -> None:
    now = datetime.now(UTC)
    item = EvidenceItem(
        evidence_id="mock-news-1",
        ticker="NVDA",
        agent_name="FinancialNewsAgent",
        source_name="Mock Financial News",
        source_type="mock_financial_news",
        title="MOCK: Revenue growth",
        url="https://mock.example.com/news/1",
        published_at=now,
        retrieved_at=now,
        relevance_score=0.9,
        used_in_final_summary=True,
    )
    bundle = ResearchBundle(
        ticker="NVDA",
        generated_at=now,
        news=result("FinancialNewsAgent", evidence=[item]),
        sentiment=result(
            "SentimentAgent",
            data={
                "sentiments": [{"evidence_id": "mock-news-1", "sentiment": "positive"}]
            },
        ),
    )
    row = format_evidence_rows(bundle)[0]
    assert row["Mode"] == "MOCK"
    assert row["Sentiment"] == "positive"
    assert row["Used"] is True
    assert row["URL"] == "https://mock.example.com/news/1"


def test_health_rows_include_source_and_status_label() -> None:
    now = datetime.now(UTC)
    health = AgentHealth(
        agent_name="MarketDataAgent",
        status="healthy",
        checked_at=now,
        latency_ms=12,
        evidence_count=1,
        quality_score=100,
        reason="All components passed.",
        recommended_action="No action required.",
    )
    bundle = ResearchBundle(
        ticker="NVDA",
        generated_at=now,
        market=result("MarketDataAgent"),
        health=[health],
    )
    row = format_health_rows(bundle)[0]
    assert row["Source"] == "Mock Test Source"
    assert row["Status"] == "🟢 Healthy"
    assert row["Quality score"] == 100


def test_secret_redaction() -> None:
    text = "Authorization: Bearer private-token password=hunter2 API_KEY=abc123"
    redacted = redact_safe_text(text)
    assert "private-token" not in redacted
    assert "hunter2" not in redacted
    assert "abc123" not in redacted
    assert redacted.count("[REDACTED]") == 3


def test_general_redactor_removes_complete_bearer_value() -> None:
    from evidence_alpha.logging_config import redact

    redacted = str(redact("Authorization: Bearer private-token"))
    assert "private-token" not in redacted
    assert redacted == "Authorization: [REDACTED]"


def test_empty_state_formatting() -> None:
    assert "No research has run" in empty_state("research")
    assert "No recent news" in empty_state("news")
    assert "No recent SEC filings" in empty_state("filings")
    assert "No stored research" in empty_state("history")
    assert empty_state("unknown") == "No data is available."
