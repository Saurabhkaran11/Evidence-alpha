from datetime import UTC, datetime
from typing import Any

import pytest

from evidence_alpha.agents.sentiment import SentimentAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult, EvidenceItem


def evidence(
    evidence_id: str,
    title: str,
    summary: str = "",
    source_type: str = "financial_news",
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        ticker="NVDA",
        agent_name="FinancialNewsAgent",
        source_name="Test News",
        source_type=source_type,
        title=title,
        retrieved_at=datetime.now(UTC),
        summary=summary,
    )


async def run_lexical(*items: EvidenceItem) -> AgentResult:
    agent = SentimentAgent(
        Settings(sentiment_backend="lexical", mock_mode=True, _env_file=None)
    )
    return await agent.run("NVDA", {"evidence": list(items)})


@pytest.mark.asyncio
async def test_positive_language_and_evidence_link() -> None:
    result = await run_lexical(
        evidence("positive-1", "Revenue growth beat expectations with strong profit")
    )
    record = result.data["sentiments"][0]
    assert record["evidence_id"] == "positive-1"
    assert record["sentiment"] == "positive"
    assert 0 < record["score"] <= 1
    assert 0 <= record["confidence"] <= 1
    assert record["affected_dimension"] == "revenue"


@pytest.mark.asyncio
async def test_negative_language_and_legal_dimension() -> None:
    result = await run_lexical(
        evidence("negative-1", "Lawsuit investigation creates weak outlook")
    )
    record = result.data["sentiments"][0]
    assert record["sentiment"] == "negative"
    assert -1 <= record["score"] < 0
    assert record["affected_dimension"] == "legal"


@pytest.mark.asyncio
async def test_neutral_ambiguous_language_has_low_confidence() -> None:
    result = await run_lexical(
        evidence("neutral-1", "Company schedules annual meeting")
    )
    record = result.data["sentiments"][0]
    assert record["sentiment"] == "neutral"
    assert record["score"] == 0
    assert record["confidence"] < 0.3
    assert record["affected_dimension"] == "general"


@pytest.mark.asyncio
async def test_negation_is_handled_conservatively() -> None:
    result = await run_lexical(evidence("negated-1", "Revenue did not decline"))
    record = result.data["sentiments"][0]
    assert record["sentiment"] == "neutral"
    assert record["affected_dimension"] == "revenue"


@pytest.mark.asyncio
async def test_empty_evidence_list() -> None:
    result = await run_lexical()
    assert result.status == "healthy"
    assert result.data["sentiments"] == []


@pytest.mark.asyncio
async def test_missing_text_is_neutral() -> None:
    result = await run_lexical(evidence("missing-1", "", "", "sec_primary_filing"))
    record = result.data["sentiments"][0]
    assert record["sentiment"] == "neutral"
    assert record["confidence"] == 0.15


@pytest.mark.asyncio
async def test_non_news_or_filing_evidence_is_ignored() -> None:
    result = await run_lexical(
        evidence("market-1", "Price surged", source_type="market_quote")
    )
    assert result.data["sentiments"] == []


@pytest.mark.asyncio
async def test_optional_backend_failure_falls_back_without_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "private-huggingface-token"
    agent = SentimentAgent(
        Settings(
            sentiment_backend="huggingface",
            huggingface_token=secret,
            _env_file=None,
        )
    )

    def fail_loading(items: list[EvidenceItem]) -> list[dict[str, Any]]:
        del items
        raise RuntimeError(f"model failed with token {secret}")

    monkeypatch.setattr(agent, "_huggingface_records", fail_loading)
    result = await agent.run(
        "NVDA", {"evidence": [evidence("fallback-1", "Strong revenue growth")]}
    )
    assert result.status == "degraded"
    assert result.data["sentiments"][0]["sentiment"] == "positive"
    assert "lexical fallback" in result.warnings[0]
    assert secret not in str(result.model_dump())
