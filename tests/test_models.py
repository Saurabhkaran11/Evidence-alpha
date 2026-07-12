from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult


def test_agent_result_validation() -> None:
    now = datetime.now(UTC)
    result = AgentResult(
        agent_name="MarketDataAgent",
        source_name="mock",
        status="healthy",
        started_at=now,
        completed_at=now,
        latency_ms=0,
    )
    assert result.status == "healthy"
    with pytest.raises(ValidationError):
        AgentResult(
            agent_name="MarketDataAgent",
            source_name="mock",
            status="unknown",
            started_at=now,
            completed_at=now,
            latency_ms=-1,
        )


def test_secret_values_are_excluded_from_serialization() -> None:
    secret = "private-test-value"
    settings = Settings(
        market_data_api_key=secret,
        news_api_key=secret,
        openai_api_key=secret,
        huggingface_token=secret,
        _env_file=None,
    )
    assert secret not in str(settings.model_dump())
    assert "market_data_api_key" not in settings.model_dump()
