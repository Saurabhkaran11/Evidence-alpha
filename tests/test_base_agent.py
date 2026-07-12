from datetime import datetime
from typing import Any

import pytest

from evidence_alpha.agents.base import BaseAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult


class ExplodingAgent(BaseAgent):
    agent_name = "ExplodingAgent"
    source_name = "Test Source"

    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        del ticker, context, started_at, started_ns
        raise RuntimeError("API key=super-secret-value")


def test_ticker_normalization() -> None:
    assert BaseAgent.normalize_ticker(" brk.b ") == "BRK.B"
    assert BaseAgent.normalize_ticker("abc-1") == "ABC-1"


@pytest.mark.asyncio
async def test_invalid_ticker_returns_failed_result() -> None:
    result = await ExplodingAgent(Settings(_env_file=None)).run("bad ticker!")
    assert isinstance(result, AgentResult)
    assert result.status == "failed"


@pytest.mark.asyncio
async def test_exception_message_does_not_reveal_secret() -> None:
    result = await ExplodingAgent(Settings(_env_file=None)).run("NVDA")
    assert result.status == "failed"
    assert "super-secret-value" not in (result.error or "")
    assert "API key" not in (result.error or "")
