from datetime import UTC, datetime, timedelta

import httpx
import pytest

from evidence_alpha.agents.financial_news import FinancialNewsAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult


@pytest.mark.asyncio
async def test_news_mock_deduplicates_and_labels_evidence() -> None:
    agent = FinancialNewsAgent(Settings(mock_mode=True, _env_file=None))
    first = await agent.run("NVDA")
    second = await agent.run("nvda")
    assert isinstance(first, AgentResult)
    assert first.data == second.data
    assert first.data["article_count"] == 3
    assert len(first.evidence) == 3
    assert all(item.title.startswith("MOCK:") for item in first.evidence)
    assert all("mock.example.com" in (item.url or "") for item in first.evidence)


@pytest.mark.asyncio
async def test_default_watchlist_has_mock_news() -> None:
    settings = Settings(mock_mode=True, _env_file=None)
    agent = FinancialNewsAgent(settings)
    for ticker in settings.default_watchlist:
        result = await agent.run(ticker)
        assert result.evidence


@pytest.mark.asyncio
async def test_missing_news_key_disables_live_mode() -> None:
    settings = Settings(mock_mode=False, news_api_key=None, _env_file=None)
    result = await FinancialNewsAgent(settings).run("NVDA")
    assert result.status == "disabled"
    assert "NEWS_API_KEY" in result.warnings[0]


def live_settings(token: str = "news-secret-token") -> Settings:
    return Settings(
        mock_mode=False,
        news_api_key=token,
        news_api_base_url="https://finnhub.test/api/v1",
        news_lookback_hours=24,
        http_timeout_seconds=1,
        _env_file=None,
    )


def article(
    headline: str,
    url: str,
    published_at: datetime,
    summary: str = "NVDA product update summary",
) -> dict[str, object]:
    return {
        "headline": headline,
        "url": url,
        "datetime": int(published_at.timestamp()),
        "summary": summary,
        "source": "Example Publisher",
    }


@pytest.mark.asyncio
async def test_successful_company_news_filters_dates_and_removes_duplicates() -> None:
    now = datetime.now(UTC)
    response = [
        article(
            "NVDA launches product",
            "https://publisher.test/one",
            now - timedelta(hours=1),
        ),
        article(
            "  nvda launches product! ",
            "https://publisher.test/two",
            now - timedelta(hours=2),
        ),
        article(
            "NVDA second update", "https://publisher.test/one", now - timedelta(hours=3)
        ),
        article(
            "Old NVDA story", "https://publisher.test/old", now - timedelta(days=2)
        ),
        article(
            "NVIDIA capacity update",
            "https://publisher.test/three",
            now - timedelta(hours=4),
            "",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/company-news"
        assert request.url.params["symbol"] == "NVDA"
        assert "token" not in request.url.params
        assert request.headers["X-Finnhub-Token"] == "news-secret-token"
        return httpx.Response(200, json=response)

    agent = FinancialNewsAgent(live_settings(), httpx.MockTransport(handler))
    result = await agent.run("NVDA", {"company_name": "NVIDIA"})
    assert isinstance(result, AgentResult)
    assert result.status == "healthy"
    assert result.data["article_count"] == 2
    assert all(
        item.published_at >= now - timedelta(hours=24) for item in result.evidence
    )
    assert result.evidence[0].url == "https://publisher.test/one"
    assert all(item.evidence_id.startswith("finnhub-news-") for item in result.evidence)
    assert result.evidence[1].summary == ""


@pytest.mark.asyncio
async def test_empty_news_response_is_degraded() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=[]))
    result = await FinancialNewsAgent(live_settings(), transport).run("NVDA")
    assert result.status == "degraded"
    assert result.data["articles"] == []


@pytest.mark.asyncio
async def test_news_invalid_json_fails_without_token() -> None:
    token = "news-secret-token"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"not-json",
            headers={"content-type": "application/json"},
        )
    )
    result = await FinancialNewsAgent(live_settings(token), transport).run("NVDA")
    assert result.status == "failed"
    assert result.error == "Finnhub returned invalid JSON."
    assert token not in (result.error or "")


@pytest.mark.asyncio
async def test_news_unexpected_response_shape_fails() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"articles": []})
    )
    result = await FinancialNewsAgent(live_settings(), transport).run("NVDA")
    assert result.status == "failed"


@pytest.mark.asyncio
async def test_news_mock_mode_remains_deterministic_without_http() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("mock mode must not make HTTP requests")

    agent = FinancialNewsAgent(
        Settings(mock_mode=True, news_api_key="unused", _env_file=None),
        httpx.MockTransport(handler),
    )
    first = await agent.run("NVDA")
    second = await agent.run("NVDA")
    assert first.data == second.data
    assert first.data["is_mock"] is True
