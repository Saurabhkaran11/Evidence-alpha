import logging

import httpx
import pytest

from evidence_alpha.agents.market_data import MarketDataAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult


@pytest.mark.asyncio
async def test_market_mock_is_deterministic_and_calculated() -> None:
    agent = MarketDataAgent(Settings(mock_mode=True, _env_file=None))
    first = await agent.run("nvda")
    second = await agent.run("NVDA")
    assert isinstance(first, AgentResult)
    assert first.data == second.data
    assert first.data["percentage_change"] == pytest.approx(
        ((138.40 - 134.80) / 134.80) * 100
    )
    assert first.data["volume_ratio"] == pytest.approx(210_000_000 / 180_000_000)
    assert first.source_name == "Mock Market Data"
    assert first.evidence[0].source_type == "mock_market_data"
    assert first.evidence[0].title.startswith("MOCK:")


@pytest.mark.asyncio
async def test_unknown_market_ticker_degrades_without_raising() -> None:
    result = await MarketDataAgent(Settings(mock_mode=True, _env_file=None)).run("XYZ")
    assert result.status == "degraded"
    assert result.data["ticker"] == "XYZ"


@pytest.mark.asyncio
async def test_missing_market_key_disables_live_mode() -> None:
    settings = Settings(mock_mode=False, market_data_api_key=None, _env_file=None)
    result = await MarketDataAgent(settings).run("NVDA")
    assert isinstance(result, AgentResult)
    assert result.status == "disabled"
    assert "MARKET_DATA_API_KEY" in result.warnings[0]


def live_settings(token: str = "market-secret-token") -> Settings:
    return Settings(
        mock_mode=False,
        market_data_api_key=token,
        market_data_base_url="https://finnhub.test/api/v1",
        http_timeout_seconds=1,
        _env_file=None,
    )


@pytest.mark.asyncio
async def test_successful_live_quote_and_missing_volume_warning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/quote"
        assert request.url.params["symbol"] == "NVDA"
        assert "token" not in request.url.params
        assert request.headers["X-Finnhub-Token"] == "market-secret-token"
        return httpx.Response(
            200,
            json={
                "c": 105.0,
                "pc": 100.0,
                "h": 106.0,
                "l": 99.0,
                "o": 101.0,
                "t": 1_735_689_600,
            },
        )

    agent = MarketDataAgent(live_settings(), httpx.MockTransport(handler))
    result = await agent.run("nvda")
    assert isinstance(result, AgentResult)
    assert result.status == "healthy"
    assert result.data["percentage_change"] == pytest.approx(5.0)
    assert result.data["event_threshold_crossed"] is True
    assert result.data["volume"] is None
    assert any("Volume anomaly" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_invalid_live_quote_response_fails() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"c": 0, "pc": 100, "t": 0})
    )
    result = await MarketDataAgent(live_settings(), transport).run("NVDA")
    assert result.status == "failed"


@pytest.mark.asyncio
async def test_authentication_failure_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": "bad token"})

    result = await MarketDataAgent(live_settings(), httpx.MockTransport(handler)).run(
        "NVDA"
    )
    assert result.status == "failed"
    assert result.error == "Finnhub authentication failed."
    assert calls == 1


@pytest.mark.asyncio
async def test_rate_limit_is_retried_at_most_twice() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"error": "slow down"})

    result = await MarketDataAgent(live_settings(), httpx.MockTransport(handler)).run(
        "NVDA"
    )
    assert result.status == "failed"
    assert "rate limit" in (result.error or "")
    assert calls == 3


@pytest.mark.asyncio
async def test_timeout_retries_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ReadTimeout("token=market-secret-token", request=request)
        return httpx.Response(
            200,
            json={"c": 101, "pc": 100, "h": 102, "l": 99, "o": 100, "t": 1_735_689_600},
        )

    result = await MarketDataAgent(live_settings(), httpx.MockTransport(handler)).run(
        "NVDA"
    )
    assert result.status == "healthy"
    assert calls == 3


@pytest.mark.asyncio
async def test_market_token_never_appears_in_error_or_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    token = "market-secret-token"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed token={token}", request=request)

    with caplog.at_level(logging.DEBUG):
        result = await MarketDataAgent(
            live_settings(token), httpx.MockTransport(handler)
        ).run("NVDA")
    assert token not in (result.error or "")
    assert token not in caplog.text


@pytest.mark.asyncio
async def test_market_mock_mode_does_not_use_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("mock mode must not make HTTP requests")

    agent = MarketDataAgent(
        Settings(mock_mode=True, market_data_api_key="unused", _env_file=None),
        httpx.MockTransport(handler),
    )
    result = await agent.run("NVDA")
    assert result.status == "healthy"
    assert result.data["is_mock"] is True
