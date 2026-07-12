import httpx
import pytest

from evidence_alpha.agents.sec_filings import SecFilingAgent
from evidence_alpha.config import Settings
from evidence_alpha.models import AgentResult

USER_AGENT = "EvidenceAlpha research@example.org"


@pytest.fixture(autouse=True)
def clear_sec_mapping_cache() -> None:
    SecFilingAgent.clear_mapping_cache()


def live_settings(user_agent: str = USER_AGENT) -> Settings:
    return Settings(
        mock_mode=False,
        sec_user_agent=user_agent,
        http_timeout_seconds=1,
        _env_file=None,
    )


def ticker_mapping() -> dict[str, dict[str, object]]:
    return {
        "0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
        "1": {"cik_str": 320193, "ticker": "AAPL", "title": "APPLE INC"},
    }


def submissions(
    forms: list[str] | None = None,
) -> dict[str, object]:
    selected_forms = forms if forms is not None else [
        "8-K",
        "10-Q",
        "10-K",
        "4",
        "S-1",
        "13D",
        "13G",
        "DEF 14A",
    ]
    count = len(selected_forms)
    return {
        "filings": {
            "recent": {
                "form": selected_forms,
                "filingDate": [f"2025-01-{index + 1:02d}" for index in range(count)],
                "reportDate": ["2024-12-31"] * count,
                "accessionNumber": [
                    f"0001045810-25-{index + 1:06d}" for index in range(count)
                ],
                "primaryDocument": [
                    f"filing-{index + 1}.htm" for index in range(count)
                ],
            }
        }
    }


def sec_transport(
    submissions_payload: object,
    mapping_payload: object | None = None,
) -> httpx.MockTransport:
    mapping = ticker_mapping() if mapping_payload is None else mapping_payload

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == USER_AGENT
        if request.url.path == "/files/company_tickers.json":
            return httpx.Response(200, json=mapping)
        assert request.url.path == "/submissions/CIK0001045810.json"
        return httpx.Response(200, json=submissions_payload)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_sec_mock_contains_labeled_8k_and_10q() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("mock mode must not make HTTP requests")

    agent = SecFilingAgent(
        Settings(mock_mode=True, _env_file=None), httpx.MockTransport(handler)
    )
    first = await agent.run("NVDA")
    second = await agent.run("nvda")
    assert isinstance(first, AgentResult)
    assert first.data == second.data
    assert {filing["form"] for filing in first.data["filings"]} == {"8-K", "10-Q"}
    assert first.data["is_current"] is False
    assert "not live SEC primary evidence" in first.data["authority"]
    assert all(item.source_type == "mock_sec_filing" for item in first.evidence)
    assert all("mock.example.com" in (item.url or "") for item in first.evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_agent",
    ["", "EvidenceAlpha contact@example.com", "contact@example.org"],
)
async def test_missing_or_placeholder_sec_user_agent_disables_live_mode(
    user_agent: str,
) -> None:
    result = await SecFilingAgent(live_settings(user_agent)).run("NVDA")
    assert result.status == "disabled"
    assert "SEC_USER_AGENT" in result.warnings[0]


def test_cik_zero_padding() -> None:
    assert SecFilingAgent.normalize_cik(1045810) == "0001045810"
    assert SecFilingAgent.normalize_cik("320193") == "0000320193"
    with pytest.raises(ValueError):
        SecFilingAgent.normalize_cik("invalid")


@pytest.mark.asyncio
async def test_ticker_mapping_is_normalized_and_cached() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=ticker_mapping())

    agent = SecFilingAgent(live_settings(), httpx.MockTransport(handler))
    first = await agent._ticker_mapping(USER_AGENT)
    second = await agent._ticker_mapping(USER_AGENT)
    assert first["NVDA"] == "0001045810"
    assert second == first
    assert calls == 1


@pytest.mark.asyncio
async def test_live_filing_filtering_and_official_urls() -> None:
    result = await SecFilingAgent(
        live_settings(), sec_transport(submissions())
    ).run("nvda")
    assert isinstance(result, AgentResult)
    assert result.status == "healthy"
    assert result.data["cik"] == "0001045810"
    assert len(result.data["filings"]) == 7
    assert {item["form"] for item in result.data["filings"]} == {
        "8-K",
        "10-Q",
        "10-K",
        "4",
        "S-1",
        "13D",
        "13G",
    }
    first = result.data["filings"][0]
    assert first["report_date"] == "2024-12-31"
    assert first["accession_number"] == "0001045810-25-000001"
    assert first["primary_document"] == "filing-1.htm"
    assert first["url"] == (
        "https://www.sec.gov/Archives/edgar/data/1045810/"
        "000104581025000001/filing-1.htm"
    )
    assert result.evidence[0].source_type == "sec_primary_filing"
    assert result.evidence[0].summary == ""


@pytest.mark.asyncio
async def test_returns_at_most_ten_filings() -> None:
    result = await SecFilingAgent(
        live_settings(), sec_transport(submissions(["8-K"] * 12))
    ).run("NVDA")
    assert len(result.data["filings"]) == 10


@pytest.mark.asyncio
async def test_empty_filing_list_is_degraded() -> None:
    result = await SecFilingAgent(
        live_settings(), sec_transport(submissions([]))
    ).run("NVDA")
    assert result.status == "degraded"
    assert result.data["filings"] == []


@pytest.mark.asyncio
async def test_unknown_ticker_is_degraded_without_submissions_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/files/company_tickers.json"
        return httpx.Response(200, json=ticker_mapping())

    result = await SecFilingAgent(
        live_settings(), httpx.MockTransport(handler)
    ).run("UNKNOWN")
    assert result.status == "degraded"
    assert "No SEC ticker-to-CIK mapping" in result.warnings[0]


@pytest.mark.asyncio
async def test_http_timeout_retries_twice() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    result = await SecFilingAgent(
        live_settings(), httpx.MockTransport(handler)
    ).run("NVDA")
    assert result.status == "failed"
    assert result.error == "SEC request timed out after retries."
    assert calls == 3


@pytest.mark.asyncio
async def test_rate_limiting_retries_twice() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"message": "rate limited"})

    result = await SecFilingAgent(
        live_settings(), httpx.MockTransport(handler)
    ).run("NVDA")
    assert result.status == "failed"
    assert result.error == "SEC rate limit persisted after retries."
    assert calls == 3


@pytest.mark.asyncio
async def test_invalid_submissions_schema_fails_safely() -> None:
    result = await SecFilingAgent(
        live_settings(), sec_transport({"filings": {"recent": {}}})
    ).run("NVDA")
    assert result.status == "failed"
    assert result.error == "SEC submissions response had an unexpected schema."
