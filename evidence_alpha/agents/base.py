import re
from abc import ABC, abstractmethod
from asyncio import sleep
from datetime import UTC, datetime
from time import perf_counter_ns
from typing import Any

import httpx

from evidence_alpha.config import Settings, get_settings
from evidence_alpha.models import AgentResult

TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.-]{0,14}$")
MAX_HTTP_ATTEMPTS = 3
USER_AGENT = "EvidenceAlpha/0.1 local-market-research"


class AgentHttpError(Exception):
    """A credential-safe external service error."""


class BaseAgent(ABC):
    """Shared execution contract for independently failing source agents."""

    agent_name: str
    source_name: str

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.transport = transport

    async def run(
        self, ticker: str, context: dict[str, Any] | None = None
    ) -> AgentResult:
        started_at = self.utc_now()
        started_ns = perf_counter_ns()
        try:
            normalized_ticker = self.normalize_ticker(ticker)
            return await self._run(
                normalized_ticker,
                context or {},
                started_at,
                started_ns,
            )
        except Exception as exc:  # Agent failures must remain isolated.
            return self.failed_result(started_at, started_ns, exc)

    @abstractmethod
    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        """Execute the source-specific behavior."""

    @staticmethod
    def normalize_ticker(ticker: str) -> str:
        normalized = ticker.strip().upper() if isinstance(ticker, str) else ""
        if not TICKER_PATTERN.fullmatch(normalized):
            raise ValueError(
                "Ticker must contain only letters, numbers, dots, or hyphens"
            )
        return normalized

    @staticmethod
    def utc_now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def latency_ms(started_ns: int) -> int:
        return max(0, (perf_counter_ns() - started_ns) // 1_000_000)

    def disabled_result(
        self,
        started_at: datetime,
        started_ns: int,
        warning: str,
    ) -> AgentResult:
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status="disabled",
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            warnings=[warning],
        )

    def failed_result(
        self,
        started_at: datetime,
        started_ns: int,
        exception: Exception,
    ) -> AgentResult:
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status="failed",
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            error=self.safe_exception_message(exception),
        )

    @staticmethod
    def safe_exception_message(exception: Exception) -> str:
        """Describe an error without copying potentially secret-bearing text."""

        if isinstance(exception, AgentHttpError):
            return str(exception)
        if isinstance(exception, ValueError):
            return "Invalid input. Check the ticker format."
        return f"{type(exception).__name__}: agent execution failed safely"

    async def request_json(
        self,
        url: str,
        params: dict[str, str],
        api_token: str,
    ) -> Any:
        """GET JSON with bounded retries and credential-safe failures."""

        timeout = httpx.Timeout(self.settings.http_timeout_seconds)
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "X-Finnhub-Token": api_token,
        }
        async with httpx.AsyncClient(
            timeout=timeout,
            headers=headers,
            transport=self.transport,
        ) as client:
            for attempt in range(MAX_HTTP_ATTEMPTS):
                try:
                    response = await client.get(url, params=params)
                except httpx.TimeoutException as exc:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError(
                        "Finnhub request timed out after retries."
                    ) from exc
                except httpx.NetworkError as exc:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError(
                        "Finnhub connection failed after retries."
                    ) from exc

                if response.status_code in {401, 403}:
                    raise AgentHttpError("Finnhub authentication failed.")
                if response.status_code == 429:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError("Finnhub rate limit persisted after retries.")
                if response.status_code >= 500:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError("Finnhub service failed after retries.")
                if response.status_code >= 400:
                    raise AgentHttpError(
                        f"Finnhub request failed with HTTP {response.status_code}."
                    )
                if not response.content:
                    raise AgentHttpError("Finnhub returned an empty response body.")
                try:
                    return response.json()
                except ValueError as exc:
                    raise AgentHttpError("Finnhub returned invalid JSON.") from exc

        raise AgentHttpError("Finnhub request failed.")

    @staticmethod
    async def _backoff(attempt: int) -> None:
        await sleep(0.01 * (2**attempt))
