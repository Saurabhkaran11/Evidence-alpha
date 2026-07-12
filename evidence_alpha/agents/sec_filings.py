import re
from asyncio import sleep
from datetime import UTC, date, datetime, time
from typing import Any, ClassVar

import httpx

from evidence_alpha.agents.base import AgentHttpError, BaseAgent
from evidence_alpha.fixtures.mock_data import MOCK_SEC_FILINGS
from evidence_alpha.models import AgentResult, EvidenceItem

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
ALLOWED_FORMS = {"8-K", "10-Q", "10-K", "4", "S-1", "13D", "13G"}
MAX_HTTP_ATTEMPTS = 3
CONTACT_PATTERN = re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")


class SecFilingAgent(BaseAgent):
    agent_name = "SecFilingAgent"
    source_name = "Mock SEC Filing Fixtures"
    _ticker_cik_cache: ClassVar[dict[str, str] | None] = None

    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        del context
        if not self.settings.mock_mode:
            self.source_name = "SEC EDGAR"
            user_agent = self.settings.sec_user_agent.strip()
            if not self._valid_user_agent(user_agent):
                warning = (
                    "SEC_USER_AGENT must identify the application and a real contact; "
                    "SecFilingAgent is disabled."
                )
                return self.disabled_result(started_at, started_ns, warning)
            return await self._run_live(ticker, user_agent, started_at, started_ns)

        self.source_name = "Mock SEC Filing Fixtures"
        fixtures = MOCK_SEC_FILINGS.get(ticker, [])
        evidence = [
            self._to_evidence(ticker, filing, started_at) for filing in fixtures
        ]
        status = "healthy" if fixtures else "degraded"
        warnings = (
            [] if fixtures else ["No mock SEC fixtures are available for this ticker."]
        )
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status=status,
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data={
                "ticker": ticker,
                "filings": [self._serialize_filing(filing) for filing in fixtures],
                "authority": "Mock fixtures; not live SEC primary evidence.",
                "is_current": False,
                "is_mock": True,
            },
            evidence=evidence,
            warnings=warnings,
        )

    async def _run_live(
        self,
        ticker: str,
        user_agent: str,
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        mapping = await self._ticker_mapping(user_agent)
        cik = mapping.get(ticker)
        if cik is None:
            return self._degraded_live_result(
                ticker,
                started_at,
                started_ns,
                f"No SEC ticker-to-CIK mapping was found for {ticker}.",
            )

        payload = await self._request_sec_json(
            SEC_SUBMISSIONS_URL.format(cik=cik), user_agent
        )
        filings = self._parse_filings(payload, cik)
        evidence = [
            self._live_evidence(ticker, filing, started_at) for filing in filings
        ]
        warnings: list[str] = []
        status = "healthy"
        if not filings:
            status = "degraded"
            warnings.append("No matching recent SEC filings were found.")
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status=status,
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data={
                "ticker": ticker,
                "cik": cik,
                "filings": filings,
                "authority": "SEC EDGAR live primary-source metadata.",
                "is_mock": False,
            },
            evidence=evidence,
            warnings=warnings,
        )

    @classmethod
    def clear_mapping_cache(cls) -> None:
        cls._ticker_cik_cache = None

    async def _ticker_mapping(self, user_agent: str) -> dict[str, str]:
        if type(self)._ticker_cik_cache is not None:
            return type(self)._ticker_cik_cache or {}
        payload = await self._request_sec_json(SEC_TICKERS_URL, user_agent)
        if not isinstance(payload, dict):
            raise AgentHttpError("SEC ticker mapping had an unexpected schema.")
        mapping: dict[str, str] = {}
        for entry in payload.values():
            if not isinstance(entry, dict):
                continue
            ticker = entry.get("ticker")
            cik = entry.get("cik_str")
            if isinstance(ticker, str):
                try:
                    mapping[ticker.strip().upper()] = self.normalize_cik(cik)
                except ValueError:
                    continue
        if not mapping:
            raise AgentHttpError("SEC ticker mapping contained no valid entries.")
        type(self)._ticker_cik_cache = mapping
        return mapping

    async def _request_sec_json(self, url: str, user_agent: str) -> Any:
        headers = {
            "User-Agent": user_agent,
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }
        timeout = httpx.Timeout(self.settings.http_timeout_seconds)
        async with httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
            transport=self.transport,
        ) as client:
            for attempt in range(MAX_HTTP_ATTEMPTS):
                try:
                    response = await client.get(url)
                except httpx.TimeoutException as exc:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError(
                        "SEC request timed out after retries."
                    ) from exc
                except httpx.NetworkError as exc:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    raise AgentHttpError(
                        "SEC connection failed after retries."
                    ) from exc
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt + 1 < MAX_HTTP_ATTEMPTS:
                        await self._backoff(attempt)
                        continue
                    message = (
                        "SEC rate limit persisted after retries."
                        if response.status_code == 429
                        else "SEC service failed after retries."
                    )
                    raise AgentHttpError(message)
                if response.status_code in {401, 403}:
                    raise AgentHttpError(
                        "SEC rejected the request identification or access."
                    )
                if response.status_code >= 400:
                    raise AgentHttpError(
                        f"SEC request failed with HTTP {response.status_code}."
                    )
                if not response.content:
                    raise AgentHttpError("SEC returned an empty response body.")
                try:
                    return response.json()
                except ValueError as exc:
                    raise AgentHttpError("SEC returned invalid JSON.") from exc
        raise AgentHttpError("SEC request failed.")

    @staticmethod
    async def _backoff(attempt: int) -> None:
        await sleep(0.01 * (2**attempt))

    @staticmethod
    def _valid_user_agent(value: str) -> bool:
        return (
            bool(value)
            and "contact@example.com" not in value.lower()
            and CONTACT_PATTERN.search(value) is not None
            and bool(value[: CONTACT_PATTERN.search(value).start()].strip())
        )

    @staticmethod
    def normalize_cik(value: Any) -> str:
        if isinstance(value, bool):
            raise ValueError("CIK must be numeric")
        text = str(value).strip()
        if not text.isdigit() or len(text) > 10:
            raise ValueError("CIK must contain at most ten digits")
        return text.zfill(10)

    @classmethod
    def _parse_filings(cls, payload: Any, cik: str) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            raise AgentHttpError("SEC submissions response had an unexpected schema.")
        filings = payload.get("filings")
        recent = filings.get("recent") if isinstance(filings, dict) else None
        required = (
            "form",
            "filingDate",
            "reportDate",
            "accessionNumber",
            "primaryDocument",
        )
        if not isinstance(recent, dict) or any(
            not isinstance(recent.get(field), list) for field in required
        ):
            raise AgentHttpError("SEC submissions response had an unexpected schema.")
        lengths = {len(recent[field]) for field in required}
        if len(lengths) != 1:
            raise AgentHttpError("SEC submissions columns had inconsistent lengths.")

        selected: list[dict[str, Any]] = []
        for values in zip(*(recent[field] for field in required), strict=True):
            form, filing_date, report_date, accession, primary_document = values
            if form not in ALLOWED_FORMS:
                continue
            if not all(
                isinstance(value, str) and value.strip()
                for value in (form, filing_date, accession, primary_document)
            ):
                continue
            try:
                date.fromisoformat(filing_date)
                if report_date:
                    date.fromisoformat(report_date)
            except (TypeError, ValueError):
                continue
            accession_compact = accession.replace("-", "")
            official_url = (
                f"{SEC_ARCHIVES_URL}/{int(cik)}/{accession_compact}/"
                f"{primary_document}"
            )
            selected.append(
                {
                    "form": form,
                    "filing_date": filing_date,
                    "report_date": report_date or None,
                    "accession_number": accession,
                    "primary_document": primary_document,
                    "url": official_url,
                }
            )
            if len(selected) == 10:
                break
        return selected

    def _degraded_live_result(
        self,
        ticker: str,
        started_at: datetime,
        started_ns: int,
        warning: str,
    ) -> AgentResult:
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status="degraded",
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data={
                "ticker": ticker,
                "filings": [],
                "authority": "SEC EDGAR live primary-source metadata.",
                "is_mock": False,
            },
            warnings=[warning],
        )

    def _live_evidence(
        self,
        ticker: str,
        filing: dict[str, Any],
        retrieved_at: datetime,
    ) -> EvidenceItem:
        filing_date = date.fromisoformat(filing["filing_date"])
        published_at = datetime.combine(filing_date, time.min, tzinfo=UTC)
        accession = filing["accession_number"]
        return EvidenceItem(
            evidence_id=f"sec-{accession.replace('-', '')}",
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="sec_primary_filing",
            title=f"{ticker} {filing['form']} filed {filing['filing_date']}",
            url=filing["url"],
            published_at=published_at,
            retrieved_at=retrieved_at,
            summary="",
            relevance_score=1.0,
        )

    def _to_evidence(
        self, ticker: str, filing: dict[str, Any], retrieved_at: datetime
    ) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=str(filing["filing_id"]),
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="mock_sec_filing",
            title=f"MOCK, NOT CURRENT: {ticker} {filing['form']} fixture",
            url=str(filing["url"]),
            published_at=filing["filed_at"],
            retrieved_at=retrieved_at,
            summary=str(filing["summary"]),
            relevance_score=0.9,
        )

    @staticmethod
    def _serialize_filing(filing: dict[str, Any]) -> dict[str, Any]:
        return {
            **filing,
            "filed_at": filing["filed_at"].isoformat(),
            "authority": "Mock fixture; not live SEC primary evidence.",
            "is_current": False,
            "is_mock": True,
        }
