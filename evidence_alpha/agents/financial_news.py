import re
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

from evidence_alpha.agents.base import AgentHttpError, BaseAgent
from evidence_alpha.fixtures.mock_data import MOCK_NEWS
from evidence_alpha.models import AgentResult, EvidenceItem


class FinancialNewsAgent(BaseAgent):
    agent_name = "FinancialNewsAgent"
    source_name = "Mock Financial News"

    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        if not self.settings.mock_mode:
            self.source_name = "Finnhub Financial News"
            api_key = self.settings.news_api_key
            if api_key is None:
                warning = "NEWS_API_KEY is missing; FinancialNewsAgent is disabled."
                return self.disabled_result(started_at, started_ns, warning)
            return await self._run_live(
                ticker,
                context,
                started_at,
                started_ns,
                api_key.get_secret_value(),
            )

        del context
        self.source_name = "Mock Financial News"
        articles = self._deduplicate(MOCK_NEWS.get(ticker, []))
        evidence = [
            self._to_evidence(ticker, article, started_at) for article in articles
        ]
        warnings = []
        status = "healthy"
        if not articles:
            status = "degraded"
            warnings.append(
                "No deterministic mock articles are available for this ticker."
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
                "articles": [self._serialize_article(article) for article in articles],
                "article_count": len(articles),
                "is_mock": True,
            },
            evidence=evidence,
            warnings=warnings,
        )

    @staticmethod
    def _normalized_title(title: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", title.lower()))

    @classmethod
    def _deduplicate(cls, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for article in articles:
            normalized = cls._normalized_title(str(article["title"]))
            if normalized not in seen:
                seen.add(normalized)
                unique.append(article)
        return unique

    def _to_evidence(
        self, ticker: str, article: dict[str, Any], retrieved_at: datetime
    ) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=str(article["article_id"]),
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="mock_financial_news",
            title=f"MOCK: {article['title']}",
            url=str(article["url"]),
            published_at=article["published_at"],
            retrieved_at=retrieved_at,
            summary=str(article["summary"]),
            relevance_score=float(article["relevance_score"]),
        )

    @staticmethod
    def _serialize_article(article: dict[str, Any]) -> dict[str, Any]:
        return {
            **article,
            "published_at": article["published_at"].isoformat(),
            "is_mock": True,
        }

    async def _run_live(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
        api_key: str,
    ) -> AgentResult:
        window_start = started_at - timedelta(hours=self.settings.news_lookback_hours)
        base_url = self.settings.news_api_base_url or "https://finnhub.io/api/v1"
        payload = await self.request_json(
            f"{base_url.rstrip('/')}/company-news",
            {
                "symbol": ticker,
                "from": window_start.date().isoformat(),
                "to": started_at.date().isoformat(),
            },
            api_key,
        )
        if not isinstance(payload, list):
            raise AgentHttpError(
                "Finnhub company-news response had an unexpected shape."
            )

        company_name = str(context.get("company_name", "")).strip()
        normalized = [
            article
            for raw in payload
            if (article := self._normalize_live_article(raw, ticker, company_name))
            and window_start <= article["published_at"] <= started_at
        ]
        articles = self._deduplicate_live(normalized)
        articles.sort(key=lambda item: item["published_at"], reverse=True)
        articles = articles[:20]
        evidence = [
            self._live_evidence(ticker, article, started_at) for article in articles
        ]
        warnings: list[str] = []
        status = "healthy"
        if not articles:
            status = "degraded"
            warnings.append("No company news was found in the configured UTC lookback.")
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status=status,
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data={
                "ticker": ticker,
                "from": window_start.isoformat(),
                "to": started_at.isoformat(),
                "articles": [self._serialize_live_article(item) for item in articles],
                "article_count": len(articles),
                "is_mock": False,
            },
            evidence=evidence,
            warnings=warnings,
        )

    @classmethod
    def _normalize_live_article(
        cls,
        raw: Any,
        ticker: str,
        company_name: str,
    ) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        headline = raw.get("headline")
        published = raw.get("datetime")
        if not isinstance(headline, str) or not headline.strip():
            return None
        if isinstance(published, bool) or not isinstance(published, (int, float)):
            return None
        published_at = datetime.fromtimestamp(published, tz=UTC)
        url = raw.get("url") if isinstance(raw.get("url"), str) else None
        summary = raw.get("summary") if isinstance(raw.get("summary"), str) else ""
        source = raw.get("source") if isinstance(raw.get("source"), str) else ""
        identity = url or headline
        digest = sha256(f"{ticker}|{identity}".encode()).hexdigest()[:20]
        relevance = cls._live_relevance(ticker, company_name, headline, summary)
        return {
            "article_id": f"finnhub-news-{digest}",
            "title": headline.strip(),
            "source": source,
            "url": url,
            "published_at": published_at,
            "summary": summary,
            "relevance_score": relevance,
        }

    @classmethod
    def _deduplicate_live(cls, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: list[dict[str, Any]] = []
        titles: set[str] = set()
        urls: set[str] = set()
        for article in articles:
            title = cls._normalized_title(str(article["title"]))
            url = str(article["url"] or "").strip().lower()
            if title in titles or (url and url in urls):
                continue
            titles.add(title)
            if url:
                urls.add(url)
            unique.append(article)
        return unique

    @staticmethod
    def _live_relevance(
        ticker: str,
        company_name: str,
        headline: str,
        summary: str,
    ) -> float:
        combined = f"{headline} {summary}".lower()
        score = 0.1 if headline else 0.0
        score += 0.1 if summary else 0.0
        score += 0.5 if ticker.lower() in combined else 0.0
        if company_name and company_name.lower() in combined:
            score += 0.3
        return min(score, 1.0)

    def _live_evidence(
        self,
        ticker: str,
        article: dict[str, Any],
        retrieved_at: datetime,
    ) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=str(article["article_id"]),
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="financial_news",
            title=str(article["title"]),
            url=article["url"],
            published_at=article["published_at"],
            retrieved_at=retrieved_at,
            summary=str(article["summary"]),
            relevance_score=float(article["relevance_score"]),
        )

    @staticmethod
    def _serialize_live_article(article: dict[str, Any]) -> dict[str, Any]:
        return {**article, "published_at": article["published_at"].isoformat()}
