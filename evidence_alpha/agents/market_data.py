from datetime import UTC, datetime
from typing import Any

from evidence_alpha.agents.base import AgentHttpError, BaseAgent
from evidence_alpha.fixtures.mock_data import MOCK_MARKET_DATA
from evidence_alpha.models import AgentResult, EvidenceItem

EVENT_PERCENT_THRESHOLD = 3.0
EVENT_VOLUME_RATIO_THRESHOLD = 1.5


class MarketDataAgent(BaseAgent):
    agent_name = "MarketDataAgent"
    source_name = "Mock Market Data"

    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        if not self.settings.mock_mode:
            self.source_name = "Finnhub Market Data"
            api_key = self.settings.market_data_api_key
            if api_key is None:
                warning = "MARKET_DATA_API_KEY is missing; MarketDataAgent is disabled."
                return self.disabled_result(started_at, started_ns, warning)
            return await self._run_live(
                ticker,
                context,
                started_at,
                started_ns,
                api_key.get_secret_value(),
            )

        del context
        self.source_name = "Mock Market Data"
        fixture = MOCK_MARKET_DATA.get(ticker)
        is_fallback = fixture is None
        fixture = fixture or self._fallback_fixture(ticker)
        previous_close = float(fixture["previous_close"])
        current_price = float(fixture["current_price"])
        volume = int(fixture["volume"])
        average_volume = int(fixture["average_volume"])
        percent_change = ((current_price - previous_close) / previous_close) * 100
        volume_ratio = volume / average_volume
        threshold_crossed = (
            abs(percent_change) >= EVENT_PERCENT_THRESHOLD
            or volume_ratio >= EVENT_VOLUME_RATIO_THRESHOLD
        )
        observed_at = fixture["observed_at"]
        data = {
            "ticker": ticker,
            "current_price": current_price,
            "previous_close": previous_close,
            "percentage_change": percent_change,
            "volume": volume,
            "average_volume": average_volume,
            "volume_ratio": volume_ratio,
            "observed_at": observed_at.isoformat(),
            "event_threshold_crossed": threshold_crossed,
            "is_mock": True,
        }
        direction = "rose" if percent_change >= 0 else "fell"
        evidence = EvidenceItem(
            evidence_id=f"mock-market-{ticker.lower()}",
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="mock_market_data",
            title=f"MOCK: {ticker} {direction} {abs(percent_change):.2f}%",
            url=f"https://mock.example.com/market/{ticker.lower()}",
            published_at=observed_at,
            retrieved_at=started_at,
            summary=(
                f"Mock observation: price {current_price:.2f}, previous close "
                f"{previous_close:.2f}, volume ratio {volume_ratio:.2f}."
            ),
            relevance_score=1.0,
        )
        warnings = (
            ["Unknown ticker; deterministic mock fallback used."] if is_fallback else []
        )
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status="degraded" if is_fallback else "healthy",
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data=data,
            evidence=[evidence],
            warnings=warnings,
        )

    @staticmethod
    def _fallback_fixture(ticker: str) -> dict[str, Any]:
        seed = sum(ord(character) for character in ticker)
        previous_close = float(50 + seed % 150)
        return {
            "current_price": previous_close + ((seed % 9) - 4) / 2,
            "previous_close": previous_close,
            "volume": 1_000_000 + (seed % 10) * 50_000,
            "average_volume": 1_200_000,
            "observed_at": MOCK_MARKET_DATA["NVDA"]["observed_at"],
        }

    async def _run_live(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
        api_key: str,
    ) -> AgentResult:
        base_url = self.settings.market_data_base_url or "https://finnhub.io/api/v1"
        payload = await self.request_json(
            f"{base_url.rstrip('/')}/quote",
            {"symbol": ticker},
            api_key,
        )
        if not isinstance(payload, dict) or not payload:
            raise AgentHttpError("Finnhub quote response had an unexpected shape.")
        current_price = self._positive_number(payload.get("c"))
        previous_close = self._positive_number(payload.get("pc"))
        high = self._optional_number(payload.get("h"))
        low = self._optional_number(payload.get("l"))
        open_price = self._optional_number(payload.get("o"))
        percent_change = ((current_price - previous_close) / previous_close) * 100
        threshold = float(
            context.get("event_percent_threshold", EVENT_PERCENT_THRESHOLD)
        )
        if threshold <= 0:
            raise ValueError("Event threshold must be positive")
        raw_timestamp = payload.get("t")
        observed_at = self._timestamp(raw_timestamp)
        warnings = ["Volume anomaly is unavailable from the Finnhub quote endpoint."]
        status = "healthy"
        if observed_at is None:
            status = "degraded"
            warnings.append(
                "Quote timestamp is absent; freshness and real-time status are unknown."
            )
        data = {
            "ticker": ticker,
            "current_price": current_price,
            "previous_close": previous_close,
            "high": high,
            "low": low,
            "open": open_price,
            "timestamp": observed_at.isoformat() if observed_at else None,
            "percentage_change": percent_change,
            "volume": None,
            "average_volume": None,
            "volume_ratio": None,
            "event_threshold": threshold,
            "event_threshold_crossed": abs(percent_change) >= threshold,
            "freshness": "timestamped" if observed_at else "unknown",
            "is_mock": False,
        }
        direction = "rose" if percent_change >= 0 else "fell"
        evidence = EvidenceItem(
            evidence_id=f"finnhub-quote-{ticker.lower()}-{raw_timestamp or 'unknown'}",
            ticker=ticker,
            agent_name=self.agent_name,
            source_name=self.source_name,
            source_type="market_quote",
            title=f"{ticker} {direction} {abs(percent_change):.2f}%",
            published_at=observed_at,
            retrieved_at=started_at,
            summary=(
                f"Finnhub quote price {current_price:.2f} versus previous close "
                f"{previous_close:.2f}."
            ),
            relevance_score=1.0,
        )
        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status=status,
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data=data,
            evidence=[evidence],
            warnings=warnings,
        )

    @staticmethod
    def _positive_number(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise AgentHttpError("Finnhub quote contained invalid price data.")
        return float(value)

    @staticmethod
    def _optional_number(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentHttpError("Finnhub quote contained invalid numeric data.")
        return float(value)

    @staticmethod
    def _timestamp(value: Any) -> datetime | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            return None
        return datetime.fromtimestamp(value, tz=UTC)
