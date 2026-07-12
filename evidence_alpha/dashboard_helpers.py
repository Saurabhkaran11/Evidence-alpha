import re
from typing import Any

from evidence_alpha.logging_config import redact
from evidence_alpha.models import AgentResult, EvidenceItem, ResearchBundle

MISSING = "—"
AUTHORIZATION_PATTERN = re.compile(r"(?i)authorization\s*[:=]\s*(?:bearer\s+)?[^\s,;]+")
STATUS_ICONS = {
    "healthy": "🟢 Healthy",
    "degraded": "🟡 Degraded",
    "stale": "🟠 Stale",
    "disabled": "⚪ Disabled",
    "failed": "🔴 Failed",
}
EMPTY_STATES = {
    "research": "No research has run yet. Select a ticker and choose Run Research.",
    "evidence": "No evidence was returned for this research run.",
    "news": "No recent news articles were returned.",
    "filings": "No recent SEC filings were returned.",
    "summary": "No market summary is available.",
    "driver": "No explanation can be verified from the supplied evidence.",
    "bull_case": "No evidence-supported bull case is available.",
    "bear_case": "No evidence-supported bear case is available.",
    "risks": "No additional risks were produced.",
    "insufficient": "The available evidence is insufficient to verify an explanation.",
    "history": "No stored research reports are available yet.",
}


def agent_results(bundle: ResearchBundle) -> list[AgentResult]:
    return [
        result
        for result in (
            bundle.market,
            bundle.news,
            bundle.sec,
            bundle.sentiment,
            bundle.reasoning,
        )
        if result is not None
    ]


def collected_evidence(bundle: ResearchBundle) -> list[EvidenceItem]:
    return [
        item
        for result in (bundle.market, bundle.news, bundle.sec)
        if result is not None
        for item in result.evidence
    ]


def format_overview(bundle: ResearchBundle) -> dict[str, str]:
    market_data = bundle.market.data if bundle.market else {}
    current_price = _number(market_data.get("current_price"), "${:,.2f}")
    percentage = _number(market_data.get("percentage_change"), "{:+.2f}%")
    evidence = collected_evidence(bundle)
    news_count = len(
        {item.evidence_id for item in evidence if "news" in item.source_type.lower()}
    )
    filing_count = len(
        {
            item.evidence_id
            for item in evidence
            if "filing" in item.source_type.lower() or "sec" in item.source_type.lower()
        }
    )
    confidence = bundle.reasoning.data.get("confidence") if bundle.reasoning else None
    return {
        "Ticker": bundle.ticker,
        "Current price": current_price,
        "Percentage change": percentage,
        "Unique news": str(news_count),
        "Recent filings": str(filing_count),
        "Final confidence": _number(confidence, "{:.0%}"),
        "Overall status": overall_status(bundle),
        "Generated": bundle.generated_at.isoformat(),
    }


def overall_status(bundle: ResearchBundle) -> str:
    statuses = {item.status for item in bundle.health}
    if "failed" in statuses:
        return "🔴 Attention"
    if statuses & {"disabled", "degraded", "stale"}:
        return "🟡 Degraded"
    if statuses == {"healthy"}:
        return "🟢 Healthy"
    return "⚪ Unavailable"


def format_evidence_rows(bundle: ResearchBundle) -> list[dict[str, Any]]:
    sentiments = _sentiment_map(bundle)
    rows: list[dict[str, Any]] = []
    for item in collected_evidence(bundle):
        is_mock = item.source_type.lower().startswith("mock") or item.title.startswith(
            "MOCK"
        )
        rows.append(
            {
                "Published": item.published_at.isoformat()
                if item.published_at
                else MISSING,
                "Source": item.source_name,
                "Mode": "MOCK" if is_mock else "LIVE",
                "Type": item.source_type,
                "Title": item.title,
                "Relevance": round(item.relevance_score, 3),
                "Sentiment": sentiments.get(item.evidence_id, MISSING),
                "Used": item.used_in_final_summary,
                "Rejection reason": item.rejection_reason or MISSING,
                "URL": item.url or None,
            }
        )
    return rows


def format_health_rows(bundle: ResearchBundle) -> list[dict[str, Any]]:
    sources = {
        result.agent_name: result.source_name for result in agent_results(bundle)
    }
    return [
        {
            "Agent": item.agent_name,
            "Source": sources.get(item.agent_name, MISSING),
            "Status": STATUS_ICONS.get(item.status, item.status.title()),
            "Quality score": item.quality_score,
            "Latency (ms)": item.latency_ms if item.latency_ms is not None else MISSING,
            "Evidence count": item.evidence_count,
            "Reason": item.reason,
            "Recommended action": item.recommended_action,
        }
        for item in bundle.health
    ]


def redact_safe_text(value: str) -> str:
    without_authorization = AUTHORIZATION_PATTERN.sub(
        "Authorization: [REDACTED]", value
    )
    return str(redact(without_authorization))


def empty_state(kind: str) -> str:
    return EMPTY_STATES.get(kind, "No data is available.")


def _number(value: Any, template: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return MISSING
    return template.format(float(value))


def _sentiment_map(bundle: ResearchBundle) -> dict[str, str]:
    raw = bundle.sentiment.data.get("sentiments", []) if bundle.sentiment else []
    if not isinstance(raw, list):
        return {}
    return {
        str(item["evidence_id"]): str(item["sentiment"])
        for item in raw
        if isinstance(item, dict)
        and isinstance(item.get("evidence_id"), str)
        and isinstance(item.get("sentiment"), str)
    }
