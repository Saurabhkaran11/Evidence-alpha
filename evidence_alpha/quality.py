from datetime import UTC, datetime, timedelta
from typing import Any

from evidence_alpha.models import AgentHealth, AgentResult


def count_records(result: AgentResult) -> int:
    """Count the primary records returned by an agent deterministically."""

    for key in ("articles", "filings", "sentiments"):
        value = result.data.get(key)
        if isinstance(value, list):
            return len(value)
    for key in ("article_count", "record_count"):
        value = result.data.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    if result.evidence:
        return len(result.evidence)
    return 1 if result.data else 0


def score_agent_result(
    result: AgentResult,
    checked_at: datetime | None = None,
) -> AgentHealth:
    """Calculate deterministic quality components for one agent run."""

    now = checked_at or datetime.now(UTC)
    records = count_records(result)
    evidence_count = len(result.evidence)
    warning_count = len(result.warnings)

    if result.status in {"disabled", "failed"}:
        reason = (
            "Agent was disabled by configuration."
            if result.status == "disabled"
            else "Agent execution failed."
        )
        action = (
            "Configure the required integration before retrying."
            if result.status == "disabled"
            else "Inspect the safe error and retry the agent."
        )
        return AgentHealth(
            agent_name=result.agent_name,
            status=result.status,
            checked_at=now,
            message=reason,
            latency_ms=result.latency_ms,
            records_returned=records,
            evidence_count=evidence_count,
            warning_count=warning_count,
            freshness="unknown",
            completeness=0.0,
            quality_score=0,
            reason=reason,
            recommended_action=action,
            score_components=_empty_components(),
        )

    completion_points = 30 if result.status == "healthy" else 20
    freshness, freshness_points = _freshness(result.completed_at, now)
    if result.status == "stale":
        freshness, freshness_points = "stale", 0
    completeness, completeness_points = _completeness(result.data, records)
    evidence_points = 15 if evidence_count > 0 or records > 0 else 0
    latency_points = _latency_points(result.latency_ms)
    components = {
        "successful_completion": completion_points,
        "freshness": freshness_points,
        "completeness": completeness_points,
        "usable_evidence": evidence_points,
        "acceptable_latency": latency_points,
    }
    score = sum(components.values())
    if result.status == "degraded":
        score = min(score, 69)
    elif result.status == "stale":
        score = min(score, 49)

    reason = (
        f"Score {score}: completion {completion_points}/30, freshness "
        f"{freshness_points}/25, completeness {completeness_points}/20, "
        f"evidence {evidence_points}/15, latency {latency_points}/10."
    )
    action = _recommended_action(result.status, score)
    return AgentHealth(
        agent_name=result.agent_name,
        status=result.status,
        checked_at=now,
        message=reason,
        latency_ms=result.latency_ms,
        records_returned=records,
        evidence_count=evidence_count,
        warning_count=warning_count,
        freshness=freshness,
        completeness=completeness,
        quality_score=score,
        reason=reason,
        recommended_action=action,
        score_components=components,
    )


def _empty_components() -> dict[str, int]:
    return {
        "successful_completion": 0,
        "freshness": 0,
        "completeness": 0,
        "usable_evidence": 0,
        "acceptable_latency": 0,
    }


def _freshness(completed_at: datetime, checked_at: datetime) -> tuple[str, int]:
    age = max(timedelta(0), checked_at - completed_at)
    if age <= timedelta(hours=1):
        return "fresh", 25
    if age <= timedelta(hours=24):
        return "aging", 15
    return "stale", 0


def _completeness(data: dict[str, Any], records: int) -> tuple[float, int]:
    if records > 0:
        return 1.0, 20
    if data:
        return 0.5, 10
    return 0.0, 0


def _latency_points(latency_ms: int) -> int:
    if latency_ms <= 1_000:
        return 10
    if latency_ms <= 5_000:
        return 5
    return 0


def _recommended_action(status: str, score: int) -> str:
    if status == "stale":
        return "Refresh the agent data before relying on it."
    if status == "degraded":
        return "Review warnings and missing fields before use."
    if score < 70:
        return "Review completeness and evidence availability."
    return "No action required."
