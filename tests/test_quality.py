from datetime import UTC, datetime, timedelta

import pytest

from evidence_alpha.models import AgentResult, EvidenceItem
from evidence_alpha.quality import score_agent_result


def agent_result(
    status: str,
    *,
    completed_at: datetime | None = None,
    latency_ms: int = 100,
    with_evidence: bool = True,
) -> AgentResult:
    now = completed_at or datetime.now(UTC)
    evidence = []
    if with_evidence:
        evidence = [
            EvidenceItem(
                evidence_id="ev-1",
                ticker="NVDA",
                agent_name="TestAgent",
                source_name="Test",
                source_type="financial_news",
                title="Test evidence",
                retrieved_at=now,
            )
        ]
    return AgentResult(
        agent_name="TestAgent",
        source_name="Test",
        status=status,
        started_at=now,
        completed_at=now,
        latency_ms=latency_ms,
        data={"articles": [{}]} if with_evidence else {},
        evidence=evidence,
    )


def test_healthy_agent_can_score_100() -> None:
    now = datetime.now(UTC)
    health = score_agent_result(agent_result("healthy", completed_at=now), now)
    assert health.quality_score == 100
    assert sum(health.score_components.values()) == 100
    assert health.completeness == 1.0


@pytest.mark.parametrize(
    ("status", "maximum"),
    [("degraded", 69), ("stale", 49)],
)
def test_quality_score_status_boundaries(status: str, maximum: int) -> None:
    now = datetime.now(UTC)
    health = score_agent_result(agent_result(status, completed_at=now), now)
    assert health.quality_score == maximum


def test_old_result_loses_freshness_points() -> None:
    now = datetime.now(UTC)
    old = now - timedelta(days=2)
    health = score_agent_result(agent_result("healthy", completed_at=old), now)
    assert health.freshness == "stale"
    assert health.score_components["freshness"] == 0


def test_high_latency_loses_latency_points() -> None:
    now = datetime.now(UTC)
    health = score_agent_result(agent_result("healthy", latency_ms=6_000), now)
    assert health.score_components["acceptable_latency"] == 0
