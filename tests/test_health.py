from datetime import UTC, datetime

from evidence_alpha.health import HealthMonitor
from evidence_alpha.models import AgentResult


def result(status: str) -> AgentResult:
    now = datetime.now(UTC)
    return AgentResult(
        agent_name=f"{status.title()}Agent",
        source_name="Test",
        status=status,
        started_at=now,
        completed_at=now,
        latency_ms=10,
        warnings=["configuration warning"] if status == "disabled" else [],
    )


def test_disabled_and_failed_are_distinguished() -> None:
    checked_at = datetime.now(UTC)
    disabled, failed = HealthMonitor.evaluate(
        [result("disabled"), result("failed")], checked_at
    )
    assert disabled.quality_score == failed.quality_score == 0
    assert "disabled" in disabled.reason.lower()
    assert "failed" in failed.reason.lower()
    assert "crash" not in disabled.reason.lower()
    assert disabled.recommended_action != failed.recommended_action


def test_health_contains_required_metrics_and_explanation() -> None:
    health = HealthMonitor.evaluate([result("healthy")])[0]
    assert health.records_returned == 0
    assert health.evidence_count == 0
    assert health.warning_count == 0
    assert health.freshness == "fresh"
    assert 0 <= health.completeness <= 1
    assert 0 <= health.quality_score <= 100
    assert "completion" in health.reason
    assert health.recommended_action
