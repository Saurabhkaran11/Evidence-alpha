from collections.abc import Iterable
from datetime import UTC, datetime

from evidence_alpha.models import AgentHealth, AgentResult
from evidence_alpha.quality import score_agent_result


class HealthMonitor:
    """Build deterministic health snapshots from completed agent results."""

    @staticmethod
    def evaluate(
        results: Iterable[AgentResult],
        checked_at: datetime | None = None,
    ) -> list[AgentHealth]:
        timestamp = checked_at or datetime.now(UTC)
        return [score_agent_result(result, timestamp) for result in results]
