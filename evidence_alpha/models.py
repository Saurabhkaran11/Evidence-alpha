from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AgentStatus = Literal["healthy", "degraded", "failed", "disabled", "stale"]


class UtcModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="after")
    @classmethod
    def require_aware_datetimes(cls, value: Any) -> Any:
        if isinstance(value, datetime) and value.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return value


class EvidenceItem(UtcModel):
    evidence_id: str
    ticker: str
    agent_name: str
    source_name: str
    source_type: str
    title: str
    url: str | None = None
    published_at: datetime | None = None
    retrieved_at: datetime
    summary: str = ""
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    used_in_final_summary: bool = False
    rejection_reason: str | None = None


class AgentResult(UtcModel):
    agent_name: str
    source_name: str
    status: AgentStatus
    started_at: datetime
    completed_at: datetime
    latency_ms: int = Field(ge=0)
    data: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class MarketSnapshot(UtcModel):
    ticker: str
    observed_at: datetime
    price: float | None = None
    currency: str | None = None
    absolute_change: float | None = None
    percent_change: float | None = None
    volume: int | None = Field(default=None, ge=0)


class ResearchReport(UtcModel):
    report_id: str
    ticker: str
    generated_at: datetime
    summary: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentHealth(UtcModel):
    agent_name: str
    status: AgentStatus
    checked_at: datetime
    message: str = ""
    latency_ms: int | None = Field(default=None, ge=0)
    records_returned: int = Field(default=0, ge=0)
    evidence_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    freshness: str = "unknown"
    completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_score: int = Field(default=0, ge=0, le=100)
    reason: str = ""
    recommended_action: str = ""
    score_components: dict[str, int] = Field(default_factory=dict)


class ResearchBundle(UtcModel):
    ticker: str
    generated_at: datetime
    market: AgentResult | None = None
    news: AgentResult | None = None
    sec: AgentResult | None = None
    sentiment: AgentResult | None = None
    reasoning: AgentResult | None = None
    health: list[AgentHealth] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
