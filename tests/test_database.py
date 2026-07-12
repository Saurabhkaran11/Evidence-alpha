import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from evidence_alpha.database import (
    initialize_schema,
    list_recent_agent_runs,
    list_recent_evidence,
    save_agent_result,
    save_evidence_items,
)
from evidence_alpha.models import AgentResult, EvidenceItem


def test_schema_initialization(tmp_path: Path) -> None:
    database_path = tmp_path / "nested" / "test.db"
    initialize_schema(database_path)
    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = ?", ("table",)
            )
        }
    assert {"agent_runs", "evidence", "research_reports"} <= tables


def test_save_and_retrieve_agent_run(tmp_path: Path) -> None:
    database_path = tmp_path / "test.db"
    initialize_schema(database_path)
    now = datetime.now(UTC)
    result = AgentResult(
        agent_name="MarketDataAgent",
        source_name="mock",
        status="healthy",
        started_at=now,
        completed_at=now,
        latency_ms=5,
        data={"price": 100.0},
    )
    save_agent_result(database_path, result)
    saved = list_recent_agent_runs(database_path)
    assert len(saved) == 1
    assert saved[0].data == {"price": 100.0}


def test_save_and_retrieve_evidence(tmp_path: Path) -> None:
    database_path = tmp_path / "test.db"
    initialize_schema(database_path)
    now = datetime.now(UTC)
    item = EvidenceItem(
        evidence_id="ev-1",
        ticker="NVDA",
        agent_name="FinancialNewsAgent",
        source_name="mock news",
        source_type="mock",
        title="Mock evidence",
        retrieved_at=now,
        relevance_score=0.8,
    )
    assert save_evidence_items(database_path, [item]) == 1
    saved = list_recent_evidence(database_path)
    assert saved == [item]
