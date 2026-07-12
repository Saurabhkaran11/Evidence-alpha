import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from evidence_alpha.models import AgentHealth, AgentResult, EvidenceItem, ResearchReport

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name TEXT NOT NULL,
    source_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    published_at TEXT,
    retrieved_at TEXT NOT NULL,
    summary TEXT NOT NULL,
    relevance_score REAL NOT NULL,
    used_in_final_summary INTEGER NOT NULL,
    rejection_reason TEXT
);
CREATE TABLE IF NOT EXISTS research_reports (
    report_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    summary TEXT NOT NULL,
    confidence REAL NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_health (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name TEXT NOT NULL,
    status TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    message TEXT NOT NULL,
    latency_ms INTEGER,
    records_returned INTEGER NOT NULL,
    evidence_count INTEGER NOT NULL,
    warning_count INTEGER NOT NULL,
    freshness TEXT NOT NULL,
    completeness REAL NOT NULL,
    quality_score INTEGER NOT NULL,
    reason TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    score_components_json TEXT NOT NULL
);
"""


def connect(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def transaction(database_path: str | Path) -> Iterator[sqlite3.Connection]:
    connection = connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_schema(database_path: str | Path) -> None:
    with transaction(database_path) as connection:
        connection.executescript(SCHEMA)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def save_agent_result(database_path: str | Path, result: AgentResult) -> int:
    query = """
        INSERT INTO agent_runs (
            agent_name, source_name, status, started_at, completed_at,
            latency_ms, data_json, warnings_json, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    values = (
        result.agent_name,
        result.source_name,
        result.status,
        result.started_at.isoformat(),
        result.completed_at.isoformat(),
        result.latency_ms,
        _json(result.data),
        _json(result.warnings),
        result.error,
    )
    with transaction(database_path) as connection:
        cursor = connection.execute(query, values)
        return int(cursor.lastrowid)


def save_evidence_items(
    database_path: str | Path, items: Sequence[EvidenceItem]
) -> int:
    query = """
        INSERT OR REPLACE INTO evidence (
            evidence_id, ticker, agent_name, source_name, source_type, title,
            url, published_at, retrieved_at, summary, relevance_score,
            used_in_final_summary, rejection_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    values = [
        (
            item.evidence_id,
            item.ticker,
            item.agent_name,
            item.source_name,
            item.source_type,
            item.title,
            item.url,
            item.published_at.isoformat() if item.published_at else None,
            item.retrieved_at.isoformat(),
            item.summary,
            item.relevance_score,
            int(item.used_in_final_summary),
            item.rejection_reason,
        )
        for item in items
    ]
    with transaction(database_path) as connection:
        connection.executemany(query, values)
    return len(values)


def save_research_report(database_path: str | Path, report: ResearchReport) -> None:
    query = """
        INSERT OR REPLACE INTO research_reports (
            report_id, ticker, generated_at, summary, confidence,
            evidence_ids_json, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    values = (
        report.report_id,
        report.ticker,
        report.generated_at.isoformat(),
        report.summary,
        report.confidence,
        _json(report.evidence_ids),
        _json(report.metadata),
    )
    with transaction(database_path) as connection:
        connection.execute(query, values)


def save_agent_health(
    database_path: str | Path, health_items: Sequence[AgentHealth]
) -> int:
    query = """
        INSERT INTO agent_health (
            agent_name, status, checked_at, message, latency_ms,
            records_returned, evidence_count, warning_count, freshness,
            completeness, quality_score, reason, recommended_action,
            score_components_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    values = [
        (
            item.agent_name,
            item.status,
            item.checked_at.isoformat(),
            item.message,
            item.latency_ms,
            item.records_returned,
            item.evidence_count,
            item.warning_count,
            item.freshness,
            item.completeness,
            item.quality_score,
            item.reason,
            item.recommended_action,
            _json(item.score_components),
        )
        for item in health_items
    ]
    with transaction(database_path) as connection:
        connection.executemany(query, values)
    return len(values)


def list_recent_agent_runs(
    database_path: str | Path, limit: int = 20
) -> list[AgentResult]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = "SELECT * FROM agent_runs ORDER BY completed_at DESC, id DESC LIMIT ?"
    with transaction(database_path) as connection:
        rows = connection.execute(query, (limit,)).fetchall()
    return [
        AgentResult(
            agent_name=row["agent_name"],
            source_name=row["source_name"],
            status=row["status"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            latency_ms=row["latency_ms"],
            data=json.loads(row["data_json"]),
            warnings=json.loads(row["warnings_json"]),
            error=row["error"],
        )
        for row in rows
    ]


def list_recent_evidence(
    database_path: str | Path, limit: int = 20
) -> list[EvidenceItem]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = "SELECT * FROM evidence ORDER BY retrieved_at DESC LIMIT ?"
    with transaction(database_path) as connection:
        rows = connection.execute(query, (limit,)).fetchall()
    return [
        EvidenceItem(
            evidence_id=row["evidence_id"],
            ticker=row["ticker"],
            agent_name=row["agent_name"],
            source_name=row["source_name"],
            source_type=row["source_type"],
            title=row["title"],
            url=row["url"],
            published_at=row["published_at"],
            retrieved_at=row["retrieved_at"],
            summary=row["summary"],
            relevance_score=row["relevance_score"],
            used_in_final_summary=bool(row["used_in_final_summary"]),
            rejection_reason=row["rejection_reason"],
        )
        for row in rows
    ]


def list_recent_evidence_for_ticker(
    database_path: str | Path, ticker: str, limit: int = 20
) -> list[EvidenceItem]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = """
        SELECT * FROM evidence
        WHERE ticker = ?
        ORDER BY retrieved_at DESC
        LIMIT ?
    """
    with transaction(database_path) as connection:
        rows = connection.execute(query, (ticker.upper(), limit)).fetchall()
    return [_evidence_from_row(row) for row in rows]


def list_recent_research_reports(
    database_path: str | Path, limit: int = 20
) -> list[ResearchReport]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = "SELECT * FROM research_reports ORDER BY generated_at DESC LIMIT ?"
    with transaction(database_path) as connection:
        rows = connection.execute(query, (limit,)).fetchall()
    return [
        ResearchReport(
            report_id=row["report_id"],
            ticker=row["ticker"],
            generated_at=row["generated_at"],
            summary=row["summary"],
            confidence=row["confidence"],
            evidence_ids=json.loads(row["evidence_ids_json"]),
            metadata=json.loads(row["metadata_json"]),
        )
        for row in rows
    ]


def latest_research_report_for_ticker(
    database_path: str | Path, ticker: str
) -> ResearchReport | None:
    query = """
        SELECT * FROM research_reports
        WHERE ticker = ?
        ORDER BY generated_at DESC
        LIMIT 1
    """
    with transaction(database_path) as connection:
        row = connection.execute(query, (ticker.upper(),)).fetchone()
    return _research_report_from_row(row) if row else None


def list_available_report_tickers(database_path: str | Path) -> list[str]:
    query = "SELECT DISTINCT ticker FROM research_reports ORDER BY ticker"
    with transaction(database_path) as connection:
        rows = connection.execute(query).fetchall()
    return [str(row["ticker"]) for row in rows]


def list_recent_agent_health(
    database_path: str | Path, limit: int = 20
) -> list[AgentHealth]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = "SELECT * FROM agent_health ORDER BY checked_at DESC, id DESC LIMIT ?"
    with transaction(database_path) as connection:
        rows = connection.execute(query, (limit,)).fetchall()
    return [
        AgentHealth(
            agent_name=row["agent_name"],
            status=row["status"],
            checked_at=row["checked_at"],
            message=row["message"],
            latency_ms=row["latency_ms"],
            records_returned=row["records_returned"],
            evidence_count=row["evidence_count"],
            warning_count=row["warning_count"],
            freshness=row["freshness"],
            completeness=row["completeness"],
            quality_score=row["quality_score"],
            reason=row["reason"],
            recommended_action=row["recommended_action"],
            score_components=json.loads(row["score_components_json"]),
        )
        for row in rows
    ]


def _evidence_from_row(row: sqlite3.Row) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=row["evidence_id"],
        ticker=row["ticker"],
        agent_name=row["agent_name"],
        source_name=row["source_name"],
        source_type=row["source_type"],
        title=row["title"],
        url=row["url"],
        published_at=row["published_at"],
        retrieved_at=row["retrieved_at"],
        summary=row["summary"],
        relevance_score=row["relevance_score"],
        used_in_final_summary=bool(row["used_in_final_summary"]),
        rejection_reason=row["rejection_reason"],
    )


def _research_report_from_row(row: sqlite3.Row) -> ResearchReport:
    return ResearchReport(
        report_id=row["report_id"],
        ticker=row["ticker"],
        generated_at=row["generated_at"],
        summary=row["summary"],
        confidence=row["confidence"],
        evidence_ids=json.loads(row["evidence_ids_json"]),
        metadata=json.loads(row["metadata_json"]),
    )
