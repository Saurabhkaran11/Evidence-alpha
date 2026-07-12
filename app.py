import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import streamlit as st

from evidence_alpha.agents.base import BaseAgent
from evidence_alpha.config import Settings, get_settings
from evidence_alpha.dashboard_helpers import (
    agent_results,
    empty_state,
    format_evidence_rows,
    format_health_rows,
    format_overview,
    redact_safe_text,
)
from evidence_alpha.database import initialize_schema, list_recent_research_reports
from evidence_alpha.models import ResearchBundle, ResearchReport
from evidence_alpha.orchestrator import run_research

T = TypeVar("T")
DISCLAIMER = (
    "Automated market research for informational and educational use. "
    "Not personalized investment advice."
)


@st.cache_resource
def cached_settings() -> Settings:
    return get_settings()


@st.cache_data(ttl=30)
def load_history(database_path: str) -> list[ResearchReport]:
    initialize_schema(database_path)
    return list_recent_research_reports(database_path, limit=25)


def execute_async(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run async research safely whether or not this thread owns an event loop."""

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    if not loop.is_running():
        return loop.run_until_complete(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def sidebar(settings: Settings) -> None:
    st.sidebar.header("Research controls")
    watchlist = settings.default_watchlist or ["NVDA"]
    selected = st.sidebar.selectbox("Ticker", watchlist)
    manual = st.sidebar.text_input("Manual ticker", placeholder="e.g. BRK.B")
    ticker = manual.strip() or selected

    mode = "Mock mode" if settings.mock_mode else "Live mode"
    st.sidebar.info(mode)
    st.sidebar.subheader("Source configuration")
    for label, status in source_configuration(settings):
        st.sidebar.write(f"{label}: {status}")

    if st.sidebar.button("Run Research", type="primary", use_container_width=True):
        try:
            normalized = BaseAgent.normalize_ticker(ticker)
        except ValueError:
            st.sidebar.error(
                "Enter a valid ticker using letters, numbers, dots, or hyphens."
            )
        else:
            try:
                with st.spinner(f"Researching {normalized}…"):
                    bundle = execute_async(run_research(normalized))
                st.session_state["research_bundle"] = bundle
                st.session_state.pop("research_error", None)
                load_history.clear()
            except Exception:
                st.session_state["research_error"] = (
                    "Research could not be completed safely. Review configuration "
                    "and diagnostics, then try again."
                )

    if st.sidebar.button("Refresh history", use_container_width=True):
        load_history.clear()


def source_configuration(settings: Settings) -> list[tuple[str, str]]:
    sec_identity = settings.sec_user_agent.strip().lower()
    sec_ready = bool(sec_identity) and "contact@example.com" not in sec_identity
    openai_ready = bool(settings.openai_api_key and settings.openai_model)
    hugging_face = (
        "Requested; loads locally on demand"
        if settings.sentiment_backend == "huggingface"
        else "Optional; lexical backend active"
    )
    return [
        ("Market data", "Configured" if settings.market_data_api_key else "Missing"),
        ("News", "Configured" if settings.news_api_key else "Missing"),
        ("SEC identity", "Configured" if sec_ready else "Placeholder or missing"),
        ("OpenAI", "Configured" if openai_ready else "Local fallback mode"),
        ("Hugging Face", hugging_face),
    ]


def render_overview(bundle: ResearchBundle) -> None:
    st.subheader("Overview")
    values = format_overview(bundle)
    labels = [
        "Ticker",
        "Current price",
        "Percentage change",
        "Unique news",
        "Recent filings",
        "Final confidence",
        "Overall status",
        "Generated",
    ]
    columns = st.columns(4)
    for index, label in enumerate(labels):
        columns[index % 4].metric(label, values[label])


def render_market_brief(bundle: ResearchBundle) -> None:
    st.subheader("Market Brief")
    reasoning = bundle.reasoning.data if bundle.reasoning else {}
    st.write(reasoning.get("market_summary") or empty_state("summary"))
    st.markdown("**Likely driver**")
    st.write(reasoning.get("likely_market_driver") or empty_state("driver"))
    bull, bear = st.columns(2)
    bull.markdown("**Bull case**")
    bull.write(reasoning.get("bull_case") or empty_state("bull_case"))
    bear.markdown("**Bear case**")
    bear.write(reasoning.get("bear_case") or empty_state("bear_case"))
    st.markdown("**Risks**")
    risks = reasoning.get("risks")
    if isinstance(risks, list) and risks:
        for risk in risks:
            st.write(f"- {redact_safe_text(str(risk))}")
    else:
        st.caption(empty_state("risks"))
    if reasoning.get("insufficient_evidence"):
        st.warning(empty_state("insufficient"))
    missing = reasoning.get("missing_sources")
    if isinstance(missing, list) and missing:
        st.caption(f"Missing sources: {', '.join(str(item) for item in missing)}")
    st.info(reasoning.get("disclaimer") or DISCLAIMER)


def render_evidence(bundle: ResearchBundle) -> None:
    st.subheader("Evidence")
    rows = format_evidence_rows(bundle)
    if not rows:
        st.info(empty_state("evidence"))
        return
    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        column_config={"URL": st.column_config.LinkColumn("URL")},
    )
    if bundle.news and not bundle.news.evidence:
        st.caption(empty_state("news"))
    if bundle.sec and not bundle.sec.evidence:
        st.caption(empty_state("filings"))


def render_health(bundle: ResearchBundle) -> None:
    st.subheader("Agent Health")
    rows = format_health_rows(bundle)
    st.dataframe(rows, use_container_width=True, hide_index=True)
    disabled = [row["Agent"] for row in rows if "Disabled" in row["Status"]]
    if disabled:
        st.caption(f"Disabled by configuration: {', '.join(disabled)}")


def render_history(settings: Settings) -> None:
    st.subheader("History")
    try:
        reports = load_history(str(Path(settings.database_path)))
    except Exception:
        st.warning("Stored history is temporarily unavailable.")
        return
    if not reports:
        st.info(empty_state("history"))
        return
    labels = {
        f"{report.ticker} · {report.generated_at.isoformat()}": report
        for report in reports
    }
    selected = st.selectbox("Stored report", list(labels))
    report = labels[selected]
    st.write(report.summary)
    st.caption(
        f"Confidence: {report.confidence:.0%} · "
        f"Generated: {report.generated_at.isoformat()}"
    )
    st.write("Supporting evidence IDs:", report.evidence_ids or "None stored")
    st.caption(
        "Historical storage contains the report fields shown here; it does not "
        "reconstruct the complete original runtime bundle."
    )


def render_diagnostics(bundle: ResearchBundle | None, settings: Settings) -> None:
    with st.expander("Diagnostics", expanded=False):
        st.write("Application mode:", "mock" if settings.mock_mode else "live")
        st.write("Database path:", str(settings.database_path))
        missing = [
            label
            for label, status in source_configuration(settings)
            if status in {"Missing", "Placeholder or missing", "Local fallback mode"}
        ]
        st.write("Missing configuration:", ", ".join(missing) if missing else "None")
        if bundle is None:
            st.caption("No agent diagnostics are available until research runs.")
            return
        warnings = [*bundle.warnings]
        errors: list[str] = []
        for result in agent_results(bundle):
            warnings.extend(result.warnings)
            if result.error:
                errors.append(f"{result.agent_name}: {result.error}")
        st.write("Warnings:")
        st.write([redact_safe_text(item) for item in warnings] or ["None"])
        st.write("Agent errors:")
        st.write([redact_safe_text(item) for item in errors] or ["None"])


def main() -> None:
    st.set_page_config(page_title="EvidenceAlpha", layout="wide")
    settings = cached_settings()
    st.title("EvidenceAlpha")
    st.warning(DISCLAIMER)
    sidebar(settings)

    error = st.session_state.get("research_error")
    if error:
        st.error(error)
    bundle = st.session_state.get("research_bundle")
    if not isinstance(bundle, ResearchBundle):
        st.info(empty_state("research"))
        render_history(settings)
        render_diagnostics(None, settings)
        return

    render_overview(bundle)
    render_market_brief(bundle)
    render_evidence(bundle)
    render_health(bundle)
    render_history(settings)
    render_diagnostics(bundle, settings)


if __name__ == "__main__":
    main()
