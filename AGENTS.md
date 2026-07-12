# EvidenceAlpha Engineering Rules

## Product objective

EvidenceAlpha is a local market-research dashboard. A user selects a stock ticker, and the system retrieves market data, recent financial news, and recent SEC filings. It analyzes the evidence, explains possible reasons for market movement, and shows which agents succeeded or failed.

This is automated research, not financial advice. It must not place trades.

## Fixed technology choices

Use only Python 3.11+, Streamlit, SQLite through Python's built-in `sqlite3`, Pydantic v2, `httpx`, the OpenAI Python SDK, Hugging Face Transformers only if practical, `pytest`, and `ruff`.

Do not introduce FastAPI, PostgreSQL, Redis, Celery, Docker during initial development, AWS services, React, LangChain, LangGraph, Kubernetes, browser automation, or real-money or paper-trade execution.

The MVP should run with `streamlit run app.py`.

## Development rules

1. Inspect the repository before editing.
2. Make the smallest change required.
3. Do not rewrite unrelated working files.
4. Do not change public interfaces unless requested.
5. Use typed Python.
6. Keep functions small and understandable.
7. Use explicit error handling around external APIs.
8. Never log secrets or API-key values.
9. Never commit a `.env` file.
10. Never fabricate market data, news, URLs, filings, or model results.
11. Clearly mark mock data as mock data.
12. Missing API keys must disable only the related agent.
13. One agent failure must not crash the complete research run.
14. Every agent must return a standardized `AgentResult`.
15. Prefer deterministic calculations over LLM calculations.
16. Use UTC-aware timestamps.
17. Avoid unnecessary dependencies.
18. Add or update tests for every meaningful behavior.
19. Run validation before declaring a task complete.
20. Stop after the requested task passes. Do not continue into later phases.

## Standard validation

Run `python -m compileall .`, `ruff check .`, and `pytest -q` after every change. Fix root causes and rerun the complete sequence. Do not suppress tests or lint rules.

## Required agent result contract

All external-source agents return `AgentResult`, containing the agent and source names, status (`healthy`, `degraded`, `failed`, `disabled`, or `stale`), UTC-aware start and completion timestamps, non-negative latency, data, evidence, warnings, and an optional error. Evidence uses `EvidenceItem`, with source metadata, UTC-aware retrieval time, relevance from 0 to 1, selection state, and optional rejection reason.

## API-key ownership

- `MARKET_DATA_API_KEY` and optional `MARKET_DATA_BASE_URL`: MarketDataAgent only.
- `NEWS_API_KEY` and optional `NEWS_API_BASE_URL`: FinancialNewsAgent only.
- `OPENAI_API_KEY`: MarketReasoningAgent only.
- `HUGGINGFACE_TOKEN`: SentimentAgent only when needed.
- `SEC_USER_AGENT`: SEC request identification; not a secret.
- `MOCK_MODE`: deterministic local demonstration mode.
- `DATABASE_PATH`: SQLite path.
- `DEFAULT_WATCHLIST`: comma-separated default tickers.
- `NEWS_LOOKBACK_HOURS`: news inspection window.
- `MINIMUM_CONFIDENCE`: high-confidence explanation threshold.
- `HTTP_TIMEOUT_SECONDS`: HTTP timeout.

## Secret handling

Load configuration from environment variables and optionally `.env`. Keep `.env` ignored and provide a credential-free `.env.example`. Never display, log, return in exception messages, or store secrets. Redact authorization headers from logs.

## Agent boundaries

Later phases may create MarketDataAgent, FinancialNewsAgent, SecFilingAgent, SentimentAgent, MarketReasoningAgent, and HealthMonitor. Each has one responsibility. External-source agents do not call each other; the orchestrator coordinates them.

## Mock mode

Mock mode returns stable, clearly labeled fixture data through live schemas and performs no network calls. In live mode, a missing integration key disables only that integration with a clear warning and no uncaught exception.

## Completion format

Report only files changed, validation commands, test result summary, and directly related limitations.
