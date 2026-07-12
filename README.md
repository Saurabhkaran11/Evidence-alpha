# EvidenceAlpha

EvidenceAlpha is a local market-research dashboard. It is automated research, not financial advice, and it never places trades.

## Setup

macOS and Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

The exact normal startup command is:

```bash
streamlit run app.py
```

## Deterministic mock demo

Mock mode performs no provider network requests. Run the complete configured watchlist once with:

```bash
MOCK_MODE=true SENTIMENT_BACKEND=lexical python monitor.py --once
```

The Streamlit dashboard uses the same `MOCK_MODE=true` setting when launched normally.

## Live configuration

Set `MOCK_MODE=false` and configure the integrations you want to enable:

- `MARKET_DATA_API_KEY`: required for live Finnhub market quotes.
- `NEWS_API_KEY`: required for live Finnhub company news. It may contain the same Finnhub token as the market-data key, but ownership remains separate.
- `SEC_USER_AGENT`: required for live SEC EDGAR metadata and must contain an application name and real contact email.
- `OPENAI_API_KEY` and `OPENAI_MODEL`: both required for OpenAI reasoning. If either is missing, local deterministic reasoning is used.

Optional configuration:

- `MARKET_DATA_BASE_URL` and `NEWS_API_BASE_URL`: provider base-URL overrides.
- `SENTIMENT_BACKEND=huggingface`: enables optional local model sentiment.
- `HUGGINGFACE_MODEL_ID`: model identifier; defaults to `ProsusAI/finbert`.
- `HUGGINGFACE_TOKEN`: needed only for a remote or gated Hugging Face model.
- `DATABASE_PATH`, `DEFAULT_WATCHLIST`, `NEWS_LOOKBACK_HOURS`, `MINIMUM_CONFIDENCE`, and `HTTP_TIMEOUT_SECONDS`: local runtime controls documented in `.env.example`.

Missing provider credentials disable only their related integration. No key values are shown in the dashboard or stored in SQLite.

## Optional Hugging Face sentiment

The default lexical backend needs no model download. For Hugging Face mode, install a compatible PyTorch build for your platform separately:

```bash
pip install torch
```

Then set:

```dotenv
SENTIMENT_BACKEND=huggingface
HUGGINGFACE_MODEL_ID=ProsusAI/finbert
```

If PyTorch, Transformers, or the selected model is unavailable, sentiment degrades safely to the lexical backend.

## Local monitoring

Run one sequential cycle for every ticker in `DEFAULT_WATCHLIST`:

```bash
python monitor.py --once
```

Repeat at a controlled interval of at least five minutes:

```bash
python monitor.py --interval-minutes 15
```

The monitor persists through the normal orchestrator, prints only concise redacted summaries, and continues after individual ticker failures. Stop interval mode with `Ctrl+C`. Notifications are not implemented.

## Validation

Run the complete validation sequence from the repository root:

```bash
python -m compileall .
ruff check .
pytest -q
```
