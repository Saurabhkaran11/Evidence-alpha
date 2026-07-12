# EvidenceAlpha 📊

EvidenceAlpha is a local market-research dashboard that retrieves real-time market data, company news, and SEC filings for a given stock ticker. It analyzes the acquired evidence to explain recent market movements and presents a unified report, tracking the health and performance of each individual agent.

> [!NOTE]
> This is automated market research for informational and educational use. It is **not** personalized investment advice and does **not** place any trades.

---

## 🎬 Video Simulation

See EvidenceAlpha in action. The recording below demonstrates running a research run on `NVDA` ticker in live mode:

![EvidenceAlpha Simulation](docs/simulation.webp)

---

## 🏗️ System Architecture

EvidenceAlpha uses an **agent-based architecture** coordinated by a central orchestrator. Each agent runs independently, preserving individual failure boundaries (i.e., if one integration fails, the rest of the research continues).

```mermaid
graph TD
    %% App Entry & Orchestration
    UI["app.py Streamlit UI"] -->|Triggers Async Run| Orch["orchestrator.py ResearchOrchestrator"]
    
    %% Storage
    Orch -->|Persists Run & Reports| DB[("database.py SQLite DB")]
    
    %% Phase 1: Parallel Data Acquisition
    subgraph DataAcquisition ["Data Acquisition (Parallel)"]
        Orch --> MD["MarketDataAgent"]
        Orch --> FN["FinancialNewsAgent"]
        Orch --> SEC["SecFilingAgent"]
    end
    
    %% External Data Providers
    MD -->|Finnhub API / Mock| MarketData[("Finnhub Quotes")]
    FN -->|Finnhub API / Mock| NewsData[("Finnhub News")]
    SEC -->|SEC EDGAR API / Mock| SecData[("SEC EDGAR")]
    
    %% Phase 2: Processing & Reasoning
    subgraph AnalysisInsight ["Analysis & Insight Generation"]
        Orch -->|Analyzes News Content| SA["SentimentAgent"]
        Orch -->|Synthesizes All Evidence| RA["MarketReasoningAgent"]
    end
    
    %% Analysis Backends
    SA -->|ProsusAI/FinBERT or Lexical| Sentiment[("Sentiment Engine")]
    RA -->|OpenAI GPT-5 or Local Mock| LLM[("OpenAI Reasoning")]
```


### Architectural Flow:
1. **Trigger**: The user selects or inputs a ticker and clicks **Run Research** in the Streamlit UI.
2. **Parallel Acquisition**: The `ResearchOrchestrator` schedules the `MarketDataAgent`, `FinancialNewsAgent`, and `SecFilingAgent` concurrently using `asyncio.gather`.
3. **Sentiment Analysis**: The orchestrator pipes the collected news to the `SentimentAgent` to compute a market sentiment score.
4. **Reasoning Synthesis**: All evidence and sentiment metrics are sent to the `MarketReasoningAgent` (utilizing OpenAI GPT models or local deterministic fallbacks) to generate a movement explanation and confidence metric.
5. **Persistence**: The results, individual evidence items, overall health, and reasoning reports are persisted into the SQLite database.
6. **UI Render**: The UI displays the research report, agent health metrics, and historic data.

---

## 🌟 Key Features

* **Resilient Parallel Pipeline**: Data agents run asynchronously; failures in one source (e.g. missing API keys) are isolated and do not crash the run.
* **Unified Evidence Contracts**: All agents output a standard `AgentResult` enclosing `EvidenceItem` logs.
* **Sentiment Modeling**: Classifies company news sentiment dynamically (using a lightweight lexical analyzer or a Hugging Face FinBERT pipeline).
* **LLM-Powered Reasoning**: Synthesizes market quotes, news sentiment, and SEC filings to produce movement explanations.
* **SQLite Audit Trail**: Logs every research cycle, agent latency, and retrieved evidence item locally.

---

## ⚙️ Setup

### macOS and Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

### Windows PowerShell:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

The Streamlit dashboard will launch on `http://localhost:8501` (or next available port).

---

## 🧪 Deterministic Mock Demo

If you want to run the application without external API keys, set `MOCK_MODE=true` in your `.env`. You can also trigger a mock-run of the entire watchlist via the monitor script:

```bash
MOCK_MODE=true SENTIMENT_BACKEND=lexical python monitor.py --once
```

---

## 🔌 Live Configuration

To use live services, set `MOCK_MODE=false` in `.env` and fill in the following parameters:

* `MARKET_DATA_API_KEY`: Finnhub API token for quotes.
* `NEWS_API_KEY`: Finnhub API token for company news.
* `SEC_USER_AGENT`: Identification string for SEC EDGAR requests (e.g., `AppName user@domain.com`).
* `OPENAI_API_KEY` & `OPENAI_MODEL`: OpenAI credentials for the reasoning generator (e.g., model `gpt-5-mini` or similar).

---

## 🩺 Validation

To run compilation, code formatting, linting, and unit tests, use:

```bash
python -m compileall app.py monitor.py evidence_alpha tests
ruff check app.py monitor.py evidence_alpha tests
pytest tests
```
