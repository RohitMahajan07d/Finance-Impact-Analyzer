# Finance Impact Analyzer

**An AI-Powered Financial Intelligence & Market Impact Analytics Platform**

**Project Owner & Lead Developer: Rohit Mahajan**

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-ProsusAI%2Ffinbert-10B981?style=flat-square)
![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-81%20Passed-059669?style=flat-square)

---

## Project Ownership

**Finance Impact Analyzer – Rohit Mahajan** is a personal portfolio project owned, maintained, and led by **Rohit Mahajan**.

Rohit Mahajan is responsible for the customized project direction, project management, enhancements, integration, testing, documentation, and deployment. The customized portfolio edition is independently maintained and developed under Rohit Mahajan's leadership.

### Project Owner

**Rohit Mahajan**

- **Project Owner**
- **Lead Developer**
- **Repository Owner**
- **Project Maintainer**

| Channel | Link |
| :--- | :--- |
| **GitHub Profile** | `[Add GitHub profile URL]` |
| **LinkedIn Profile** | `[Add LinkedIn profile URL]` |
| **Portfolio Website** | `[Add portfolio website URL]` |
| **Contact Email** | `[Add contact email]` |

---

## Table of Contents

- [Project Ownership](#project-ownership)
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Measured Model Performance](#measured-model-performance)
- [Project Structure](#project-structure)
- [Installation & Local Execution](#installation--local-execution)
- [API & Secrets Configuration](#api--secrets-configuration)
- [Testing](#testing)
- [Deployment](#deployment)
- [Screenshots](#screenshots)
- [Known Limitations](#known-limitations)
- [Financial Disclaimer](#financial-disclaimer)
- [Original Source Acknowledgment](#original-source-acknowledgment)
- [License & Usage Note](#license--usage-note)

---

## Project Overview

**Finance Impact Analyzer – Rohit Mahajan** combines financial-domain NLP (**`ProsusAI/finbert`**), real-time financial news retrieval, exchange-timezone-aware historical event studies, leave-one-out Explainable AI, quantitative model evaluation, and a grounded **AI Research Copilot** inside a unified **Light/Dark FinTech SaaS** dashboard supporting both **US/global** and **Indian NSE/BSE** equities.

Public demo access is enabled out of the box — **no login** and **no mandatory API keys** are required.

---

## Problem Statement

Generic sentiment tools and headline feeds leave investors, analysts, and learners without grounded context on:

1. **Financial-domain sentiment & uncertainty** — terms like *liability*, *cuts*, or *hikes* carry domain-specific meaning in financial text.
2. **Company relevance** — ticker feeds frequently mix unrelated companies, multi-company roundups, or ambiguous words.
3. **Post-news price associations** — evaluating how prices behaved across real trading sessions (`+1`, `+3`, `+5`, `+10` trading days) without look-ahead bias or timezone errors.
4. **Model transparency** — verifying *why* an AI model made a prediction and measuring real accuracy, calibration, and error modes against a rule-based baseline.

---

## Project Objectives

- Deliver reliable, domain-specific sentiment analysis using a single shared cached **`ProsusAI/finbert`** model.
- Prevent misleading sentiment-only calls by requiring **real technical confirmation** for `Strong Buy` / `Strong Sell` signals and transparently flagging conflicts.
- Provide genuine **Explainable AI** (word-level leave-one-out occlusion + faithfulness check) and **measured evaluation metrics** (Accuracy, Macro F1, ECE, Brier Score, latency).
- Retrieve **genuine live financial news** (Yahoo Finance + Google News RSS + optional Finnhub) with transparent 0–100% company relevance scoring.
- Perform **no-look-ahead-bias historical event studies** across exchange timezones (US ET / India IST).
- Offer a **grounded RAG Research Copilot** that cites real project data with timestamps and URLs and never fabricates financial figures.

---

## Key Features

| Workspace | Core Capabilities |
| :--- | :--- |
| **1. Headline & Stock Analyzer** | Company-name & ticker resolution (US & NSE/BSE India, currency-aware `$`/`₹`/`£`/`€`/`¥`), 5-tier FinBERT sentiment + probability bars, separate confidence vs. relevance scoring, combined `Strong Buy`–`Strong Sell` signal with conflict detection, 5 inner analysis tabs, immediate sidebar **Recent Analyses** cards, and sanitized CSV export. |
| **2. Live Financial News** | Zero-key **Yahoo Finance** + **Google News RSS** (+ optional **Finnhub API**), headline deduplication, safe URL checks, 0–100% company relevance scoring, `Highly Relevant Only (≥ 70%)` toggle, sentiment filter pills, shared FinBERT scoring, and refresh control. |
| **3. Historical News Impact** | Reuses real news with valid UTC timestamps and Yahoo Finance OHLCV, exchange-local cutoff alignment (**US ET `16:00`**, **India IST `15:30`**, UK/EU/JP) preventing look-ahead bias, `+1`/`+3`/`+5`/`+10` trading-day returns (`Pending` when unclosed), multi-event aggregation, and interactive event-trajectory charts. |
| **4. AI Research Copilot** | Grounded RAG chat over `live_news.py`, `utils.py`, `historical_impact.py`, `explainability.py`, and `evaluation.py`; supports comparisons (e.g., `NVIDIA vs AMD`), numbered citations with timestamps/freshness/links, optional **Gemini** / **OpenAI-compatible** REST, deterministic local fallback, and financial safety guardrails. |

### Inside Headline & Stock Analyzer (5 Tabs)

- **Market Impact:** FinBERT classification & probability bars, confidence vs. relevance breakdown, combined signal & factor list, Candlestick + MA20/MA50 + Volume chart, and market statistics.
- **Technical Analysis:** Bollinger Bands (20, 2σ), Wilder's RSI-14, Daily/Annual Volatility, Sharpe Ratio, Max Drawdown, and Cumulative Returns.
- **Comparison:** Strict **date-aligned** normalized price comparison (Base = 100), outperformance, daily return correlation coefficient, and scatter plot.
- **Explainability & Eval:** Prediction uncertainty (normalized entropy, top-2 margin), on-demand **leave-one-out word occlusion** heatmap & diverging bar chart with faithfulness check, saved FinBERT vs. keyword baseline benchmark, confusion matrix, reliability diagram, error analysis table, and custom CSV uploader (capped at 2 MB / 250 rows).
- **Raw Data:** Structured JSON summaries, top-3 similar historical headlines (`news.csv` via cached TF-IDF with lazy FinBERT scoring), and sanitized stock CSV export.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.13 (compatible with Python 3.11–3.13) |
| **Web Framework & UI** | Streamlit (`1.50+`), centralized Light/Dark FinTech design system (`ui_theme.py`) |
| **AI / NLP** | `ProsusAI/finbert` via Hugging Face `transformers` + CPU PyTorch (`torch`) |
| **Classical ML & Metrics** | `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`, classification metrics) |
| **Market & News Data** | `yfinance`, Google News RSS (`urllib` + `xml.etree.ElementTree`), optional Finnhub API |
| **Optional LLM (RAG)** | Google Gemini REST (`gemini-2.5-flash`), optional OpenAI-compatible REST (`requests`) |
| **Data & Visualization** | `pandas`, `numpy`, `plotly` (`graph_objects`, `make_subplots`) |
| **Testing** | Python `unittest` (81 tests) + `streamlit.testing.v1.AppTest` |

---

## System Architecture

```mermaid
flowchart TD
    User["User (Browser)"] --> UI["app.py + ui_theme.py (Light/Dark FinTech SaaS UI)"]
    UI --> W1["Headline & Stock Analyzer"]
    UI --> W2["Live Financial News"]
    UI --> W3["Historical News Impact"]
    UI --> W4["AI Research Copilot"]

    W1 --> Analyser["analyser.py"]
    W1 --> XAI["explainability.py (Occlusion & Entropy)"]
    W1 --> Eval["evaluation.py (evaluation_results.json)"]
    W2 --> News["live_news.py (Yahoo / RSS / Finnhub + Relevance)"]
    W3 --> Hist["historical_impact.py (ET/IST No-Look-Ahead Event Study)"]
    W4 --> Copilot["research_copilot.py (Grounded RAG + Optional Gemini/OpenAI)"]

    Analyser --> Utils["utils.py (FinBERT Cache, Tickers, Signals, yfinance, TF-IDF)"]
    XAI --> Utils
    News --> Utils
    Hist --> News
    Hist --> Utils
    Copilot --> News
    Copilot --> Hist
    Copilot --> Eval
    Copilot --> Utils
    Analyser --> CSV["news.csv (1,499 historical rows)"]
```

---

## Measured Model Performance

Measured directly on this project (`ProsusAI/finbert`, CPU PyTorch, `evaluation_dataset.csv`, **n = 45 balanced curated sanity headlines**: 15 positive / 15 neutral / 15 negative — *not* a substitute for large academic benchmarks such as Financial PhraseBank):

| Metric | `ProsusAI/finbert` | Keyword Baseline (`detect_financial_jargon`) | Gain |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **91.11%** (41/45) | 68.89% (31/45) | **+22.22 pp** |
| **Macro F1** | **0.9110** | 0.6844 | **+0.2266** |
| **ECE (10-bin Calibration)** | **0.0867** | — | — |
| **Multi-class Brier Score** | **0.1253** | — | — |
| **Mean CPU Latency** | **45.8 ms / headline** | — | — |

Reproduce anytime with:

```powershell
python evaluation.py
```

---

## Project Structure

```text
Finance-Impact-Analyzer/
├── app.py                        # Main Streamlit entrypoint (4 workspaces, 5 analyzer tabs)
├── ui_theme.py                   # Centralized Dark/Light FinTech SaaS CSS & Plotly theme tokens
├── utils.py                      # Cached FinBERT, ticker resolver, signals, yfinance, TF-IDF
├── analyser.py                   # Headline orchestration & lazy matched-headline scoring
├── explainability.py             # Uncertainty metrics & leave-one-out word occlusion XAI
├── evaluation.py                 # Benchmark evaluation runner (ECE, Brier, confusion matrix)
├── evaluation_dataset.csv        # Curated n=45 balanced evaluation dataset
├── evaluation_results.json       # Real measured evaluation results artifact
├── live_news.py                  # Yahoo Finance, Google News RSS & optional Finnhub + relevance
├── historical_impact.py          # Timezone-aware, no-look-ahead-bias event-study engine
├── research_copilot.py           # Grounded RAG copilot (optional Gemini/OpenAI + local fallback)
├── login.py                      # Legacy public-access stub (no auth gate, zero credentials)
├── news.csv                      # Bundled historical headline corpus (1,499 rows)
├── requirements.txt              # CPU-only PyTorch index + compatible version bounds
├── .streamlit/
│   ├── config.toml               # Server, CORS/XSRF, minimal toolbar & safe error config
│   └── secrets.toml.example      # Template for optional API keys (never commit secrets.toml)
├── tests/
│   ├── test_phase1.py            # Stabilization, ticker, NLP, signal & security tests (28)
│   ├── test_phase2.py            # XAI uncertainty, occlusion & evaluation tests (11)
│   ├── test_phase3.py            # News parsing, dedup, errors & relevance tests (21)
│   ├── test_phase4.py            # Timezone alignment, returns & aggregation tests (10)
│   └── test_phase5.py            # RAG retrieval, citations, LLM & safety tests (11)
├── .gitignore
└── README.md
```

---

## Installation & Local Execution

```powershell
# 1. Clone the repository
git clone <your-github-repo-url>
cd Finance-Impact-Analyzer

# 2. Create & activate a virtual environment (Python 3.11–3.13)
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 3. Install CPU-compatible dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

The application opens locally at **`http://localhost:8501`**.

> **First-Run Note:** On the first analysis, `ProsusAI/finbert` (~438 MB) is downloaded once from Hugging Face Hub and cached via `@st.cache_resource`. Subsequent requests reuse the cached model.

---

## API & Secrets Configuration

No API keys are required for core operation. Yahoo Finance, Google News RSS, FinBERT, event studies, and grounded local Copilot summaries all run without credentials.

To enable optional providers locally, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (gitignored):

```toml
# Optional: AI Research Copilot generative synthesis (Google AI Studio)
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-2.5-flash"

# Optional: Alternative OpenAI-compatible provider
# OPENAI_API_KEY = "your-openai-api-key"
# OPENAI_MODEL = "gpt-4o-mini"
# OPENAI_BASE_URL = "https://api.openai.com/v1"

# Optional: Finnhub Company News API (US tickers)
# FINNHUB_API_KEY = "your-finnhub-api-key"

# Optional: Pin Hugging Face revision hash for ProsusAI/finbert
# FINBERT_REVISION = ""
```

---

## Testing

Latest automated verification results for **Finance Impact Analyzer – Rohit Mahajan**:

| Check | Result |
| :--- | :--- |
| **Unit tests (`tests.test_phase1`–`test_phase5`)** | **81 / 81 passed** (`0.502s`) |
| **Syntax check (`py_compile`, 10 modules)** | **Passed** |
| **Dependency check (`pip check`)** | **No broken requirements found** |
| **Streamlit `AppTest` E2E matrix** | **17 / 17 passed** (4 workspaces, 5 tabs, Light/Dark, invalid inputs, history, Copilot) |
| **Live integration checks** | Real FinBERT, Yahoo Finance (`NVDA`, `TSLA`, `INFY.NS`), Google News RSS, Occlusion XAI, Event Study, and Local RAG Copilot passed |

Run locally:

```powershell
# Unit tests
python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_phase4 tests.test_phase5 -v

# Syntax check
python -m py_compile app.py ui_theme.py analyser.py utils.py login.py explainability.py evaluation.py live_news.py historical_impact.py research_copilot.py
```

---

## Deployment

Recommended deployment via **Streamlit Community Cloud**:

1. Push the repository to **GitHub** (confirm `.venv/` and `.streamlit/secrets.toml` are NOT committed).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) and click **New app**.
3. Select the repository, branch (`main`), and main file path: **`app.py`**.
4. Under **Advanced settings**, choose **Python 3.12** or **Python 3.13**.
5. *(Optional)* Add API keys (`GEMINI_API_KEY`, `FINNHUB_API_KEY`, etc.) in **App settings → Secrets**.
6. Click **Deploy** and verify all 4 workspaces on the live public URL.

> **Cloud Memory Note:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` to avoid multi-GB CUDA wheels, and `analyser.py` lazily scores only the top-3 matched CSV rows instead of all 1,499 rows. Because `ProsusAI/finbert` + PyTorch CPU is memory-intensive, verify stability under your deployed tier's RAM limit.

---

## Screenshots

*Add captured screenshots after visual review and live deployment:*

- `Headline & Stock Analyzer` — Light Mode & Dark Mode *(placeholder)*
- `Live Financial News` — relevance & sentiment badges *(placeholder)*
- `Historical News Impact` — event-study charts & tables *(placeholder)*
- `AI Research Copilot` — grounded chat & source citations *(placeholder)*

---

## Known Limitations

- **Curated benchmark size:** `evaluation_dataset.csv` contains 45 headlines for engineering validation/regression testing; larger academic datasets (e.g., Financial PhraseBank) should be used for formal research claims.
- **Session-only state:** Analysis history, live news pool, and chat history reset on full browser refresh or server restart.
- **External feed limits:** Free Yahoo Finance and Google News RSS endpoints may rate-limit (HTTP 429) on shared cloud IPs and provide shorter lookback windows than paid financial archives.
- **Raw event-study returns:** Post-news returns are not yet benchmark/beta-adjusted (abnormal returns / CAR) and use daily closes rather than intraday ticks.
- **Near-duplicate news:** Normalized title deduplication may retain two differently worded articles covering the same event from different publishers.
- **Optional LLM keys:** Gemini/OpenAI endpoints are verified via unit mocks unless real API keys are configured in `st.secrets`.
- **Browser screenshot verification:** Automated screenshot/viewport checks require enabling Chrome remote debugging or manual inspection in a browser.
- **Legacy `news.csv` tail quality:** Later rows of the bundled `news.csv` contain short generic phrases retained for backward compatibility.

---

## Financial Disclaimer

**Finance Impact Analyzer – Rohit Mahajan is strictly for educational, research, and portfolio demonstration purposes.**

- Sentiment classifications, combined signals (`Strong Buy`, `Buy`, `Hold`, `Sell`, `Strong Sell`), event-study averages, and Copilot responses are **not financial, investment, legal, or tax advice**.
- Historical post-news price associations **do not** prove causation and do not guarantee future price movements.
- Market data and news from third-party feeds may be delayed, incomplete, or inaccurate.
- Always conduct independent research and consult a qualified financial advisor before making investment decisions.

---

## Original Source Acknowledgment

This customized portfolio edition includes adaptations of the original **`MiniProj`** source code created by **Shahid Shaikh** and **Jaykumar Chaudhari**, used with permission. No claim is made that original third-party copyright has been transferred without formal written confirmation, and original source attribution is preserved accordingly.

Third-party model, data, and library credits:
- [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) (Hugging Face)
- [Yahoo Finance](https://finance.yahoo.com/) (`yfinance`), Google News RSS, and optional Finnhub API
- Streamlit, PyTorch, Hugging Face `transformers`, scikit-learn, pandas, NumPy, Plotly, and Requests

---

## License & Usage Note

## Project Ownership

**Project Owner & Lead Developer: Rohit Mahajan**

Finance Impact Analyzer is owned, developed, and maintained by Rohit Mahajan. The foundational MiniProj source code was created by Shahid Shaikh and Jaykumar Chaudhari and used with permission. Their original contributions are acknowledged.
