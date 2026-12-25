# Finance Impact Analyzer

**An AI-Powered Financial Intelligence & Market Impact Analytics
Platform**

**Project Owner & Lead Developer: Rohit Mahajan**

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-ProsusAI%2Ffinbert-10B981?style=flat-square)
![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-81%20Passed-059669?style=flat-square)

## 🚀 Live Demo

**[Open Finance Impact
Analyzer](https://finance-impact-analyzer-mxzwwkstssrjwimffynnbp.streamlit.app/)**

Explore financial headline sentiment, live market news, historical news
impact, and the AI Research Copilot. The public demo does not require a
login. Core features work without mandatory API keys.

> **Demo note:** The first request may take longer while the FinBERT
> model and application resources initialize. Availability and response
> times depend on the hosting service and third-party data providers.

## Project Overview

**Finance Impact Analyzer** combines financial-domain natural language
processing using `ProsusAI/finbert`, financial news retrieval,
exchange-timezone-aware historical event studies, explainable AI, model
evaluation, and a grounded AI Research Copilot in a unified Light/Dark
Streamlit dashboard.

The application supports US/global and Indian NSE/BSE equities. It is
designed as an educational and portfolio demonstration project, not as a
financial advisory service.

## Problem Statement

Generic sentiment tools and headline feeds often lack the context needed
to interpret financial news:

1.  **Financial-domain sentiment:** Terms such as *liability*, *cuts*,
    and *hikes* can have context-dependent meanings in financial text.
2.  **Company relevance:** News feeds can contain unrelated companies,
    ambiguous names, and multi-company roundups.
3.  **Post-news price analysis:** News-related price movements need to
    be aligned with actual trading sessions and exchange time zones.
4.  **Model transparency:** Predictions should be explainable and
    evaluated using measurable metrics rather than presented as
    unquestionable outputs.

## Project Objectives

-   Perform financial-domain sentiment analysis using a shared, cached
    `ProsusAI/finbert` model.
-   Combine sentiment with technical indicators and flag conflicts
    instead of relying on sentiment alone for strong signals.
-   Explain model predictions using word-level leave-one-out occlusion
    and evaluate model performance.
-   Retrieve financial news and score its relevance to a selected
    company.
-   Analyze historical price movements after news events while
    accounting for exchange calendars and time zones.
-   Provide a grounded research assistant that cites available project
    data and applies financial safety guardrails.

## Key Features

  -----------------------------------------------------------------------
  Workspace                           Core capabilities
  ----------------------------------- -----------------------------------
  **Headline & Stock Analyzer**       Company and ticker resolution;
                                      FinBERT sentiment and probability
                                      scores; separate confidence and
                                      relevance measures; technical
                                      indicators; combined market signal
                                      with conflict detection; analysis
                                      history and CSV export.

  **Live Financial News**             Yahoo Finance news and Google News
                                      RSS, with optional Finnhub
                                      integration; headline
                                      deduplication; company relevance
                                      scoring; sentiment filters and
                                      refresh controls.

  **Historical News Impact**          News-to-trading-session alignment;
                                      post-news returns at +1, +3, +5 and
                                      +10 trading days; pending-event
                                      handling; multi-event summaries and
                                      trajectory charts.

  **AI Research Copilot**             Grounded retrieval-augmented
                                      generation (RAG); company
                                      comparisons; numbered citations
                                      with timestamps and source links;
                                      optional Gemini or
                                      OpenAI-compatible provider; local
                                      fallback.
  -----------------------------------------------------------------------

### Headline & Stock Analyzer tabs

-   **Market Impact:** FinBERT sentiment, probability bars, confidence
    and relevance, combined signal, candlestick chart, moving averages,
    volume and market statistics.
-   **Technical Analysis:** Bollinger Bands, Wilder's RSI-14,
    volatility, Sharpe ratio, maximum drawdown and cumulative returns.
-   **Comparison:** Date-aligned normalized price comparison,
    outperformance, return correlation and scatter plot.
-   **Explainability & Evaluation:** Prediction uncertainty,
    word-occlusion explanations, faithfulness checks, benchmark metrics,
    confusion matrix, reliability diagram and error analysis.
-   **Raw Data:** Structured analysis data, similar historical headlines
    and sanitized CSV export.

## Technology Stack

  Layer                          Technologies
  ------------------------------ ----------------------------------------------------------
  Language                       Python 3.11--3.13
  Application and UI             Streamlit
  AI / NLP                       ProsusAI/FinBERT, Hugging Face Transformers, CPU PyTorch
  Machine learning and metrics   scikit-learn
  Market data and news           yfinance, Google News RSS, optional Finnhub
  Optional generative AI         Gemini REST API, OpenAI-compatible REST API
  Data and visualization         pandas, NumPy, Plotly
  Testing                        Python unittest, Streamlit AppTest

## System Architecture

``` mermaid
flowchart TD
    U["User / Browser"] --> APP["app.py + ui_theme.py"]
    APP --> W1["Headline & Stock Analyzer"]
    APP --> W2["Live Financial News"]
    APP --> W3["Historical News Impact"]
    APP --> W4["AI Research Copilot"]

    W1 --> A["analyser.py"]
    W1 --> X["explainability.py"]
    W1 --> E["evaluation.py"]
    W2 --> N["live_news.py"]
    W3 --> H["historical_impact.py"]
    W4 --> R["research_copilot.py"]

    A --> UT["utils.py"]
    X --> UT
    N --> UT
    H --> N
    H --> UT
    R --> N
    R --> H
    R --> E
    R --> UT

    UT --> MODEL["FinBERT / yfinance / TF-IDF"]
    A --> DATA["news.csv"]
    E --> BENCH["evaluation_dataset.csv"]
```

## Measured Model Performance

The following results were measured using `evaluation_dataset.csv`, a
**curated set of 45 headlines** (15 positive, 15 neutral and 15
negative). This is an engineering sanity/regression benchmark, not a
large or independently representative academic benchmark. It should not
be interpreted as a guarantee of real-world market prediction accuracy.

  Metric                                              FinBERT   Keyword baseline
  -------------------------------------- -------------------- ------------------
  Accuracy                                 **91.11% (41/45)**     68.89% (31/45)
  Macro F1                                         **0.9110**             0.6844
  Expected Calibration Error (10 bins)                 0.0867                ---
  Multiclass Brier score                               0.1253                ---
  Mean CPU latency                           45.8 ms/headline                ---

Reproduce the benchmark locally:

``` bash
python evaluation.py
```

## Project Structure

``` text
Finance-Impact-Analyzer/
├── app.py
├── ui_theme.py
├── utils.py
├── analyser.py
├── explainability.py
├── evaluation.py
├── evaluation_dataset.csv
├── evaluation_results.json
├── live_news.py
├── historical_impact.py
├── research_copilot.py
├── login.py
├── news.csv
├── requirements.txt
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   ├── test_phase4.py
│   └── test_phase5.py
├── .gitignore
└── README.md
```

## Installation & Local Execution

### 1. Clone the repository

``` bash
git clone https://github.com/RohitMahajan07d/Finance-Impact-Analyzer.git
cd Finance-Impact-Analyzer
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

``` bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

``` bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

> **First-run note:** FinBERT model files (approximately 438 MB) are
> downloaded from Hugging Face on first use and cached for subsequent
> runs.

## API & Secrets Configuration

Core functionality does not require API keys. Yahoo Finance, Google News
RSS, FinBERT, historical event studies and the local Copilot fallback
can run without optional provider credentials.

To enable optional providers locally, copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`. Do not
commit the actual secrets file.

Example configuration:

``` toml
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-2.5-flash"

# Optional OpenAI-compatible provider
# OPENAI_API_KEY = "your-openai-api-key"
# OPENAI_MODEL = "gpt-4o-mini"
# OPENAI_BASE_URL = "https://api.openai.com/v1"

# Optional Finnhub news provider
# FINNHUB_API_KEY = "your-finnhub-api-key"
```

For Streamlit Community Cloud, add optional keys through the app's
**Settings → Secrets**. Never place real API keys in source code, README
files, screenshots or public commits.

## Testing

Recorded automated verification for this project:

  -----------------------------------------------------------------------
  Check                               Result
  ----------------------------------- -----------------------------------
  Unit tests across Phases 1--5       **81 / 81 passed**

  Python syntax check                 Passed

  Dependency check (`pip check`)      No broken requirements found

  Streamlit AppTest                   **17 / 17 passed**

  Live integration checks             FinBERT, Yahoo Finance, Google News
                                      RSS, explainability, event study
                                      and local RAG checks passed
  -----------------------------------------------------------------------

Run the unit tests:

``` bash
python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_phase4 tests.test_phase5 -v
```

Run the syntax check:

``` bash
python -m py_compile app.py ui_theme.py analyser.py utils.py login.py explainability.py evaluation.py live_news.py historical_impact.py research_copilot.py
```

## Deployment

The public application is deployed using **Streamlit Community Cloud**.

-   **Live application:** [Finance Impact
    Analyzer](https://finance-impact-analyzer-mxzwwkstssrjwimffynnbp.streamlit.app/)
-   **Source code:** [GitHub
    repository](https://github.com/RohitMahajan07d/Finance-Impact-Analyzer)
-   **Main file:** `app.py`
-   **Branch:** `main`

The deployment uses CPU-compatible PyTorch dependencies. FinBERT and
PyTorch can require substantial memory and startup time; availability
may also depend on hosting limits and third-party news/market-data
services.

## 📸 Application Screenshots

### 1. Headline & Stock Analyzer
<img width="100%" alt="Headline & Stock Analyzer" src="https://github.com/user-attachments/assets/7d69188a-9910-42e8-83c7-e4708e704f6c" />

### 2. Live Financial News
<img width="100%" alt="Live Financial News" src="https://github.com/user-attachments/assets/6e7cd477-eeca-41f4-9ed2-692c7eec5173" />

### 3. Historical News Impact
<img width="100%" alt="Historical News Impact" src="https://github.com/user-attachments/assets/846fb9ed-7c06-4ff9-bb7d-863c5e2d84e9" />

### 4. AI Research Copilot
<img width="100%" alt="AI Research Copilot" src="https://github.com/user-attachments/assets/8a808d58-6f80-4952-ac92-d4d356bd9f12" />

## Screenshots

### 1. Headline & Stock Analyzer
![Headline & Stock Analyzer](<img width="679" height="320" alt="image" src="https://github.com/user-attachments/assets/7d69188a-9910-42e8-83c7-e4708e704f6c" />)

### 2. Live Financial News
![Live Financial News](<img width="680" height="320" alt="image" src="https://github.com/user-attachments/assets/6e7cd477-eeca-41f4-9ed2-692c7eec5173" />)

### 3. Historical News Impact
![Historical News Impact](<img width="677" height="317" alt="image" src="https://github.com/user-attachments/assets/846fb9ed-7c06-4ff9-bb7d-863c5e2d84e9" />)

### 4. AI Research Copilot
![AI Research Copilot](<img width="674" height="299" alt="image" src="https://github.com/user-attachments/assets/8a808d58-6f80-4952-ac92-d4d356bd9f12" />)

## Known Limitations

-   **Small evaluation dataset:** The benchmark contains 45 curated
    headlines and is intended for engineering validation, not formal
    academic claims.
-   **Session-only state:** Analysis history, live-news pool and Copilot
    chat may reset after a browser refresh or server restart.
-   **External feed limits:** Free news and market-data providers may
    rate-limit requests or offer limited historical coverage.
-   **Raw event-study returns:** Current post-news returns are not
    benchmark/beta-adjusted abnormal returns and use daily closes rather
    than intraday data.
-   **Near-duplicate news:** Differently worded reports about the same
    event may remain as separate articles.
-   **Optional LLM providers:** Generative provider behavior depends on
    valid API credentials, provider availability and configured limits.
    The local fallback remains available.
-   **Hosting constraints:** Model initialization and inference are
    resource-intensive and depend on the deployment environment.

## Financial Disclaimer

**Finance Impact Analyzer is intended strictly for educational, research
and portfolio demonstration purposes.**

-   Sentiment classifications, market signals, event-study results and
    Copilot responses are not financial, investment, legal or tax
    advice.
-   Historical price associations do not establish causation or
    guarantee future performance.
-   Third-party market data and news may be delayed, incomplete or
    inaccurate.
-   Always conduct independent research and consult a qualified
    financial professional before making investment decisions.

## Project Ownership & Original Source Acknowledgment

**Project Owner & Lead Developer: Rohit Mahajan**

Rohit Mahajan owns and maintains this customized portfolio edition and
is responsible for its project direction, enhancements, integrations,
testing, documentation and ongoing development.

The foundational `MiniProj` source code was created by **Shahid Shaikh**
and **Jaykumar Chaudhari** and was used with permission. Their
contributions and applicable rights to the original source code are
acknowledged. No copyright transfer is claimed.

## License & Usage Note

No formal open-source license is currently included in this repository.
Rights to original third-party source code remain with their respective
rights holders. Contact the repository owner for questions about the
customized portfolio edition; obtain appropriate permission from the
relevant rights holders before reusing or redistributing original
third-party code.

------------------------------------------------------------------------

**Built and maintained by Rohit Mahajan.**
