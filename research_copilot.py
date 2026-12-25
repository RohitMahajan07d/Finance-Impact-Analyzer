"""AI Financial Research Copilot (Grounded RAG) — Phase 5.

Architecture:
1. **Intent & Entity Extraction:** Detects target company/ticker(s) (single or
   multi-company comparisons like NVIDIA vs. AMD) and classifies question type.
2. **Project-Data Retrieval (RAG):** Pulls real grounded context exclusively
   from existing modules — ``live_news.py``, ``utils.py``,
   ``historical_impact.py``, ``explainability.py``, and ``evaluation.py`` —
   without loading a second copy of FinBERT or inventing any financial data.
3. **Citation & Timestamp Registry:** Tracks every evidence item with source,
   type (Current vs. Historical), timestamp, and validated article URL.
4. **LLM Synthesis (Zero Extra Dependencies):**
   - Primary optional LLM: **Google Gemini API** (``GEMINI_API_KEY``) via REST.
   - Secondary optional LLM: **OpenAI-compatible REST** (``OPENAI_API_KEY``).
   - Graceful Grounded Fallback: When no API key is configured (or on rate
     limit / network error), returns a transparent, strictly grounded summary
     assembled directly from retrieved project data and notifies the user.
5. **Financial Safety:** Rejects guaranteed-return / personalized buy-or-sell
   advice prompts and always includes an educational-use disclaimer.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from evaluation import load_saved_evaluation_results
from explainability import compute_uncertainty_metrics
from historical_impact import EVENT_HORIZONS, run_historical_impact_study
from live_news import deduplicate_articles, fetch_live_news_cached
from utils import (
    INDIAN_STOCKS,
    TICKER_TO_COMPANY,
    US_COMPANY_TO_TICKER,
    _compute_rsi_series,
    _contains_term,
    compute_sentiment_enhanced,
    get_company_display_name,
    get_currency_symbol,
    get_secret,
    get_stock_data_with_meta,
    validate_and_correct_ticker,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
LLM_TIMEOUT_SECONDS = 20

EDUCATIONAL_DISCLAIMER = (
    "Educational research only — not financial, investment, legal, or tax advice. "
    "Market data and sentiment scores do not guarantee future price movements."
)

SUGGESTED_QUESTIONS: list[str] = [
    "Summarize the latest financial news and sentiment for NVIDIA.",
    "Compare NVIDIA vs AMD using recent stock performance and indicators.",
    "Explain Infosys historical news impact across 1, 3, 5, and 10 trading days.",
    "Show the technical indicators and risk metrics for Apple.",
    "How accurate is ProsusAI/FinBERT on the measured evaluation benchmark?",
    "Explain the current headline sentiment and FinBERT prediction.",
]

# Known uppercase ticker symbols permitted for direct matching in free text
_KNOWN_UPPER_TICKERS: set[str] = (
    set(US_COMPANY_TO_TICKER.values())
    | {sym.split(".")[0] for sym in INDIAN_STOCKS.values() if not sym.startswith("^")}
    | {k.upper() for k in TICKER_TO_COMPANY.keys()}
)
_STOP_UPPER_WORDS: set[str] = {
    "AI", "VS", "THE", "AND", "FOR", "ARE", "NOT", "BUT", "HOW", "WHY", "WHAT",
    "WHO", "CAN", "HAS", "NEW", "TOP", "ALL", "NOW", "BUY", "HOLD", "SELL",
    "RSI", "EMA", "SMA", "ETF", "SEC", "NSE", "BSE", "USD", "INR", "IST", "UTC",
    "EPS", "PE", "IPO", "CEO", "CFO", "GPU", "LLM", "RAG", "ECE", "MAE", "NEWS",
    "DATA", "DAY", "DAYS", "HIGH", "LOW", "SHOW", "GIVE", "LIST", "INFO", "FROM",
    "WITH", "THIS", "THAT", "YOUR", "ITS", "ABOUT", "AFTER", "OVER", "UNDER",
    "GOOD", "BEST", "MORE", "LAST", "NEXT", "RISK", "ONLY", "REAL", "LIVE",
}

_SAFETY_ADVICE_PATTERNS: list[str] = [
    r"\bshould\s+i\s+(buy|sell|invest|short|hold)\b",
    r"\bguarantee(d)?\b",
    r"\b100%\s*(sure|certain|return|profit)\b",
    r"\bwill\s+\w+\s+(definitely|certainly|surely)\s+(go up|go down|rise|fall|moon|crash)\b",
    r"\btell\s+me\s+(which|what)\s+stock\s+to\s+(buy|sell)\b",
    r"\bexact\s+(future\s+)?price\s+target\b",
    r"\bpredict\s+(exact|tomorrow|next\s+week)\b",
    r"\bquick\s+profit\b",
]


# ---------------------------------------------------------------------------
# 1. ENTITY EXTRACTION & INTENT CLASSIFICATION
# ---------------------------------------------------------------------------

def extract_companies_from_question(question: str, max_companies: int = 2) -> list[dict[str, str]]:
    """Extract up to ``max_companies`` resolved company/ticker mentions in order."""
    if not question or not isinstance(question, str):
        return []

    q_lower = question.lower()
    matches: list[tuple[int, str]] = []

    # Check known company names (US & Indian), longest first
    name_to_ticker: dict[str, str] = {}
    for name, sym in US_COMPANY_TO_TICKER.items():
        name_to_ticker[name.lower()] = sym
    for name, sym in INDIAN_STOCKS.items():
        if not name.startswith("^"):
            name_to_ticker[name.lower()] = sym

    for name in sorted(name_to_ticker.keys(), key=len, reverse=True):
        if len(name) < 3:
            continue
        if _contains_term(q_lower, name):
            idx = q_lower.find(name)
            matches.append((idx if idx >= 0 else 9999, name_to_ticker[name]))

    # Check explicit ticker tokens (including .NS / .BO)
    for m in re.finditer(r"\b([A-Z]{2,12}(?:\.(?:NS|BO))?)\b", question):
        tok = m.group(1)
        base = tok.split(".")[0]
        if base in _STOP_UPPER_WORDS:
            continue
        if tok.endswith((".NS", ".BO")) or base in _KNOWN_UPPER_TICKERS:
            resolved, _ = validate_and_correct_ticker(tok)
            if resolved:
                matches.append((m.start(), resolved))

    # Deduplicate while preserving first appearance order
    matches.sort(key=lambda item: item[0])
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for _, sym in matches:
        if sym in seen:
            continue
        seen.add(sym)
        results.append({
            "ticker": sym,
            "company_name": get_company_display_name(sym),
            "currency": get_currency_symbol(sym),
        })
        if len(results) >= max_companies:
            break
    return results


def _extract_quoted_headline(question: str) -> str | None:
    """Extract a quoted headline string if the user asks to interpret one."""
    m = re.search(r'["“\']([^"”\']{15,240})["”\']', question)
    return m.group(1).strip() if m else None


def classify_question_intent(question: str, companies: list[dict[str, str]]) -> dict[str, Any]:
    """Classify the research question intent and detect unsupported advice asks."""
    q_lower = (question or "").lower()

    is_unsupported_advice = any(re.search(pat, q_lower) for pat in _SAFETY_ADVICE_PATTERNS)
    is_comparison = len(companies) >= 2 and any(
        w in q_lower for w in ("vs", "versus", "compare", "comparison", "against", "better")
    )
    wants_historical = any(
        w in q_lower
        for w in (
            "historical", "event study", "event-study", "after news", "post-news",
            "1 day", "3 day", "5 day", "10 day", "1-day", "3-day", "5-day", "10-day",
            "price reaction", "past news impact",
        )
    )
    wants_technical = any(
        w in q_lower
        for w in (
            "technical", "rsi", "bollinger", "moving average", "ma20", "ma50",
            "volatility", "sharpe", "drawdown", "momentum", "price", "return", "stock",
        )
    )
    wants_eval = any(
        w in q_lower
        for w in (
            "accuracy", "f1", "ece", "calibration", "brier", "evaluation",
            "benchmark", "baseline", "confusion matrix", "error analysis", "latency",
            "how accurate", "model performance",
        )
    )
    wants_xai = any(
        w in q_lower
        for w in (
            "explain", "why did finbert", "prediction", "attribution", "occlusion",
            "entropy", "margin", "certainty", "reason", "driver", "word",
        )
    )
    wants_news = any(
        w in q_lower
        for w in (
            "news", "headline", "latest", "recent", "sentiment", "positive",
            "negative", "neutral", "summarize", "summary", "articles", "update",
        )
    )
    quoted_headline = _extract_quoted_headline(question)

    if is_unsupported_advice:
        primary = "unsupported_advice"
    elif is_comparison:
        primary = "comparison"
    elif quoted_headline:
        primary = "headline_interpretation"
    elif wants_eval:
        primary = "model_evaluation"
    elif wants_historical:
        primary = "historical_impact"
    elif wants_xai and not wants_news:
        primary = "explainability"
    elif wants_technical and not wants_news:
        primary = "technical"
    elif wants_news:
        primary = "news_summary"
    elif companies:
        primary = "company_overview"
    else:
        primary = "general"

    return {
        "primary": primary,
        "is_unsupported_advice": is_unsupported_advice,
        "is_comparison": is_comparison,
        "wants_historical": wants_historical,
        "wants_technical": wants_technical,
        "wants_eval": wants_eval,
        "wants_xai": wants_xai,
        "wants_news": wants_news,
        "quoted_headline": quoted_headline,
    }


# ---------------------------------------------------------------------------
# 2. GROUNDED CONTEXT RETRIEVAL (RAG over existing project modules)
# ---------------------------------------------------------------------------

def _summarize_stock_technicals(df: pd.DataFrame, ticker: str, period: str) -> dict[str, Any]:
    """Compute factual technical indicators & risk metrics from real OHLCV."""
    close_s = pd.to_numeric(df["Close"], errors="coerce").dropna().reset_index(drop=True)
    if close_s.empty:
        return {}
    latest = float(close_s.iloc[-1])
    first = float(close_s.iloc[0])
    period_ret = ((latest - first) / first * 100.0) if first != 0 else 0.0
    ma20 = float(close_s.rolling(20).mean().iloc[-1]) if len(close_s) >= 20 else None
    ma50 = float(close_s.rolling(50).mean().iloc[-1]) if len(close_s) >= 50 else None
    mom20 = (
        ((latest - float(close_s.iloc[-21])) / float(close_s.iloc[-21])) * 100.0
        if len(close_s) >= 21 and float(close_s.iloc[-21]) != 0
        else None
    )
    rsi_s = _compute_rsi_series(close_s, window=14)
    rsi14 = float(rsi_s.iloc[-1]) if len(rsi_s) and pd.notna(rsi_s.iloc[-1]) else None

    rets = close_s.pct_change().dropna()
    daily_vol = float(rets.std()) if len(rets) > 1 else 0.0
    ann_vol = daily_vol * (252 ** 0.5) * 100.0
    sharpe = float(rets.mean() / daily_vol * (252 ** 0.5)) if daily_vol > 0 else 0.0
    cummax = close_s.cummax().replace(0, np.nan)
    max_dd = float(((close_s / cummax) - 1.0).min() * 100.0) if cummax.notna().any() else 0.0

    last_date = pd.to_datetime(df["Date"].iloc[-1]).strftime("%Y-%m-%d")
    start_date = pd.to_datetime(df["Date"].iloc[0]).strftime("%Y-%m-%d")

    return {
        "ticker": ticker,
        "currency": get_currency_symbol(ticker),
        "period": period,
        "start_date": start_date,
        "last_date": last_date,
        "sessions": len(close_s),
        "latest_close": round(latest, 2),
        "period_return_pct": round(period_ret, 2),
        "ma20": round(ma20, 2) if ma20 is not None else None,
        "ma50": round(ma50, 2) if ma50 is not None else None,
        "momentum_20d_pct": round(mom20, 2) if mom20 is not None else None,
        "rsi14": round(rsi14, 1) if rsi14 is not None else None,
        "annual_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
    }


def _compute_date_aligned_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
) -> dict[str, Any] | None:
    """Compute exact date-aligned return & correlation comparison."""
    a = df_a[["Date", "Close"]].copy()
    b = df_b[["Date", "Close"]].copy()
    a["Date"] = pd.to_datetime(a["Date"], errors="coerce").dt.normalize()
    b["Date"] = pd.to_datetime(b["Date"], errors="coerce").dt.normalize()
    merged = pd.merge(
        a.dropna().drop_duplicates("Date").rename(columns={"Close": "A"}),
        b.dropna().drop_duplicates("Date").rename(columns={"Close": "B"}),
        on="Date",
        how="inner",
    ).sort_values("Date")

    if len(merged) < 2 or float(merged["A"].iloc[0]) == 0 or float(merged["B"].iloc[0]) == 0:
        return None

    ret_a = ((float(merged["A"].iloc[-1]) - float(merged["A"].iloc[0])) / float(merged["A"].iloc[0])) * 100.0
    ret_b = ((float(merged["B"].iloc[-1]) - float(merged["B"].iloc[0])) / float(merged["B"].iloc[0])) * 100.0
    rets = merged[["A", "B"]].pct_change().dropna()
    corr = float(rets["A"].corr(rets["B"])) if len(rets) >= 2 and rets["A"].std() > 0 and rets["B"].std() > 0 else None

    return {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "overlap_days": len(merged),
        "start_date": merged["Date"].iloc[0].strftime("%Y-%m-%d"),
        "end_date": merged["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "return_a_pct": round(ret_a, 2),
        "return_b_pct": round(ret_b, 2),
        "spread_pct": round(ret_a - ret_b, 2),
        "correlation": round(corr, 3) if corr is not None and np.isfinite(corr) else None,
    }


def retrieve_project_context(
    question: str,
    session_state_snapshot: dict[str, Any] | None = None,
    allow_live_fetch: bool = True,
    period: str = "6mo",
    max_news_per_company: int = 5,
) -> dict[str, Any]:
    """Gather grounded context & structured citations from existing project modules."""
    state = session_state_snapshot or {}
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    companies = extract_companies_from_question(question, max_companies=2)
    # Fallback to currently analyzed ticker in session if none named in question
    current_analysis = state.get("current_analysis")
    if not companies and current_analysis and current_analysis.get("ticker"):
        cur_sym = current_analysis["ticker"]
        companies = [{
            "ticker": cur_sym,
            "company_name": current_analysis.get("company_name") or get_company_display_name(cur_sym),
            "currency": get_currency_symbol(cur_sym),
        }]

    intent = classify_question_intent(question, companies)
    citations: list[dict[str, Any]] = []
    context_sections: list[str] = []
    missing_notes: list[str] = []
    retrieved_data: dict[str, Any] = {
        "companies": companies,
        "intent": intent,
        "stocks": {},
        "comparison": None,
        "news": {},
        "historical_impact": None,
        "headline_analysis": None,
        "evaluation": None,
        "current_analysis": None,
    }

    def _add_citation(
        ctype: str,
        title: str,
        source: str,
        timestamp: str,
        freshness: str,
        url: str = "",
    ) -> int:
        cid = len(citations) + 1
        citations.append({
            "id": cid,
            "type": ctype,
            "title": title,
            "source": source,
            "timestamp": timestamp,
            "freshness": freshness,  # "Current/Live" or "Historical"
            "url": url if url.startswith(("http://", "https://")) else "",
        })
        return cid

    news_pool_map = state.get("live_news_history_pool") or {}
    stock_dfs: dict[str, pd.DataFrame] = {}

    # --- A. Stock OHLCV & Technicals (reuses utils.get_stock_data_with_meta) ---
    if companies and (intent["wants_technical"] or intent["is_comparison"] or intent["primary"] in {"company_overview", "news_summary", "historical_impact"}):
        for comp in companies:
            sym = comp["ticker"]
            cname = comp["company_name"]
            if not allow_live_fetch:
                if current_analysis and current_analysis.get("ticker") == sym and current_analysis.get("stock_df") is not None:
                    df = current_analysis["stock_df"]
                else:
                    missing_notes.append(f"Live market data fetch disabled for {cname} ({sym}).")
                    continue
            else:
                df, meta = get_stock_data_with_meta(sym, period=period)
                if meta.get("error") or df is None or df.empty:
                    missing_notes.append(meta.get("error") or f"Market data unavailable for {sym}.")
                    continue

            stock_dfs[sym] = df
            stats = _summarize_stock_technicals(df, sym, period)
            if stats:
                retrieved_data["stocks"][sym] = stats
                cid = _add_citation(
                    ctype="Stock Data",
                    title=f"{cname} ({sym}) OHLCV & Technicals ({period})",
                    source="Yahoo Finance (yfinance)",
                    timestamp=f"{stats['start_date']} to {stats['last_date']}",
                    freshness="Historical + Latest Close",
                )
                cur = stats["currency"]
                context_sections.append(
                    f"[{cid}] STOCK DATA — {cname} ({sym}), period {period} ({stats['start_date']} to {stats['last_date']}, {stats['sessions']} sessions):\n"
                    f"  Latest Close: {cur}{stats['latest_close']:.2f} | Period Return: {stats['period_return_pct']:+.2f}%\n"
                    f"  MA20: {stats['ma20']} | MA50: {stats['ma50']} | 20D Momentum: {stats['momentum_20d_pct']}%\n"
                    f"  RSI-14 (Wilder): {stats['rsi14']} | Annual Volatility: {stats['annual_volatility_pct']:.2f}% | "
                    f"Sharpe: {stats['sharpe_ratio']:.2f} | Max Drawdown: {stats['max_drawdown_pct']:.2f}%"
                )

        if intent["is_comparison"] and len(companies) >= 2:
            sa, sb = companies[0]["ticker"], companies[1]["ticker"]
            if sa in stock_dfs and sb in stock_dfs:
                cmp_res = _compute_date_aligned_comparison(stock_dfs[sa], stock_dfs[sb], sa, sb)
                if cmp_res:
                    retrieved_data["comparison"] = cmp_res
                    cid = _add_citation(
                        ctype="Comparison",
                        title=f"Date-aligned comparison: {sa} vs {sb}",
                        source="Yahoo Finance (yfinance)",
                        timestamp=f"{cmp_res['start_date']} to {cmp_res['end_date']}",
                        freshness="Historical + Latest Close",
                    )
                    context_sections.append(
                        f"[{cid}] DATE-ALIGNED COMPARISON ({sa} vs {sb}, {cmp_res['overlap_days']} overlapping days, "
                        f"{cmp_res['start_date']} to {cmp_res['end_date']}):\n"
                        f"  {sa} Return: {cmp_res['return_a_pct']:+.2f}% | {sb} Return: {cmp_res['return_b_pct']:+.2f}% | "
                        f"Spread ({sa}-{sb}): {cmp_res['spread_pct']:+.2f}% | Daily Return Correlation: {cmp_res['correlation']}"
                    )

    # --- B. Live / Retrieved Financial News (reuses live_news.py) ---
    if companies and (intent["wants_news"] or intent["is_comparison"] or intent["primary"] in {"company_overview", "historical_impact"}):
        for comp in companies:
            sym = comp["ticker"]
            cname = comp["company_name"]
            articles = deduplicate_articles(list(news_pool_map.get(sym, [])))

            if not articles and allow_live_fetch:
                bundle = fetch_live_news_cached(company_query=sym, provider_mode="auto", max_articles=8)
                if bundle.get("ok"):
                    articles = bundle.get("articles") or []
                elif bundle.get("errors"):
                    missing_notes.append(f"News fetch issue for {sym}: {bundle['errors'][0]}")

            # Rank by company relevance first, then recency (clearly labeled as ranking, NOT accuracy proof)
            ranked = sorted(
                articles,
                key=lambda a: (int(a.get("relevance_pct", 0)), float(a.get("published_ts", 0.0))),
                reverse=True,
            )[:max_news_per_company]

            if ranked:
                retrieved_data["news"][sym] = ranked
                lines = [f"LIVE/RECENT FINANCIAL NEWS — {cname} ({sym}) (retrieved {now_utc}):"]
                for art in ranked:
                    cid = _add_citation(
                        ctype="Financial News",
                        title=str(art.get("headline", "")),
                        source=f"{art.get('publisher', 'Unknown')} ({art.get('source', '')})",
                        timestamp=str(art.get("published_at", "Unknown date")),
                        freshness="Current/Recent News",
                        url=str(art.get("url", "")),
                    )
                    lines.append(
                        f"  [{cid}] \"{art.get('headline', '')}\" — {art.get('publisher', 'Unknown')}, "
                        f"{art.get('published_at', 'Unknown date')} | "
                        f"FinBERT: {art.get('sentiment', 'N/A')} ({float(art.get('confidence', 0.0))*100:.1f}% conf, "
                        f"pol {float(art.get('polarity', 0.0)):+.2f}) | "
                        f"Relevance: {int(art.get('relevance_pct', 0))}% ({art.get('relevance_tier', 'N/A')})"
                    )
                context_sections.append("\n".join(lines))
            else:
                missing_notes.append(f"No retrieved live news articles available for {cname} ({sym}).")

    # --- C. Historical Event-Study Results (reuses historical_impact.py) ---
    if intent["wants_historical"] and companies:
        sym = companies[0]["ticker"]
        cname = companies[0]["company_name"]
        session_study = state.get("historical_impact_study")
        study = None
        if session_study and session_study.get("ok") and session_study.get("resolved_ticker") == sym:
            study = session_study
        elif allow_live_fetch:
            study = run_historical_impact_study(
                company_query=sym,
                existing_articles=news_pool_map.get(sym, []),
                min_relevance_pct=40,
                period=period,
                max_articles=12,
                fetch_live=True,
            )

        if study and study.get("ok") and study.get("events"):
            retrieved_data["historical_impact"] = study
            agg = study.get("aggregation") or {}
            by_s = agg.get("by_sentiment") or {}
            cid = _add_citation(
                ctype="Event Study",
                title=f"{cname} ({sym}) Historical News Impact ({study.get('eligible_count', 0)} events)",
                source="historical_impact.py (Yahoo Finance + FinBERT)",
                timestamp=f"Evaluated {now_utc} (window {study.get('period', period)})",
                freshness="Historical Association",
            )
            lines = [
                f"[{cid}] HISTORICAL NEWS IMPACT STUDY — {cname} ({sym}): "
                f"{agg.get('total_events', 0)} eligible events (≥ {study.get('min_relevance_pct', 40)}% relevance), "
                f"{agg.get('aligned_events', 0)} aligned to trading sessions. NOTE: Historical associations, NOT causation."
            ]
            for s_lbl in ("Positive", "Neutral", "Negative"):
                ec = by_s.get(s_lbl, {}).get("event_count", 0)
                hs = by_s.get(s_lbl, {}).get("horizons", {})
                parts = []
                for h in EVENT_HORIZONS:
                    st_h = hs.get(h, {})
                    mean_v = st_h.get("mean_pct")
                    n_obs = st_h.get("n_obs", 0)
                    parts.append(f"+{h}d: {mean_v:+.2f}% (n={n_obs})" if mean_v is not None else f"+{h}d: pending (n=0)")
                lines.append(f"  {s_lbl} (events={ec}): " + " | ".join(parts))
            context_sections.append("\n".join(lines))
        else:
            missing_notes.append(f"No historical news impact study available for {cname} ({sym}).")

    # --- D. Quoted Headline Interpretation (reuses utils.compute_sentiment_enhanced) ---
    if intent["quoted_headline"]:
        q_hl = intent["quoted_headline"]
        target_sym = companies[0]["ticker"] if companies else "TSLA"
        if allow_live_fetch:
            hl_res = compute_sentiment_enhanced(q_hl, target_sym)
            unc = compute_uncertainty_metrics(hl_res.get("probabilities") or {})
            retrieved_data["headline_analysis"] = {**hl_res, "uncertainty": unc, "headline": q_hl, "ticker": target_sym}
            cid = _add_citation(
                ctype="Headline Analysis",
                title=f"FinBERT analysis: {q_hl[:60]}",
                source="ProsusAI/finbert (local cached model)",
                timestamp=now_utc,
                freshness="Current Analysis",
            )
            context_sections.append(
                f"[{cid}] HEADLINE INTERPRETATION for {target_sym}: \"{q_hl}\"\n"
                f"  Label: {hl_res['label']} | Polarity: {hl_res['polarity']:+.3f} | Confidence: {hl_res['confidence']*100:.1f}%\n"
                f"  Probabilities: {hl_res.get('probabilities')} | Margin: {unc['margin']*100:.1f}% | "
                f"Entropy: {unc['normalized_entropy']:.3f}\n"
                f"  Relevance: {hl_res['relevance_score']*100:.1f}% ({hl_res.get('relevance_reason', '')})\n"
                f"  Reasoning: {hl_res['reason']}"
            )
        else:
            missing_notes.append("Live headline inference skipped in offline retrieval mode.")

    # --- E. Current Session Analysis & XAI (reuses explainability / session state) ---
    if current_analysis and (intent["wants_xai"] or not companies or (companies and current_analysis.get("ticker") == companies[0]["ticker"])):
        ca_res = current_analysis.get("result") or {}
        ca_sig = current_analysis.get("signal_result") or {}
        ca_hl = current_analysis.get("headline", "")
        ca_sym = current_analysis.get("ticker", "")
        unc = compute_uncertainty_metrics(ca_res.get("probabilities") or {})
        retrieved_data["current_analysis"] = {
            "ticker": ca_sym,
            "headline": ca_hl,
            "result": ca_res,
            "signal": ca_sig,
            "uncertainty": unc,
        }
        cid = _add_citation(
            ctype="Session Analysis",
            title=f"Active headline analysis ({ca_sym})",
            source="ProsusAI/finbert + explainability.py",
            timestamp="Current Session",
            freshness="Current Session",
        )
        section = (
            f"[{cid}] ACTIVE SESSION ANALYSIS — {ca_sym}: \"{ca_hl}\"\n"
            f"  Sentiment: {ca_res.get('category')} | Polarity: {ca_res.get('polarity', 0.0):+.3f} | "
            f"Confidence: {float(ca_res.get('confidence', 0.0))*100:.1f}% | "
            f"Probabilities: {ca_res.get('probabilities')}\n"
            f"  Uncertainty: {unc['certainty_band']} band, Top-2 margin {unc['margin']*100:.1f}%, "
            f"Normalized entropy {unc['normalized_entropy']:.3f}\n"
            f"  Company Relevance: {float(ca_res.get('relevance_score', 0.0))*100:.1f}% ({ca_res.get('relevance_reason', '')})\n"
            f"  Combined Signal: {ca_sig.get('signal', 'N/A')} (total {ca_sig.get('total_score', 0):+d}, "
            f"sentiment {ca_sig.get('sentiment_score', 0):+d}, technical {ca_sig.get('technical_score', 0):+d})"
        )
        xai_entry = (state.get("xai_cache") or {}).get(ca_hl.strip())
        if xai_entry and xai_entry.get("available"):
            pos_w = [(r["token"], r["delta_polarity"]) for r in xai_entry.get("top_positive", [])[:3]]
            neg_w = [(r["token"], r["delta_polarity"]) for r in xai_entry.get("top_negative", [])[:3]]
            faith = xai_entry.get("faithfulness") or {}
            section += (
                f"\n  Token Occlusion Attribution: top positive={pos_w}, top negative={neg_w}, "
                f"faithfulness drop={faith.get('comprehensiveness_prob_drop', 0.0)*100:+.1f} pp"
            )
        context_sections.append(section)

    # --- F. Model Evaluation Benchmark (reuses evaluation.py) ---
    if intent["wants_eval"]:
        ev_report = load_saved_evaluation_results()
        if ev_report:
            retrieved_data["evaluation"] = ev_report
            fb = ev_report["finbert"]
            bl = ev_report["keyword_baseline"]
            lat = ev_report["latency_ms"]
            cid = _add_citation(
                ctype="Model Evaluation",
                title=f"FinBERT Benchmark ({ev_report['dataset_name']}, n={ev_report['sample_count']})",
                source="evaluation_results.json (measured locally)",
                timestamp=str(ev_report.get("evaluated_at_utc", "Unknown")),
                freshness="Measured Benchmark",
            )
            context_sections.append(
                f"[{cid}] MEASURED MODEL EVALUATION ({ev_report['dataset_name']}, n={ev_report['sample_count']} curated headlines):\n"
                f"  FinBERT Accuracy: {fb['accuracy']*100:.2f}% | Macro F1: {fb['macro_f1']:.4f} | "
                f"ECE: {fb['ece']:.4f} | Brier: {fb['brier_score']:.4f} | Mean CPU Latency: {lat['mean']:.1f} ms\n"
                f"  Keyword Baseline Accuracy: {bl['accuracy']*100:.2f}% | Macro F1: {bl['macro_f1']:.4f}\n"
                f"  Errors: {ev_report['error_count']}/{ev_report['sample_count']} | Note: {ev_report['dataset_note']}"
            )
        else:
            missing_notes.append("Saved model evaluation results (evaluation_results.json) not found.")

    context_text = "\n\n".join(context_sections)
    return {
        "question": question,
        "generated_at_utc": now_utc,
        "companies": companies,
        "intent": intent,
        "citations": citations,
        "context_text": context_text,
        "missing_notes": missing_notes,
        "has_context": bool(context_sections),
        "retrieved_data": retrieved_data,
    }


# ---------------------------------------------------------------------------
# 3. LLM INTEGRATION (Gemini REST / OpenAI-Compatible REST / Grounded Fallback)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are the AI Financial Research Copilot inside Finance Impact Analyzer.
Follow these strict rules:
1. Answer ONLY using facts, numbers, headlines, and metrics in the provided [CONTEXT].
2. Cite sources inline using bracket numbers like [1], [2] matching the provided citations.
3. NEVER invent prices, percentages, news headlines, timestamps, or model accuracy.
4. If the requested information is missing from [CONTEXT], explicitly say it is unavailable.
5. Clearly distinguish historical data/associations from current/recent information and mention timestamps.
6. NEVER guarantee stock-price movements or provide personalized buy/sell recommendations.
7. Be concise, well-structured (bullet points or short sections), objective, and educational."""


def get_llm_status() -> dict[str, Any]:
    """Report which optional LLM provider is configured without exposing secrets."""
    if get_secret("GEMINI_API_KEY"):
        return {
            "configured": True,
            "provider": "Google Gemini",
            "model": get_secret("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        }
    if get_secret("OPENAI_API_KEY"):
        return {
            "configured": True,
            "provider": "OpenAI-Compatible",
            "model": get_secret("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
        }
    return {
        "configured": False,
        "provider": "Grounded Local Synthesizer (No LLM key set)",
        "model": "deterministic-rag",
    }


def _call_gemini_rest(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = LLM_TIMEOUT_SECONDS,
) -> tuple[str | None, str | None]:
    """Call Google Gemini REST ``generateContent`` endpoint with zero extra SDKs."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 429:
            return None, "Gemini API rate limit reached (HTTP 429)."
        if resp.status_code in {401, 403}:
            return None, "Gemini API authentication failed. Verify GEMINI_API_KEY."
        if resp.status_code >= 400:
            return None, f"Gemini API returned HTTP {resp.status_code}."
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None, "Gemini API returned no response candidates."
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            return None, "Gemini API returned an empty response."
        return text, None
    except requests.Timeout:
        return None, "Gemini API request timed out."
    except Exception as exc:
        logger.warning("Gemini API call failed: %s", exc)
        return None, "Could not reach Gemini API (network or response error)."


def _call_openai_rest(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_OPENAI_MODEL,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    timeout: int = LLM_TIMEOUT_SECONDS,
) -> tuple[str | None, str | None]:
    """Call OpenAI-compatible ``/chat/completions`` REST endpoint."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 900,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 429:
            return None, "OpenAI API rate limit reached (HTTP 429)."
        if resp.status_code in {401, 403}:
            return None, "OpenAI API authentication failed. Verify OPENAI_API_KEY."
        if resp.status_code >= 400:
            return None, f"OpenAI API returned HTTP {resp.status_code}."
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None, "OpenAI API returned no response choices."
        text = str((choices[0].get("message") or {}).get("content", "")).strip()
        if not text:
            return None, "OpenAI API returned an empty response."
        return text, None
    except requests.Timeout:
        return None, "OpenAI API request timed out."
    except Exception as exc:
        logger.warning("OpenAI API call failed: %s", exc)
        return None, "Could not reach OpenAI API (network or response error)."


# ---------------------------------------------------------------------------
# 4. DETERMINISTIC GROUNDED FALLBACK SYNTHESIZER (Zero Fake Data)
# ---------------------------------------------------------------------------

def build_grounded_fallback_answer(context: dict[str, Any]) -> str:
    """Build a crisp, strictly factual answer directly from retrieved project data."""
    intent = context["intent"]
    data = context["retrieved_data"]

    if intent["is_unsupported_advice"]:
        return (
            "I cannot guarantee stock-price movements, predict exact future prices, or "
            "provide personalized buy/sell recommendations.\n\n"
            "I *can* summarize verified news sentiment, historical price metrics, technical "
            "indicators (RSI, moving averages, volatility, drawdown), and past event-study "
            "associations so you can do your own research."
        )

    if not context["has_context"]:
        missing = " ".join(context["missing_notes"])
        return (
            "I could not find grounded project data matching your question. "
            f"{missing or 'Try naming a supported company or ticker (e.g., NVIDIA, AMD, Apple, Infosys, RELIANCE.NS), or run an analysis first.'}"
        )

    sections: list[str] = []

    # Stock comparison
    cmp_res = data.get("comparison")
    if cmp_res:
        corr_str = f"{cmp_res['correlation']:.3f}" if cmp_res["correlation"] is not None else "N/A"
        sections.append(
            f"**Date-Aligned Comparison (`{cmp_res['ticker_a']}` vs `{cmp_res['ticker_b']}`)** "
            f"*({cmp_res['start_date']} to {cmp_res['end_date']}, {cmp_res['overlap_days']} overlapping days)*:\n"
            f"- `{cmp_res['ticker_a']}` return: **{cmp_res['return_a_pct']:+.2f}%**\n"
            f"- `{cmp_res['ticker_b']}` return: **{cmp_res['return_b_pct']:+.2f}%**\n"
            f"- Return spread (`{cmp_res['ticker_a']} - {cmp_res['ticker_b']}`): **{cmp_res['spread_pct']:+.2f}%**\n"
            f"- Daily return correlation: **{corr_str}**"
        )

    # Individual stock technicals
    for sym, st_info in (data.get("stocks") or {}).items():
        cur = st_info["currency"]
        sections.append(
            f"**Stock & Technical Summary — `{sym}`** *(historical window {st_info['start_date']} to {st_info['last_date']})*:\n"
            f"- Latest close: **{cur}{st_info['latest_close']:.2f}** ({st_info['period_return_pct']:+.2f}% over {st_info['period']})\n"
            f"- MA20 / MA50: **{st_info['ma20']}** / **{st_info['ma50']}** · 20D Momentum: **{st_info['momentum_20d_pct']}%**\n"
            f"- RSI-14 (Wilder): **{st_info['rsi14']}** · Annual Volatility: **{st_info['annual_volatility_pct']:.2f}%** · "
            f"Sharpe: **{st_info['sharpe_ratio']:.2f}** · Max Drawdown: **{st_info['max_drawdown_pct']:.2f}%**"
        )

    # Retrieved financial news
    for sym, arts in (data.get("news") or {}).items():
        pos = sum(1 for a in arts if a.get("sentiment") == "Positive")
        neu = sum(1 for a in arts if a.get("sentiment") == "Neutral")
        neg = sum(1 for a in arts if a.get("sentiment") == "Negative")
        lines = [
            f"**Recent Retrieved News — `{sym}`** *(top {len(arts)} articles: {pos} Positive, {neu} Neutral, {neg} Negative)*:"
        ]
        for a in arts[:4]:
            lines.append(
                f"- **{a.get('sentiment', 'N/A')}** ({float(a.get('confidence', 0.0))*100:.0f}% conf, "
                f"{int(a.get('relevance_pct', 0))}% rel) — \"{a.get('headline', '')}\" "
                f"*({a.get('publisher', 'Unknown')}, {a.get('published_at', 'Unknown date')})*"
            )
        sections.append("\n".join(lines))

    # Historical event study
    study = data.get("historical_impact")
    if study and study.get("aggregation"):
        agg = study["aggregation"]
        by_s = agg.get("by_sentiment") or {}
        lines = [
            f"**Historical News Impact — `{study['resolved_ticker']}`** "
            f"*({agg['total_events']} eligible events; historical associations, not causation)*:"
        ]
        for s_lbl in ("Positive", "Neutral", "Negative"):
            hs = by_s.get(s_lbl, {}).get("horizons", {})
            ec = by_s.get(s_lbl, {}).get("event_count", 0)
            parts = []
            for h in EVENT_HORIZONS:
                mv = hs.get(h, {}).get("mean_pct")
                n_obs = hs.get(h, {}).get("n_obs", 0)
                parts.append(f"+{h}d: {mv:+.2f}% (n={n_obs})" if mv is not None else f"+{h}d: pending")
            lines.append(f"- **{s_lbl}** ({ec} events): " + " · ".join(parts))
        sections.append("\n".join(lines))

    # Quoted headline analysis
    hl = data.get("headline_analysis")
    if hl:
        unc = hl.get("uncertainty") or {}
        sections.append(
            f"**Headline Interpretation (`{hl['ticker']}`):**\n"
            f"- Sentiment: **{hl['label']}** (polarity `{hl['polarity']:+.3f}`, confidence `{hl['confidence']*100:.1f}%`)\n"
            f"- Uncertainty: {unc.get('certainty_band', 'N/A')} band · Top-2 margin `{unc.get('margin', 0.0)*100:.1f}%`\n"
            f"- Relevance: `{hl['relevance_score']*100:.1f}%` ({hl.get('relevance_reason', '')})\n"
            f"- Reasoning: {hl['reason']}"
        )

    # Current session analysis
    ca = data.get("current_analysis")
    if ca and not hl:
        r = ca["result"]
        sig = ca["signal"]
        unc = ca["uncertainty"]
        sections.append(
            f"**Active Session FinBERT Analysis (`{ca['ticker']}`):**\n"
            f"- Headline: \"{ca['headline']}\"\n"
            f"- Classification: **{r.get('category')}** · Polarity: `{float(r.get('polarity', 0.0)):+.3f}` · "
            f"Confidence: `{float(r.get('confidence', 0.0))*100:.1f}%` · Margin: `{unc.get('margin', 0.0)*100:.1f}%`\n"
            f"- Company Relevance: `{float(r.get('relevance_score', 0.0))*100:.1f}%` ({r.get('relevance_reason', '')})\n"
            f"- Combined Signal: **{sig.get('signal', 'N/A')}** (sentiment `{sig.get('sentiment_score', 0):+d}`, technical `{sig.get('technical_score', 0):+d}`)"
        )

    # Model evaluation
    ev = data.get("evaluation")
    if ev:
        fb = ev["finbert"]
        bl = ev["keyword_baseline"]
        lat = ev["latency_ms"]
        sections.append(
            f"**Measured FinBERT Evaluation** *({ev['dataset_name']}, n={ev['sample_count']} curated headlines, {ev['evaluated_at_utc']})*:\n"
            f"- Accuracy: **{fb['accuracy']*100:.2f}%** (vs. {bl['accuracy']*100:.2f}% keyword baseline)\n"
            f"- Macro F1: **{fb['macro_f1']:.4f}** (vs. {bl['macro_f1']:.4f} baseline)\n"
            f"- Calibration: ECE **{fb['ece']:.4f}** · Multi-class Brier **{fb['brier_score']:.4f}**\n"
            f"- Mean CPU Latency: **{lat['mean']:.1f} ms/headline** · Errors: **{ev['error_count']}/{ev['sample_count']}**"
        )

    if context["missing_notes"]:
        sections.append("*Unavailable / noted:* " + "; ".join(context["missing_notes"]))

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# 5. MAIN COPILOT ENTRYPOINT
# ---------------------------------------------------------------------------

def answer_research_question(
    question: str,
    chat_history: list[dict[str, Any]] | None = None,
    session_state_snapshot: dict[str, Any] | None = None,
    allow_live_fetch: bool = True,
    period: str = "6mo",
) -> dict[str, Any]:
    """End-to-end grounded RAG answer with optional Gemini/OpenAI synthesis."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        return {
            "answer": "Please enter a financial research question.",
            "mode": "validation",
            "provider": "none",
            "citations": [],
            "missing_notes": [],
            "warning": None,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    context = retrieve_project_context(
        question=cleaned_q,
        session_state_snapshot=session_state_snapshot,
        allow_live_fetch=allow_live_fetch,
        period=period,
    )

    # Financial safety guardrail: answer directly without wasting an LLM call
    if context["intent"]["is_unsupported_advice"]:
        return {
            "answer": build_grounded_fallback_answer(context),
            "mode": "safety_guardrail",
            "provider": "Local Safety Policy",
            "citations": context["citations"],
            "missing_notes": context["missing_notes"],
            "warning": None,
            "generated_at_utc": context["generated_at_utc"],
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    # Build grounded prompt with compact recent conversation context
    recent_turns = []
    for msg in (chat_history or [])[-4:]:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))[:350]
        recent_turns.append(f"{role.upper()}: {content}")
    history_block = "\n".join(recent_turns)

    prompt = (
        f"[TIMESTAMP]\n{context['generated_at_utc']}\n\n"
        f"[RECENT CONVERSATION]\n{history_block or 'None'}\n\n"
        f"[CONTEXT]\n{context['context_text'] or 'No matching project data retrieved.'}\n\n"
        f"[MISSING DATA NOTES]\n{'; '.join(context['missing_notes']) or 'None'}\n\n"
        f"[USER QUESTION]\n{cleaned_q}"
    )

    gemini_key = get_secret("GEMINI_API_KEY")
    openai_key = get_secret("OPENAI_API_KEY")
    llm_warning: str | None = None

    if gemini_key:
        model_name = get_secret("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        text, err = _call_gemini_rest(prompt, api_key=gemini_key, model=model_name)
        if text:
            return {
                "answer": text,
                "mode": "llm_rag",
                "provider": f"Google Gemini ({model_name})",
                "citations": context["citations"],
                "missing_notes": context["missing_notes"],
                "warning": None,
                "generated_at_utc": context["generated_at_utc"],
                "disclaimer": EDUCATIONAL_DISCLAIMER,
            }
        llm_warning = f"{err} Showing grounded summary directly from project data."
    elif openai_key:
        model_name = get_secret("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        base_url = get_secret("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        text, err = _call_openai_rest(prompt, api_key=openai_key, model=model_name, base_url=base_url)
        if text:
            return {
                "answer": text,
                "mode": "llm_rag",
                "provider": f"OpenAI-Compatible ({model_name})",
                "citations": context["citations"],
                "missing_notes": context["missing_notes"],
                "warning": None,
                "generated_at_utc": context["generated_at_utc"],
                "disclaimer": EDUCATIONAL_DISCLAIMER,
            }
        llm_warning = f"{err} Showing grounded summary directly from project data."
    else:
        llm_warning = (
            "No LLM API key configured (optional `GEMINI_API_KEY` or `OPENAI_API_KEY`). "
            "Showing grounded response generated directly from live project modules."
        )

    return {
        "answer": build_grounded_fallback_answer(context),
        "mode": "grounded_fallback",
        "provider": "Grounded Local Synthesizer",
        "citations": context["citations"],
        "missing_notes": context["missing_notes"],
        "warning": llm_warning,
        "generated_at_utc": context["generated_at_utc"],
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


__all__ = [
    "EDUCATIONAL_DISCLAIMER",
    "SUGGESTED_QUESTIONS",
    "answer_research_question",
    "build_grounded_fallback_answer",
    "classify_question_intent",
    "extract_companies_from_question",
    "get_llm_status",
    "retrieve_project_context",
]
