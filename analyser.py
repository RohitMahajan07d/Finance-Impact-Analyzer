"""Headline impact orchestration layer for Finance Impact Analyzer.

Phase 1 optimizations:
- Single shared FinBERT model instance (delegates to ``utils.get_finbert_model``).
- Cross-platform ``news.csv`` path resolution.
- Lazy sentiment scoring of only the top matched historical headlines rather
  than running FinBERT over all 1,499 rows during cold start (dramatically
  reduces startup time and RAM on Streamlit Community Cloud).
- Consistent return schema prepared for future phases (Explainable AI,
  live news ingestion, historical impact analysis, research assistant).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import streamlit as st

from utils import (
    DEFAULT_NEWS_PATH,
    compute_similarity,
    compute_sentiment_enhanced,
    get_company_display_name,
    get_currency_symbol,
    get_finbert_model,
    load_data,
    score_headlines_batch,
    validate_and_correct_ticker,
)

logger = logging.getLogger(__name__)

EMPTY_MATCHED_COLUMNS = ["Date", "Headline", "sentiment", "similarity"]


def _empty_matched_df() -> pd.DataFrame:
    return pd.DataFrame(columns=EMPTY_MATCHED_COLUMNS)


def load_finbert_model():
    """Backward-compatible alias pointing to the single cached FinBERT loader."""
    return get_finbert_model()


@st.cache_data(show_spinner=False)
def _load_news_csv_cached(path_str: str) -> pd.DataFrame:
    """Load and cache raw historical news CSV without eager FinBERT scoring."""
    return load_data(path_str)


def load_news_data() -> pd.DataFrame | None:
    """Load historical news data safely without poisoning the cache on failure."""
    try:
        news_df = _load_news_csv_cached(str(DEFAULT_NEWS_PATH))
        if news_df is None or news_df.empty:
            logger.warning("Historical news dataset is empty or could not be loaded.")
            return None
        return news_df.copy()
    except Exception as exc:
        logger.exception("Error loading news data: %s", exc)
        return None


def _attach_matched_sentiments(matched_df: pd.DataFrame, has_precomputed: bool) -> pd.DataFrame:
    """Score only the matched top-N headlines with FinBERT when not precomputed."""
    if matched_df is None or matched_df.empty:
        return _empty_matched_df()

    top_df = matched_df.copy()
    if not has_precomputed:
        scores = score_headlines_batch(top_df["Headline"].fillna("").tolist(), batch_size=8)
        top_df["sentiment"] = scores
    elif "sentiment" not in top_df.columns:
        top_df["sentiment"] = 0.0

    for col in EMPTY_MATCHED_COLUMNS:
        if col not in top_df.columns:
            top_df[col] = "N/A" if col == "Date" else 0.0

    return top_df[EMPTY_MATCHED_COLUMNS].reset_index(drop=True)


def analyze_headline(
    headline: str,
    ticker: str = "TSLA",
    use_enhanced: bool = True,
    top_n_matches: int = 3,
) -> dict[str, Any]:
    """Analyze a news headline using FinBERT, context checks, and TF-IDF matching.

    Args:
        headline: Financial news headline to evaluate.
        ticker: Stock ticker symbol OR company name (e.g., ``"Apple"``, ``"NVIDIA"``,
            ``"TSLA"``, ``"Infosys"``, ``"RELIANCE.NS"``).
        use_enhanced: Retained for backward compatibility.
        top_n_matches: Number of similar historical headlines to return.

    Returns:
        Structured dictionary containing sentiment category, calibrated polarity,
        confidence, probabilities, relevance, warnings, jargon, resolved ticker
        metadata, and similar historical headlines.
    """
    resolved_ticker, market = validate_and_correct_ticker(ticker)
    effective_ticker = resolved_ticker or (ticker.strip().upper() if isinstance(ticker, str) else "")
    currency = get_currency_symbol(effective_ticker)
    company_name = get_company_display_name(effective_ticker, ticker if isinstance(ticker, str) else None)

    if not headline or not isinstance(headline, str) or not headline.strip():
        return {
            "category": "NEUTRAL",
            "polarity": 0.0,
            "impact": "Invalid headline provided",
            "confidence": 0.0,
            "relevance_score": 0.0,
            "relevance_reason": "No valid headline provided",
            "is_relevant": False,
            "reason": "No valid headline to analyze",
            "raw_sentiment": "NEUTRAL",
            "raw_model_label": "NEUTRAL",
            "jargon_sentiment": "NEUTRAL",
            "matched": _empty_matched_df(),
            "warnings": [],
            "jargon_detected": [],
            "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
            "resolved_ticker": effective_ticker,
            "company_name": company_name,
            "market": market or "Unknown",
            "currency": currency,
        }

    try:
        sentiment_result = compute_sentiment_enhanced(
            headline,
            effective_ticker or ticker,
            use_finbert=use_enhanced,
        )

        category = sentiment_result["label"]
        polarity = sentiment_result["polarity"]
        confidence = sentiment_result["confidence"]
        relevance_score = sentiment_result["relevance_score"]
        is_relevant = sentiment_result["is_relevant"]
        reason = sentiment_result["reason"]
        is_comparison = sentiment_result.get("is_comparison", False)
        temporal_warning = sentiment_result.get("temporal_warning", "")
        jargon_detected = sentiment_result.get("jargon_detected", [])
        probabilities = sentiment_result.get(
            "probabilities",
            {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
        )

        ticker_display = effective_ticker.split(".")[0] if "." in effective_ticker else effective_ticker

        impact_messages = {
            "STRONG_POSITIVE": (
                f"Strong Positive ({confidence:.2f} confidence) - "
                f"Significant upside catalyst possible for {ticker_display}"
            ),
            "POSITIVE": (
                f"Positive ({confidence:.2f} confidence) - "
                f"Moderately supportive signal for {ticker_display}"
            ),
            "NEUTRAL": (
                f"Neutral/Minimal Impact ({confidence:.2f} confidence) - "
                f"Limited direct price impact expected for {ticker_display}"
            ),
            "NEGATIVE": (
                f"Negative ({confidence:.2f} confidence) - "
                f"Moderately adverse signal for {ticker_display}"
            ),
            "STRONG_NEGATIVE": (
                f"Strong Negative ({confidence:.2f} confidence) - "
                f"Significant downside risk possible for {ticker_display}"
            ),
        }

        impact = impact_messages.get(category, "Neutral/Minimal Impact")
        if is_comparison:
            impact = f"{impact} (Comparative analysis from {ticker_display} perspective)"
        if not is_relevant:
            impact = f"Neutral - Headline has limited direct relevance to {ticker_display}"

        warnings: list[str] = []
        if temporal_warning:
            warnings.append(temporal_warning)
        if is_comparison:
            warnings.append("Multi-company comparison detected")

        # Retrieve top similar historical headlines & lazily score ONLY top matches
        news_df = load_news_data()
        if news_df is not None and not news_df.empty:
            has_precomputed = "sentiment" in news_df.columns
            raw_matched = compute_similarity(news_df, headline, top_n=top_n_matches)
            matched = _attach_matched_sentiments(raw_matched, has_precomputed=has_precomputed)
        else:
            matched = _empty_matched_df()

        return {
            "category": category,
            "polarity": polarity,
            "impact": impact,
            "confidence": confidence,
            "relevance_score": relevance_score,
            "relevance_reason": sentiment_result.get("relevance_reason", ""),
            "is_relevant": is_relevant,
            "reason": reason,
            "raw_sentiment": sentiment_result.get("raw_sentiment", "NEUTRAL"),
            "raw_model_label": sentiment_result.get("raw_model_label", "NEUTRAL"),
            "jargon_sentiment": sentiment_result.get("jargon_sentiment", "NEUTRAL"),
            "matched": matched,
            "warnings": warnings,
            "jargon_detected": jargon_detected,
            "probabilities": probabilities,
            "resolved_ticker": effective_ticker,
            "company_name": company_name,
            "market": market or "US/International",
            "currency": currency,
        }
    except Exception as exc:
        logger.exception("Error in analyze_headline: %s", exc)
        return {
            "category": "NEUTRAL",
            "polarity": 0.0,
            "impact": "Analysis could not be completed due to an unexpected error.",
            "confidence": 0.0,
            "relevance_score": 0.0,
            "relevance_reason": "Analysis error occurred",
            "is_relevant": False,
            "reason": "Analysis failed unexpectedly. Please verify your inputs and retry.",
            "raw_sentiment": "ERROR",
            "raw_model_label": "ERROR",
            "jargon_sentiment": "NEUTRAL",
            "matched": _empty_matched_df(),
            "warnings": ["Analysis error occurred"],
            "jargon_detected": [],
            "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
            "resolved_ticker": effective_ticker,
            "company_name": company_name,
            "market": market or "Unknown",
            "currency": currency,
        }


def analyze_headline_legacy(headline: str) -> dict[str, Any]:
    """DEPRECATED: Backward-compatible wrapper around ``analyze_headline``."""
    result = analyze_headline(headline, ticker="TSLA", use_enhanced=True)
    return {
        "polarity": result["polarity"],
        "impact": result["impact"],
        "matched": result["matched"],
    }
