"""Finance Impact Analyzer — Streamlit application entrypoint.

Phase 1 stabilization:
- Public demo access (no login gate required).
- Company-name-to-ticker conversion (e.g., NVIDIA -> NVDA, Apple -> AAPL).
- Calibrated ProsusAI/FinBERT sentiment with relevance & jargon safeguards.
- Responsive container sizing via ``width="stretch"/"content"``.
- Date-aligned benchmark comparisons & safe technical indicator calculations.
- Currency-aware price formatting, XSS/CSV sanitization, and clean error handling.
- Modular architecture ready for Phases 2-7 (Explainable AI, live news,
  historical impact analysis, research assistant, UI redesign, deployment).
"""

from __future__ import annotations

import html
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import json

from analyser import analyze_headline
from evaluation import (
    DEFAULT_EVAL_RESULTS_PATH,
    evaluate_model,
    load_evaluation_dataset,
    load_saved_evaluation_results,
)
from explainability import (
    compute_uncertainty_metrics,
    explain_headline_cached,
)
from historical_impact import (
    DEFAULT_MIN_RELEVANCE_PCT,
    EVENT_HORIZONS,
    run_historical_impact_study,
)
from live_news import (
    HIGH_RELEVANCE_THRESHOLD,
    fetch_live_news_cached,
    filter_live_news_articles,
)
from ui_theme import (
    build_theme_css,
    get_plotly_theme as _get_design_plotly_theme,
    render_brand_header,
    render_empty_state,
    render_history_card,
)
from research_copilot import (
    EDUCATIONAL_DISCLAIMER,
    SUGGESTED_QUESTIONS,
    answer_research_question,
    get_llm_status,
)
from utils import (
    _compute_rsi_series,
    compute_financial_signal,
    get_company_display_name,
    get_currency_symbol,
    get_stock_data_with_meta,
    validate_and_correct_ticker,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PAGE CONFIG & SESSION STATE
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Finance Impact Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("theme", "light")
st.session_state.setdefault("analysis_history", [])
st.session_state.setdefault("current_analysis", None)
st.session_state.setdefault("xai_cache", {})
st.session_state.setdefault("custom_eval_result", None)
st.session_state.setdefault("live_news_result", None)
st.session_state.setdefault("live_news_refresh_token", 0)
st.session_state.setdefault("live_news_history_pool", {})
st.session_state.setdefault("historical_impact_study", None)
st.session_state.setdefault("historical_impact_refresh_token", 0)
st.session_state.setdefault("copilot_messages", [])
st.session_state.setdefault("copilot_pending_prompt", None)


# ---------------------------------------------------------------------------
# HELPERS (Theme, Formatting, Sanitization, Calculations)
# ---------------------------------------------------------------------------

def toggle_theme() -> None:
    st.session_state["theme"] = "dark" if st.session_state["theme"] == "light" else "light"


def format_price(value: float, currency: str = "$") -> str:
    """Format a price with the resolved market currency symbol."""
    return f"{currency}{value:,.2f}"


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula-injection prefixes on string cells."""
    safe_df = df.copy()
    dangerous_prefixes = ("=", "+", "-", "@", "\t", "\r")
    for col in safe_df.columns:
        if safe_df[col].dtype == "object" or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(
                lambda val: f"'{val}"
                if isinstance(val, str) and val.startswith(dangerous_prefixes)
                else val
            )
    return safe_df


def compute_rsi_wilder(close_series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder's RSI-14 safely (delegates to shared utils helper)."""
    return _compute_rsi_series(close_series, window=window)


def align_comparison_data(
    primary_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join primary and benchmark series on normalized calendar Date."""
    left = primary_df[["Date", "Close"]].copy()
    right = benchmark_df[["Date", "Close"]].copy()

    left["Date"] = pd.to_datetime(left["Date"], errors="coerce").dt.normalize()
    right["Date"] = pd.to_datetime(right["Date"], errors="coerce").dt.normalize()

    left = left.dropna(subset=["Date", "Close"]).drop_duplicates(subset=["Date"], keep="last")
    right = right.dropna(subset=["Date", "Close"]).drop_duplicates(subset=["Date"], keep="last")

    merged = (
        pd.merge(
            left.rename(columns={"Close": "Primary_Close"}),
            right.rename(columns={"Close": "Benchmark_Close"}),
            on="Date",
            how="inner",
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return merged


def get_theme_css() -> str:
    """Return unified FinTech SaaS CSS from ui_theme.py."""
    return build_theme_css(st.session_state["theme"])


def get_plotly_theme() -> dict[str, str]:
    """Return consistent Plotly theme tokens from ui_theme.py."""
    return _get_design_plotly_theme(st.session_state["theme"])


def get_category_info(category: str) -> dict[str, str]:
    """Map 5-tier FinBERT sentiment classification to display labels and styles.

    Note: News sentiment labels are kept strictly distinct from the combined
    ``Strong Buy`` / ``Buy`` / ``Hold`` / ``Sell`` / ``Strong Sell`` signal,
    which requires real technical confirmation.
    """
    category_map = {
        "STRONG_POSITIVE": {
            "class": "strong-positive-impact",
            "icon": "Strong Positive",
            "description": "High-confidence bullish news sentiment",
        },
        "POSITIVE": {
            "class": "positive-impact",
            "icon": "Positive",
            "description": "Moderately supportive news sentiment",
        },
        "NEUTRAL": {
            "class": "neutral-impact",
            "icon": "Neutral",
            "description": "Balanced, mixed, or low-relevance news signal",
        },
        "NEGATIVE": {
            "class": "negative-impact",
            "icon": "Negative",
            "description": "Moderately adverse news sentiment",
        },
        "STRONG_NEGATIVE": {
            "class": "strong-negative-impact",
            "icon": "Strong Negative",
            "description": "High-confidence bearish news sentiment",
        },
    }
    return category_map.get(category, category_map["NEUTRAL"])


def get_signal_color(signal: str) -> str:
    colors = {
        "Strong Buy": "#10b981",
        "Buy": "#34d399",
        "Hold": "#f59e0b",
        "Sell": "#f87171",
        "Strong Sell": "#ef4444",
    }
    return colors.get(signal, "#f59e0b")


def render_probability_bar(label: str, prob: float, fill_class: str) -> str:
    pct = max(0.0, min(100.0, float(prob) * 100.0))
    return (
        f'<div class="prob-row">'
        f'<div class="prob-label"><span>{html.escape(label)}</span>'
        f'<strong>{pct:.1f}%</strong></div>'
        f'<div class="prob-track">'
        f'<div class="{fill_class}" style="width:{pct:.1f}%"></div>'
        f"</div></div>"
    )


st.markdown(get_theme_css(), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SIDEBAR (Theme toggle rendered first; history/export rendered AFTER analysis
# runs so every successful analysis appears immediately on the same rerun!)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(":material/tune: **Settings**")

    is_light = st.session_state["theme"] == "light"
    theme_label = "Switch to Dark Mode" if is_light else "Switch to Light Mode"
    theme_icon = ":material/dark_mode:" if is_light else ":material/light_mode:"
    if st.button(theme_label, icon=theme_icon, width="stretch", key="theme_toggle"):
        toggle_theme()
        st.rerun()

    st.divider()
    sidebar_history_slot = st.container()
    st.divider()

    with st.expander("About This Application"):
        st.markdown(
            """
            **Finance Impact Analyzer**  
            **Owner & Lead Developer:** Rohit Mahajan  
            **Edition:** Stabilized Public Portfolio Demo  

            **Capabilities:**
            - AI sentiment analysis powered by `ProsusAI/finbert`
            - Company-name-to-ticker resolution (US & NSE India)
            - 5-tier sentiment + separate relevance & confidence scoring
            - Combined `Strong Buy`–`Strong Sell` signal with conflict detection
            - Live Yahoo Finance data, technical indicators & risk metrics
            - Date-aligned benchmark comparison & CSV exports
            - Light/Dark mode & live session history tracking
            """
        )

# ---------------------------------------------------------------------------
# HEADER & NAVIGATION (Public FinTech SaaS shell — no login required)
# ---------------------------------------------------------------------------

_llm_info = get_llm_status()
_llm_pill = "Gemini RAG" if "Gemini" in _llm_info["provider"] else ("OpenAI RAG" if "OpenAI" in _llm_info["provider"] else "Local RAG")
_current_ws = st.session_state.get("workspace_section") or "Headline & Stock Analyzer"
st.markdown(
    render_brand_header(_current_ws, st.session_state["theme"], _llm_pill),
    unsafe_allow_html=True,
)

def render_sidebar_history(slot) -> None:
    """Populate sidebar Recent Analyses & CSV export slot."""
    with slot:
        st.markdown(":material/history: **Recent Analyses**")
        history_items = st.session_state["analysis_history"]
        if history_items:
            st.caption(f"{len(history_items)} saved in this session (showing latest 5)")
            for hist in history_items[:5]:
                h_company = hist.get("company_name") or get_company_display_name(hist.get("ticker"))
                h_ticker = hist.get("ticker", "N/A")
                h_sentiment = str(hist.get("sentiment") or hist.get("category", "NEUTRAL"))
                h_sentiment_label = h_sentiment.replace("_", " ").title()
                h_score = float(hist.get("score", hist.get("polarity", 0.0)))
                h_signal = str(hist.get("signal", "Hold"))
                h_time = str(hist.get("timestamp", ""))
                preview = str(hist.get("headline", ""))
                if len(preview) > 85:
                    preview = preview[:85].rstrip() + "..."

                st.markdown(
                    render_history_card(
                        company_name=h_company,
                        ticker=h_ticker,
                        sentiment_label=h_sentiment_label,
                        sentiment_raw=h_sentiment,
                        score=h_score,
                        signal=h_signal,
                        timestamp=h_time,
                        headline_preview=preview,
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown(":material/download: **Export Data**")
            export_cols = [
                "timestamp",
                "company_name",
                "ticker",
                "sentiment",
                "score",
                "signal",
                "confidence",
                "relevance_score",
                "is_relevant",
                "headline",
                "impact",
            ]
            df_history_raw = pd.DataFrame(history_items)
            ordered_cols = [c for c in export_cols if c in df_history_raw.columns] + [
                c for c in df_history_raw.columns if c not in export_cols
            ]
            df_history = sanitize_csv_dataframe(df_history_raw[ordered_cols])
            csv_bytes = df_history.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download History CSV",
                icon=":material/download:",
                data=csv_bytes,
                file_name=f"analysis_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
                key="download_history_csv",
            )
        else:
            st.markdown(
                render_empty_state(
                    "No analysis history yet",
                    "Run a headline analysis to save results here and unlock CSV export.",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(":material/download: **Export Data**")
            st.caption("Available after your first analysis.")


def render_live_news_section() -> None:
    """Render the dedicated Live Financial News search & FinBERT sentiment feed."""
    st.markdown('<p class="section-header">Live Financial News</p>', unsafe_allow_html=True)
    st.caption(
        "Search US or Indian companies/tickers to retrieve real-time headlines and "
        "automatically score each article with the shared cached ProsusAI/FinBERT model."
    )

    provider_labels = {
        "Auto (Yahoo + RSS)": "auto",
        "Yahoo Finance": "yahoo",
        "Google News RSS": "rss",
        "Finnhub API (requires key)": "finnhub",
    }

    s1, s2, s3 = st.columns([4, 2.5, 1.5])
    with s1:
        news_query = st.text_input(
            "Search Company or Ticker",
            value="NVIDIA",
            placeholder="e.g., NVIDIA, Apple, Tesla, Infosys, Reliance, RELIANCE.NS",
            key="live_news_query",
        ).strip()
    with s2:
        selected_provider_label = st.selectbox(
            "News Provider",
            options=list(provider_labels.keys()),
            index=0,
            help="Auto uses optional Finnhub (if configured), Yahoo Finance, and Google News RSS fallback.",
            key="live_news_provider",
        )
    with s3:
        max_articles = st.selectbox(
            "Max Articles",
            options=[6, 10, 12, 16],
            index=2,
            key="live_news_max",
        )

    btn_col1, btn_col2, _ = st.columns([1.4, 1.4, 5.2])
    with btn_col1:
        fetch_clicked = st.button(
            "Fetch Live News",
            icon=":material/newspaper:",
            type="primary",
            width="stretch",
            key="fetch_live_news_btn",
        )
    with btn_col2:
        refresh_clicked = st.button(
            "Refresh News",
            icon=":material/refresh:",
            width="stretch",
            key="refresh_live_news_btn",
        )

    provider_mode = provider_labels[selected_provider_label]

    if fetch_clicked or refresh_clicked:
        if not news_query:
            st.warning("Please enter a company name or stock ticker to search live news.")
        else:
            if refresh_clicked:
                st.session_state["live_news_refresh_token"] += 1
            with st.spinner(f"Fetching latest financial news and running FinBERT for {news_query}..."):
                news_bundle = fetch_live_news_cached(
                    company_query=news_query,
                    provider_mode=provider_mode,
                    max_articles=int(max_articles),
                    refresh_token=st.session_state["live_news_refresh_token"],
                )
                st.session_state["live_news_result"] = news_bundle
                # Persist real fetched articles in session pool for Phase 4 event study
                if news_bundle.get("ok") and news_bundle.get("resolved_ticker"):
                    pool_key = news_bundle["resolved_ticker"]
                    existing_pool = st.session_state["live_news_history_pool"].get(pool_key, [])
                    st.session_state["live_news_history_pool"][pool_key] = (
                        existing_pool + list(news_bundle.get("articles") or [])
                    )

    bundle = st.session_state.get("live_news_result")
    if not bundle:
        st.info(
            "Enter a company name or ticker above (for example **NVIDIA**, **Apple**, "
            "**Infosys**, or **RELIANCE.NS**) and click **Fetch Live News**."
        )
        return

    if not bundle.get("ok"):
        for err in bundle.get("errors") or ["Unable to fetch news for this query."]:
            st.error(err)
        return

    # Header identity banner
    r_company = bundle.get("company_name") or ""
    r_ticker = bundle.get("resolved_ticker") or ""
    r_market = bundle.get("market") or ""
    providers_used = ", ".join(bundle.get("providers_used") or []) or "None"
    fetched_at = bundle.get("fetched_at_utc") or ""

    st.markdown(
        f"**{html.escape(r_company)}** (`{html.escape(r_ticker)}` · {html.escape(r_market)})  \n"
        f"<span class='history-meta'>Sources: {html.escape(providers_used)} · Updated: {html.escape(fetched_at)}</span>",
        unsafe_allow_html=True,
    )

    for err in bundle.get("errors") or []:
        st.warning(err)

    articles = bundle.get("articles") or []
    if not articles:
        st.info(
            f"No live financial news articles were returned for **{r_company} ({r_ticker})**. "
            "Try another provider (such as **Google News RSS**) or click **Refresh News**."
        )
        return

    # Summary KPI strip
    summary = bundle.get("summary") or {}
    counts = summary.get("counts") or {"Positive": 0, "Neutral": 0, "Negative": 0}
    hr_total = int(summary.get("highly_relevant_count", sum(1 for a in articles if a.get("is_highly_relevant"))))
    avg_rel = float(summary.get("avg_relevance_pct", 0.0))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("Articles", summary.get("total", len(articles)))
    with k2:
        st.metric("Highly Relevant", hr_total, help=f"Articles scoring ≥ {HIGH_RELEVANCE_THRESHOLD}% relevance")
    with k3:
        st.metric("Positive", counts.get("Positive", 0))
    with k4:
        st.metric("Neutral", counts.get("Neutral", 0))
    with k5:
        st.metric("Negative", counts.get("Negative", 0))
    with k6:
        st.metric("Avg Polarity", f"{float(summary.get('avg_polarity', 0.0)):+.3f}")

    # Combined filters: Sentiment pills + Highly Relevant Only toggle
    f_col1, f_col2 = st.columns([2.2, 1.3], vertical_alignment="bottom")
    with f_col1:
        selected_sentiments = st.pills(
            "Filter by sentiment",
            options=["Positive", "Neutral", "Negative"],
            selection_mode="multi",
            default=["Positive", "Neutral", "Negative"],
            key="live_news_sentiment_filter",
        )
    with f_col2:
        highly_relevant_only = st.toggle(
            f"Highly Relevant Only (≥ {HIGH_RELEVANCE_THRESHOLD}%)",
            value=False,
            help="Show only articles strongly focused on the searched company and exclude unrelated/incidental mentions.",
            key="live_news_highly_relevant_only",
        )

    filtered = filter_live_news_articles(
        articles,
        sentiments=selected_sentiments,
        highly_relevant_only=highly_relevant_only,
    )

    if not filtered:
        if highly_relevant_only and hr_total == 0:
            st.info(
                f"No articles scored ≥ {HIGH_RELEVANCE_THRESHOLD}% relevance for **{r_company} ({r_ticker})**. "
                "Turn off **Highly Relevant Only** to inspect broader/incidental mentions, or try **Google News RSS**."
            )
        else:
            st.info(
                "No articles match the current sentiment and relevance filters. "
                "Adjust the filters above or click **Refresh News**."
            )
        return

    st.caption(
        f"Showing {len(filtered)} of {len(articles)} live articles "
        f"(avg relevance: {avg_rel:.0f}% · sorted by relevance, then newest)"
    )

    badge_classes = {
        "Positive": "sent-pos",
        "Neutral": "sent-neu",
        "Negative": "sent-neg",
    }
    rel_badge_classes = {
        "High": ("rel-high", "rel-fill-high"),
        "Medium": ("rel-med", "rel-fill-med"),
        "Incidental": ("rel-inc", "rel-fill-inc"),
        "Low": ("rel-low", "rel-fill-low"),
    }

    for art in filtered:
        sent = str(art.get("sentiment", "Unavailable"))
        badge_cls = badge_classes.get(sent, "sent-na")
        conf_pct = float(art.get("confidence", 0.0)) * 100.0
        pol = float(art.get("polarity", 0.0))
        probs = art.get("probabilities") or {}
        p_pos = float(probs.get("positive", 0.0))
        p_neu = float(probs.get("neutral", 0.0))
        p_neg = float(probs.get("negative", 0.0))

        rel_pct = int(art.get("relevance_pct", 0))
        rel_tier = str(art.get("relevance_tier", "Low"))
        rel_reason = str(art.get("relevance_reason", ""))
        rel_badge_cls, rel_fill_cls = rel_badge_classes.get(rel_tier, ("rel-low", "rel-fill-low"))

        safe_title = html.escape(str(art.get("headline", "")))
        safe_pub = html.escape(str(art.get("publisher", "Unknown Publisher")))
        safe_date = html.escape(str(art.get("published_at", "Unknown date")))
        safe_src = html.escape(str(art.get("source", "")))
        safe_rel_reason = html.escape(rel_reason)
        raw_url = str(art.get("url", "")).strip()

        link_html = ""
        if raw_url.startswith(("http://", "https://")):
            safe_url = html.escape(raw_url, quote=True)
            link_html = (
                f'<a class="news-card-link" href="{safe_url}" '
                f'target="_blank" rel="noopener noreferrer">'
                f"Read original article &nearr;</a>"
            )

        rel_bar_html = render_probability_bar(
            f"Company Relevance ({rel_tier})", rel_pct / 100.0, rel_fill_cls
        )
        bars_html = (
            render_probability_bar("Positive", p_pos, "prob-fill-pos")
            + render_probability_bar("Neutral", p_neu, "prob-fill-neu")
            + render_probability_bar("Negative", p_neg, "prob-fill-neg")
        )

        st.markdown(
            f"""
            <div class="news-card">
                <div class="news-card-title">{safe_title}</div>
                <div class="news-card-meta">
                    <strong>{safe_pub}</strong> &middot; {safe_date}
                    <span class="source-pill">{safe_src}</span>
                </div>
                <div style="margin-bottom:0.4rem;">
                    <span class="sent-badge {badge_cls}">{html.escape(sent)}</span>
                    <span class="rel-badge {rel_badge_cls}">Relevance: {rel_pct}% ({html.escape(rel_tier)})</span>
                    <span class="history-meta">FinBERT Confidence: <strong>{conf_pct:.1f}%</strong> &middot; Polarity: <strong>{pol:+.3f}</strong></span>
                </div>
                <div class="news-reason">{safe_rel_reason}</div>
                {rel_bar_html}
                <div style="margin-top:0.5rem;">{bars_html}</div>
                <div style="margin-top:0.55rem;">{link_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_historical_impact_section() -> None:
    """Render Phase 4: Historical News Impact Analysis (event-study dashboard)."""
    st.markdown('<p class="section-header">Historical News Impact Analysis</p>', unsafe_allow_html=True)
    st.caption(
        "Event-study analysis of observed stock price returns after real, relevant financial news "
        "(1, 3, 5, and 10 trading days). Aligns UTC timestamps to exchange trading sessions "
        "(US ET / India IST) to prevent look-ahead bias."
    )

    c1, c2, c3 = st.columns([3.5, 1.8, 1.8])
    with c1:
        hi_query = st.text_input(
            "Company Name or Stock Ticker",
            value="Infosys",
            placeholder="e.g., NVIDIA, Apple, Tesla, Infosys, RELIANCE.NS",
            key="hi_company_query",
        ).strip()
    with c2:
        hi_period = st.selectbox(
            "Stock History Window",
            options=["3mo", "6mo", "1y", "2y"],
            index=1,
            key="hi_period",
        )
    with c3:
        hi_min_rel = st.selectbox(
            "Min Relevance",
            options=[40, 70],
            format_func=lambda v: f"≥ {v}% ({'High only' if v >= 70 else 'Med + High'})",
            index=0,
            key="hi_min_rel",
        )

    b1, b2, _ = st.columns([1.8, 1.4, 4.8])
    with b1:
        run_study = st.button(
            "Analyze Historical Impact",
            icon=":material/query_stats:",
            type="primary",
            width="stretch",
            key="run_hi_btn",
        )
    with b2:
        refresh_study = st.button(
            "Refresh Events",
            icon=":material/refresh:",
            width="stretch",
            key="refresh_hi_btn",
        )

    if run_study or refresh_study:
        if not hi_query:
            st.warning("Please enter a company name or ticker symbol.")
        else:
            if refresh_study:
                st.session_state["historical_impact_refresh_token"] += 1
            resolved_q, _ = validate_and_correct_ticker(hi_query)
            pool_articles = (
                st.session_state["live_news_history_pool"].get(resolved_q, [])
                if resolved_q
                else []
            )
            with st.spinner(
                f"Aligning real news events with trading sessions and computing returns for {hi_query}..."
            ):
                study = run_historical_impact_study(
                    company_query=hi_query,
                    existing_articles=pool_articles,
                    min_relevance_pct=int(hi_min_rel),
                    period=hi_period,
                    max_articles=20,
                    refresh_token=st.session_state["historical_impact_refresh_token"],
                    fetch_live=True,
                )
                st.session_state["historical_impact_study"] = study

    study = st.session_state.get("historical_impact_study")
    if not study:
        st.info(
            "Enter a US or Indian company (e.g., **Infosys**, **NVIDIA**, **Apple**, **RELIANCE.NS**) "
            "and click **Analyze Historical Impact** to evaluate post-news price associations. "
            "Any relevant articles already fetched in **Live Financial News** for the same company "
            "are automatically reused."
        )
        return

    if not study.get("ok"):
        st.error(study.get("error", "Could not run historical news impact study."))
        return

    r_company = study["company_name"]
    r_ticker = study["resolved_ticker"]
    r_market = study["market"]
    currency = study["currency"]
    events = study.get("events") or []
    agg = study.get("aggregation") or {}

    st.markdown(
        f"**{html.escape(r_company)}** (`{html.escape(r_ticker)}` · {html.escape(r_market)})  \n"
        f"<span class='history-meta'>"
        f"Eligible news: {study['eligible_count']} of {study['total_pool_count']} deduplicated articles "
        f"(≥ {study['min_relevance_pct']}% relevance) · "
        f"Trading sessions loaded: {study['stock_points']} ({study['period']})"
        f"</span>",
        unsafe_allow_html=True,
    )
    st.info(
        "**Association Disclosure:** Historical returns measure observed price movements after "
        "news publication and **do not** prove the headline caused the move. "
        "Recent articles may have pending longer-horizon returns."
    )

    for w in study.get("warnings") or []:
        st.warning(w)

    if not events:
        st.info(
            f"No eligible historical news events (with valid timestamps and ≥ {study['min_relevance_pct']}% "
            f"relevance) were found for **{r_company} ({r_ticker})**. "
            "Lower **Min Relevance** to 40%, fetch articles in **Live Financial News**, or try **Refresh Events**."
        )
        return

    theme = get_plotly_theme()

    # ---------------- MULTI-EVENT AGGREGATION ----------------
    st.markdown("#### Multi-Event Comparison: Positive vs. Neutral vs. Negative News")
    by_sent = agg.get("by_sentiment") or {}
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Events Analyzed", agg.get("total_events", 0))
    with m2:
        st.metric("Positive Events", by_sent.get("Positive", {}).get("event_count", 0))
    with m3:
        st.metric("Neutral Events", by_sent.get("Neutral", {}).get("event_count", 0))
    with m4:
        st.metric("Negative Events", by_sent.get("Negative", {}).get("event_count", 0))

    # Build grouped return comparison chart across 1, 3, 5, 10 trading days
    sent_colors = {"Positive": "#10b981", "Neutral": "#f59e0b", "Negative": "#ef4444"}
    fig_agg = go.Figure()
    has_any_obs = False
    for sent_lbl in ("Positive", "Neutral", "Negative"):
        h_stats = by_sent.get(sent_lbl, {}).get("horizons", {})
        y_vals = [h_stats.get(h, {}).get("mean_pct") for h in EVENT_HORIZONS]
        if any(v is not None for v in y_vals):
            has_any_obs = True
        texts = [
            f"{v:+.2f}% (n={h_stats[h]['n_obs']})" if v is not None else "n=0"
            for h, v in zip(EVENT_HORIZONS, y_vals)
        ]
        fig_agg.add_trace(
            go.Bar(
                name=sent_lbl,
                x=[f"+{h} Trading Day{'s' if h > 1 else ''}" for h in EVENT_HORIZONS],
                y=[v if v is not None else 0.0 for v in y_vals],
                marker_color=sent_colors[sent_lbl],
                text=texts,
                textposition="outside",
            )
        )

    if has_any_obs:
        fig_agg.update_layout(
            barmode="group",
            title=f"Average Post-News Return (%) by Sentiment — {r_ticker}",
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            plot_bgcolor=theme["plot_bgcolor"],
            font_color=theme["font_color"],
            height=380,
            yaxis_title="Mean Return vs. Pre-Event Close (%)",
            xaxis=dict(gridcolor=theme["grid_color"]),
            yaxis=dict(gridcolor=theme["grid_color"], zeroline=True),
        )
        st.plotly_chart(
            fig_agg,
            width="stretch",
            alt=f"Grouped bar chart comparing average post-news stock returns for positive, neutral, and negative headlines on {r_ticker}",
        )
    else:
        st.info("All fetched events are too recent to have completed post-event trading sessions yet.")

    # Transparent sample-size & missing observations table
    agg_rows: list[dict[str, Any]] = []
    for sent_lbl in ("Positive", "Neutral", "Negative"):
        h_stats = by_sent.get(sent_lbl, {}).get("horizons", {})
        for h in EVENT_HORIZONS:
            hs = h_stats.get(h, {})
            agg_rows.append({
                "Sentiment": sent_lbl,
                "Horizon": f"+{h}d",
                "Mean Return (%)": hs.get("mean_pct"),
                "Median Return (%)": hs.get("median_pct"),
                "Positive Hit Rate (%)": hs.get("positive_rate_pct"),
                "Valid Obs (n)": hs.get("n_obs", 0),
                "Missing / Pending": hs.get("n_missing", 0),
            })
    with st.expander("Sample Sizes & Missing Observations Breakdown", expanded=False):
        st.dataframe(
            pd.DataFrame(agg_rows),
            width="stretch",
            hide_index=True,
            alt="Aggregated post-news return statistics with sample sizes and pending counts",
        )

    st.divider()

    # ---------------- SINGLE-EVENT DEEP DIVE ----------------
    st.markdown("#### Single-Event Impact Explorer")
    selector_labels = [
        f"[{e['published_at'][:10]}] [{e['sentiment']} | Rel {e['relevance_pct']}%] {e['headline'][:75]}"
        for e in events
    ]
    chosen_idx = st.selectbox(
        "Select Historical News Headline",
        options=list(range(len(events))),
        format_func=lambda idx: selector_labels[idx],
        key="hi_selected_event_idx",
    )
    ev = events[chosen_idx]

    al = ev.get("alignment") or {}
    badge_classes = {"Positive": "sent-pos", "Neutral": "sent-neu", "Negative": "sent-neg"}
    s_cls = badge_classes.get(ev["sentiment"], "sent-na")
    safe_title = html.escape(ev["headline"])
    safe_pub = html.escape(ev["publisher"])
    safe_url = ev.get("url", "").strip()
    link_html = (
        f'<a class="news-card-link" href="{html.escape(safe_url, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">Read original article &nearr;</a>'
        if safe_url.startswith(("http://", "https://"))
        else ""
    )

    st.markdown(
        f"""
        <div class="news-card">
            <div class="news-card-title">{safe_title}</div>
            <div class="news-card-meta">
                <strong>{safe_pub}</strong> &middot; Published: {html.escape(ev['published_at'])}
                <span class="source-pill">{html.escape(ev.get('source', ''))}</span>
            </div>
            <div style="margin-bottom:0.4rem;">
                <span class="sent-badge {s_cls}">{html.escape(ev['sentiment'])}</span>
                <span class="rel-badge rel-high">Relevance: {ev['relevance_pct']}% ({html.escape(ev['relevance_tier'])})</span>
                <span class="history-meta">FinBERT Confidence: <strong>{ev['confidence'] * 100:.1f}%</strong></span>
            </div>
            <div class="news-reason">{html.escape(ev.get('relevance_reason', ''))}</div>
            {f"<div class='news-reason'>Exchange Alignment ({html.escape(str(al.get('market_tz_label', '')))}): {html.escape(str(al.get('local_datetime_str', '')))} — {html.escape(str(al.get('timing_label', '')))}</div>" if al else ""}
            <div style="margin-top:0.4rem;">{link_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Pre-event & 1/3/5/10-day return KPI strip
    ek1, ek2, ek3, ek4, ek5 = st.columns(5)
    with ek1:
        if ev.get("pre_price") is not None:
            st.metric("Pre-Event Close", format_price(ev["pre_price"], currency))
            st.caption(f"Date: {ev.get('pre_date', 'N/A')}")
        else:
            st.metric("Pre-Event Close", "N/A")
            st.caption("Unavailable")

    for col_obj, h in zip((ek2, ek3, ek4, ek5), EVENT_HORIZONS):
        hd = ev["horizons"][h]
        with col_obj:
            if hd["status"] == "ok" and hd["pct_return"] is not None:
                st.metric(
                    f"+{h} Trading Day{'s' if h > 1 else ''}",
                    f"{hd['pct_return']:+.2f}%",
                    delta=f"{hd['abs_change']:+.2f} ({currency})",
                )
                st.caption(f"{format_price(hd['price_after'], currency)} on {hd['target_date']}")
            else:
                st.metric(f"+{h} Trading Day{'s' if h > 1 else ''}", "Pending")
                st.caption("Session not yet closed")

    if ev.get("status_note"):
        st.caption(f"Note: {ev['status_note']}")

    # Event-centered price trajectory chart
    window_series = ev.get("window_series") or []
    if window_series:
        wdf = pd.DataFrame(window_series)
        fig_ev = go.Figure()
        fig_ev.add_trace(
            go.Scatter(
                x=wdf["rel_day"],
                y=wdf["pct_vs_pre"],
                mode="lines+markers",
                name="Cumulative Return vs Pre-Event",
                line=dict(color="#3b82f6", width=2.5),
                marker=dict(
                    color=["#94a3b8" if p == "Pre-event" else "#10b981" if y >= 0 else "#ef4444"
                           for p, y in zip(wdf["phase"], wdf["pct_vs_pre"])],
                    size=8,
                ),
                text=wdf["date"],
                hovertemplate="Day %{x} (%{text})<br>Return: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_ev.add_vline(
            x=0,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="Pre-Event Close (t=0)",
        )
        fig_ev.add_hline(y=0, line_dash="dot", line_color="#6b7280")
        fig_ev.update_layout(
            title=f"Event-Impact Trajectory Around News ({r_ticker})",
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            plot_bgcolor=theme["plot_bgcolor"],
            font_color=theme["font_color"],
            height=380,
            xaxis_title="Relative Trading Day (0 = Pre-Event Close, +1 = First Reaction Session)",
            yaxis_title="Return vs. Pre-Event Close (%)",
            xaxis=dict(gridcolor=theme["grid_color"]),
            yaxis=dict(gridcolor=theme["grid_color"]),
        )
        st.plotly_chart(
            fig_ev,
            width="stretch",
            alt=f"Event-study price trajectory around selected news headline for {r_ticker}",
        )

    # Detailed horizon table
    h_rows = []
    for h in EVENT_HORIZONS:
        hd = ev["horizons"][h]
        h_rows.append({
            "Horizon": f"+{h} Trading Day{'s' if h > 1 else ''}",
            "Pre-Event Date": ev.get("pre_date") or "N/A",
            "Price Before": format_price(ev["pre_price"], currency) if ev.get("pre_price") is not None else "N/A",
            "Target Date": hd.get("target_date") or "Pending",
            "Price After": format_price(hd["price_after"], currency) if hd.get("price_after") is not None else "Pending",
            "Abs Change": f"{hd['abs_change']:+.2f}" if hd.get("abs_change") is not None else "Pending",
            "Return (%)": f"{hd['pct_return']:+.2f}%" if hd.get("pct_return") is not None else "Pending",
            "Status": hd.get("status", "missing").title(),
        })
    st.dataframe(
        pd.DataFrame(h_rows),
        width="stretch",
        hide_index=True,
        alt="Detailed 1, 3, 5, and 10 trading-day event-study return table",
    )


def render_copilot_section() -> None:
    """Render Phase 5: Grounded AI Financial Research Copilot chat workspace."""
    st.markdown('<p class="section-header">AI Financial Research Copilot</p>', unsafe_allow_html=True)
    llm_status = get_llm_status()

    top_l, top_r = st.columns([4, 1.3], vertical_alignment="bottom")
    with top_l:
        st.caption(
            f"Mode: **{llm_status['provider']}** (`{llm_status['model']}`) · "
            "Grounded in Live News, Yahoo Finance OHLCV, Historical Event Study, "
            "Explainability, and Model Evaluation."
        )
    with top_r:
        if st.button("Clear Chat", icon=":material/delete_sweep:", width="stretch", key="copilot_clear_btn"):
            st.session_state["copilot_messages"] = []
            st.session_state["copilot_pending_prompt"] = None
            st.rerun()

    st.info(EDUCATIONAL_DISCLAIMER)

    # Suggested question chips
    st.markdown("**Suggested Research Questions:**")
    chip_cols = st.columns(2)
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        with chip_cols[idx % 2]:
            if st.button(q, width="stretch", key=f"copilot_chip_{idx}"):
                st.session_state["copilot_pending_prompt"] = q

    st.divider()

    # Render conversation history
    for msg in st.session_state["copilot_messages"]:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if role == "assistant":
                if msg.get("warning"):
                    st.caption(f"Note: {msg['warning']}")
                meta_parts = []
                if msg.get("provider"):
                    meta_parts.append(f"Source engine: {msg['provider']}")
                if msg.get("generated_at_utc"):
                    meta_parts.append(f"Generated: {msg['generated_at_utc']}")
                if meta_parts:
                    st.caption(" · ".join(meta_parts))

                cits = msg.get("citations") or []
                if cits:
                    with st.expander(f"Source Citations ({len(cits)})", expanded=False):
                        for c in cits:
                            c_title = html.escape(str(c.get("title", "")))
                            c_src = html.escape(str(c.get("source", "")))
                            c_ts = html.escape(str(c.get("timestamp", "")))
                            c_fresh = html.escape(str(c.get("freshness", "")))
                            c_url = str(c.get("url", "")).strip()
                            link_part = (
                                f' · <a class="news-card-link" href="{html.escape(c_url, quote=True)}" '
                                f'target="_blank" rel="noopener noreferrer">Open link &nearr;</a>'
                                if c_url.startswith(("http://", "https://"))
                                else ""
                            )
                            st.markdown(
                                f'<div class="factor-row">'
                                f'<strong>[{c["id"]}] {html.escape(str(c.get("type", "")))}:</strong> '
                                f"{c_title}<br>"
                                f'<span class="history-meta">{c_src} · {c_ts} · {c_fresh}{link_part}</span>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )

    # Read either chat_input submission or clicked suggestion chip
    chat_input_val = st.chat_input(
        "Ask about companies, news sentiment, technicals, comparisons, or model evaluation...",
        key="copilot_chat_input",
    )
    prompt = chat_input_val or st.session_state.pop("copilot_pending_prompt", None)

    if prompt:
        st.session_state["copilot_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        snapshot = {
            "current_analysis": st.session_state.get("current_analysis"),
            "live_news_history_pool": st.session_state.get("live_news_history_pool") or {},
            "historical_impact_study": st.session_state.get("historical_impact_study"),
            "xai_cache": st.session_state.get("xai_cache") or {},
        }

        with st.chat_message("assistant"):
            with st.spinner("Retrieving grounded project data and generating response..."):
                reply = answer_research_question(
                    question=prompt,
                    chat_history=st.session_state["copilot_messages"][:-1],
                    session_state_snapshot=snapshot,
                    allow_live_fetch=True,
                    period="6mo",
                )
            st.markdown(reply["answer"])
            if reply.get("warning"):
                st.caption(f"Note: {reply['warning']}")
            st.caption(
                f"Source engine: {reply['provider']} · Generated: {reply['generated_at_utc']}"
            )
            cits = reply.get("citations") or []
            if cits:
                with st.expander(f"Source Citations ({len(cits)})", expanded=True):
                    for c in cits:
                        c_title = html.escape(str(c.get("title", "")))
                        c_src = html.escape(str(c.get("source", "")))
                        c_ts = html.escape(str(c.get("timestamp", "")))
                        c_fresh = html.escape(str(c.get("freshness", "")))
                        c_url = str(c.get("url", "")).strip()
                        link_part = (
                            f' · <a class="news-card-link" href="{html.escape(c_url, quote=True)}" '
                            f'target="_blank" rel="noopener noreferrer">Open link &nearr;</a>'
                            if c_url.startswith(("http://", "https://"))
                            else ""
                        )
                        st.markdown(
                            f'<div class="factor-row">'
                            f'<strong>[{c["id"]}] {html.escape(str(c.get("type", "")))}:</strong> '
                            f"{c_title}<br>"
                            f'<span class="history-meta">{c_src} · {c_ts} · {c_fresh}{link_part}</span>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        st.session_state["copilot_messages"].append({
            "role": "assistant",
            "content": reply["answer"],
            "provider": reply["provider"],
            "warning": reply.get("warning"),
            "citations": cits,
            "generated_at_utc": reply["generated_at_utc"],
        })


st.divider()

_WS_ICONS = {
    "Headline & Stock Analyzer": ":material/analytics: Headline & Stock Analyzer",
    "Live Financial News": ":material/newspaper: Live Financial News",
    "Historical News Impact": ":material/query_stats: Historical News Impact",
    "AI Research Copilot": ":material/smart_toy: AI Research Copilot",
}

active_section = st.segmented_control(
    "Workspace section",
    options=[
        "Headline & Stock Analyzer",
        "Live Financial News",
        "Historical News Impact",
        "AI Research Copilot",
    ],
    default="Headline & Stock Analyzer",
    format_func=lambda opt: _WS_ICONS.get(opt, opt),
    label_visibility="collapsed",
    width="stretch",
    key="workspace_section",
)

if active_section == "Live Financial News":
    render_live_news_section()
    render_sidebar_history(sidebar_history_slot)
    st.divider()
    st.markdown(
        '<div class="fia-footer" style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;">'
        '<span>News &amp; market data: Yahoo Finance / Google News RSS / Optional Finnhub</span>'
        '<span>AI Engine: ProsusAI/FinBERT</span>'
        '<span>Finance Impact Analyzer &middot; Rohit Mahajan</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

if active_section == "Historical News Impact":
    render_historical_impact_section()
    render_sidebar_history(sidebar_history_slot)
    st.divider()
    st.markdown(
        '<div class="fia-footer" style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;">'
        '<span>Event study data: Yahoo Finance / Google News RSS / Optional Finnhub</span>'
        '<span>AI Engine: ProsusAI/FinBERT</span>'
        '<span>Finance Impact Analyzer &middot; Rohit Mahajan</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

if active_section == "AI Research Copilot":
    render_copilot_section()
    render_sidebar_history(sidebar_history_slot)
    st.divider()
    st.markdown(
        '<div class="fia-footer" style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;">'
        '<span>RAG grounded in Yahoo Finance, News Feeds, FinBERT &amp; Local Evaluation</span>'
        '<span>AI Engine: ProsusAI/FinBERT</span>'
        '<span>Finance Impact Analyzer &middot; Rohit Mahajan</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

with st.container(border=True):
    st.markdown(
        '<div class="fia-panel-head">'
        '  <span class="fia-panel-title">Financial Research Panel</span>'
        '  <span class="fia-panel-hint">US &amp; Indian NSE/BSE stocks &middot; Real-time Yahoo Finance &middot; ProsusAI/FinBERT</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    config_col1, config_col2, config_col3 = st.columns([3.2, 2.2, 3.0], vertical_alignment="bottom")

    with config_col1:
        ticker_input = st.text_input(
            "Company Name or Stock Ticker",
            value="TSLA",
            placeholder="e.g., TSLA, NVIDIA, Apple, Infosys, RELIANCE.NS",
            help="Enter a company name (e.g., Apple, NVIDIA, Tesla, Infosys) or ticker (e.g., AAPL, NVDA, RELIANCE.NS)",
            key="ticker_input",
        ).strip()

    with config_col2:
        period = st.selectbox(
            "Historical Data Period",
            options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
            index=3,
            help="Select how far back to pull stock data",
            key="period_select",
        )

    with config_col3:
        comparison_input = st.text_input(
            "Compare With (Optional)",
            value="",
            placeholder="e.g., SPY, Microsoft, NASDAQ",
            help="Add a benchmark ticker or company name for date-aligned comparison",
            key="comparison_input",
        ).strip()

    headline_input = st.text_area(
        "News Headline for Impact Analysis",
        height=115,
        placeholder="e.g., NVIDIA reports record data-center revenue beating analyst expectations...",
        help="Enter any financial news headline to evaluate its potential market impact",
        key="headline_input",
    )

    act_col1, act_col2 = st.columns([3.5, 1.3], vertical_alignment="center")
    with act_col1:
        st.caption(
            "Tip: Try company names like **NVIDIA**, **Apple**, **Infosys**, or **Reliance**, "
            "and compare against **SPY** or **AMD**."
        )
    with act_col2:
        analyze_button = st.button(
            "Run Analysis",
            icon=":material/analytics:",
            type="primary",
            width="stretch",
            key="run_analysis_btn",
        )

# ---------------------------------------------------------------------------
# RUN ANALYSIS
# ---------------------------------------------------------------------------

if analyze_button:
    if not headline_input.strip():
        st.warning("Please enter a news headline to analyze.")
    else:
        resolved_primary, primary_market = validate_and_correct_ticker(ticker_input)
        if not resolved_primary:
            st.error(
                f"Unrecognized or invalid company/ticker: '{ticker_input}'. "
                "Try examples like Apple, NVIDIA, Tesla, AAPL, NVDA, or RELIANCE.NS."
            )
        else:
            with st.spinner(f"Analyzing headline with FinBERT and fetching market data for {resolved_primary}..."):
                try:
                    result = analyze_headline(
                        headline_input,
                        ticker=resolved_primary,
                        use_enhanced=True,
                    )
                    stock_df, primary_meta = get_stock_data_with_meta(resolved_primary, period)

                    comparison_df = None
                    comparison_meta = None
                    resolved_comp = ""
                    if comparison_input:
                        resolved_comp, _ = validate_and_correct_ticker(comparison_input)
                        if resolved_comp:
                            comparison_df, comparison_meta = get_stock_data_with_meta(
                                resolved_comp, period
                            )
                        else:
                            comparison_meta = {
                                "error": (
                                    f"Unrecognized comparison company/ticker: '{comparison_input}'."
                                ),
                                "resolved_ticker": None,
                            }

                    signal_result = compute_financial_signal(result, stock_df)
                    company_name = result.get("company_name") or get_company_display_name(
                        resolved_primary, ticker_input
                    )

                    st.session_state["current_analysis"] = {
                        "result": result,
                        "signal_result": signal_result,
                        "stock_df": stock_df,
                        "primary_meta": primary_meta,
                        "comparison_df": comparison_df,
                        "comparison_meta": comparison_meta,
                        "ticker": resolved_primary,
                        "company_name": company_name,
                        "input_ticker": ticker_input,
                        "period": period,
                        "comparison_ticker": resolved_comp or comparison_input.upper(),
                        "comparison_input": comparison_input,
                        "headline": headline_input,
                    }

                    history_entry = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "company_name": company_name,
                        "ticker": resolved_primary,
                        "sentiment": result["category"],
                        "category": result["category"],
                        "score": round(float(result["polarity"]), 4),
                        "polarity": round(float(result["polarity"]), 4),
                        "signal": signal_result["signal"],
                        "confidence": round(float(result["confidence"]), 4),
                        "relevance_score": round(float(result["relevance_score"]), 4),
                        "is_relevant": bool(result["is_relevant"]),
                        "headline": headline_input,
                        "impact": result["impact"],
                    }
                    st.session_state["analysis_history"].insert(0, history_entry)
                    if len(st.session_state["analysis_history"]) > 50:
                        st.session_state["analysis_history"] = st.session_state["analysis_history"][:50]
                except Exception as exc:
                    logger.exception("Error during analysis: %s", exc)
                    st.error(
                        "An unexpected error occurred while running the analysis. "
                        "Please verify your inputs and try again."
                    )

# Populate sidebar history & CSV export AFTER analysis executes so new
# entries appear immediately without waiting for an extra rerun.
render_sidebar_history(sidebar_history_slot)

# ---------------------------------------------------------------------------
# RENDER RESULTS
# ---------------------------------------------------------------------------

if st.session_state["current_analysis"] is not None:
    analysis = st.session_state["current_analysis"]
    result = analysis["result"]
    stock_df = analysis["stock_df"]
    primary_meta = analysis.get("primary_meta") or {}
    comparison_df = analysis["comparison_df"]
    comparison_meta = analysis.get("comparison_meta") or {}
    ticker = analysis["ticker"]
    company_name = analysis.get("company_name") or result.get(
        "company_name", get_company_display_name(ticker)
    )
    input_ticker = analysis.get("input_ticker", ticker)
    period = analysis["period"]
    comparison_ticker = analysis["comparison_ticker"]
    currency = primary_meta.get("currency") or get_currency_symbol(ticker)
    signal_result = analysis.get("signal_result") or compute_financial_signal(result, stock_df)

    # Notify user when company name or Indian alias was resolved
    if input_ticker and input_ticker.strip().upper() != ticker.upper():
        st.info(
            f"Resolved **{input_ticker.strip()}** to **{ticker}** "
            f"({primary_meta.get('market') or result.get('market', 'Market')})."
        )

    if primary_meta.get("error"):
        st.warning(primary_meta["error"])
        if primary_meta.get("tip"):
            st.info(primary_meta["tip"])

    # Surface warnings (e.g., historical year, multi-company comparison)
    for warn_msg in result.get("warnings") or []:
        st.caption(f"Notice: {warn_msg}")

    theme = get_plotly_theme()
    category = result["category"]
    category_info = get_category_info(category)

    tab_impact, tab_technical, tab_comparison, tab_xai, tab_raw = st.tabs(
        [
            "Market Impact",
            "Technical Analysis",
            "Comparison",
            "Explainability & Eval",
            "Raw Data",
        ]
    )

    # ---------------- TAB 1: MARKET IMPACT ----------------
    with tab_impact:
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

        with kpi1:
            st.metric("Target Asset", ticker, help=f"Company: {company_name}")
            st.caption(company_name)

        with kpi2:
            st.metric(
                "Sentiment Score",
                f"{result['polarity']:+.3f}",
                delta=f"{result['polarity']:+.3f}",
                delta_color="normal",
                help="FinBERT expected polarity: P(positive) - P(negative), range -1.0 to +1.0",
            )
            st.caption("P(pos) - P(neg)")

        with kpi3:
            st.metric(
                "Model Confidence",
                f"{result['confidence'] * 100:.1f}%",
                help="Probability FinBERT assigns to its predicted sentiment class",
            )
            st.caption("FinBERT certainty")

        with kpi4:
            st.metric(
                "Company Relevance",
                f"{result['relevance_score'] * 100:.1f}%",
                help="Entity/financial keyword match between headline and target company",
            )
            st.caption("Relevant" if result["is_relevant"] else "Low relevance")

        with kpi5:
            if stock_df is not None and not stock_df.empty:
                current_price = float(stock_df["Close"].iloc[-1])
                st.metric("Current Price", format_price(current_price, currency))
                st.caption(f"Period: {period}")
            else:
                st.metric("Current Price", "N/A")
                st.caption("No price data")

        st.divider()

        # ---------------- AI ANALYSIS REASONING PANEL ----------------
        st.markdown("#### AI Sentiment Reasoning & Probabilities")
        col_cat1, col_cat2 = st.columns([1.1, 1.9])

        with col_cat1:
            st.markdown("**Sentiment Classification**")
            st.markdown(
                f"<p class='{category_info['class']}' style='font-size: 1.85rem; margin: 0.15rem 0;'>"
                f"{html.escape(category_info['icon'])}</p>",
                unsafe_allow_html=True,
            )
            st.caption(category_info["description"])

            probs = result.get("probabilities") or {}
            p_pos = float(probs.get("positive", 0.0))
            p_neu = float(probs.get("neutral", 0.0))
            p_neg = float(probs.get("negative", 0.0))
            if (p_pos + p_neu + p_neg) > 0:
                st.markdown("**FinBERT Class Probabilities**")
                bars_html = (
                    render_probability_bar("Positive", p_pos, "prob-fill-pos")
                    + render_probability_bar("Neutral", p_neu, "prob-fill-neu")
                    + render_probability_bar("Negative", p_neg, "prob-fill-neg")
                )
                st.markdown(bars_html, unsafe_allow_html=True)
            else:
                st.caption("FinBERT probabilities unavailable for this run.")

        with col_cat2:
            raw_model_lbl = str(result.get("raw_model_label") or result.get("raw_sentiment", "N/A"))
            rel_reason = str(result.get("relevance_reason") or "").strip()
            safe_reason = html.escape(str(result.get("reason", "")))
            jargon_terms = result.get("jargon_detected") or []
            jargon_sent = str(result.get("jargon_sentiment", "NEUTRAL"))

            st.markdown(
                f"""
                <div class="analysis-box" style="margin-top: 0;">
                    <div class="analysis-box-header">Model Prediction Breakdown</div>
                    <div class="analysis-box-content">{safe_reason}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            detail_col1, detail_col2 = st.columns(2)
            with detail_col1:
                st.markdown(
                    f"**Model Confidence (`{result['confidence'] * 100:.1f}%`)**  \n"
                    f"Raw FinBERT label: `{raw_model_lbl}`  \n"
                    f"Expected polarity: `{result['polarity']:+.3f}`"
                )
            with detail_col2:
                rel_status = "Relevant" if result["is_relevant"] else "Low Relevance"
                st.markdown(
                    f"**Company Relevance (`{result['relevance_score'] * 100:.1f}%` · {rel_status})**  \n"
                    f"{rel_reason if rel_reason else 'Evaluated via ticker, executive, brand, and finance terms.'}"
                )

            if jargon_terms:
                st.caption(
                    f"Matched financial terms ({jargon_sent.lower()}): {', '.join(jargon_terms)}"
                )

            if not result["is_relevant"]:
                safe_company = html.escape(f"{company_name} ({ticker})")
                st.markdown(
                    f"""
                    <div class="relevance-alert">
                        <div class="relevance-alert-header">Relevance Notice</div>
                        <div>This headline has limited direct relevance to {safe_company}. Sentiment is excluded from the directional financial signal score.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()

        # ---------------- COMBINED FINANCIAL SIGNAL PANEL ----------------
        st.markdown("#### Financial Signal (FinBERT Sentiment + Technical Confirmation)")
        sig_name = signal_result["signal"]
        sig_color = get_signal_color(sig_name)
        total_score = signal_result["total_score"]
        sent_score = signal_result["sentiment_score"]
        tech_score = signal_result["technical_score"]

        rec_col1, rec_col2 = st.columns([1.05, 1.95])

        with rec_col1:
            st.markdown(
                f"""
                <div class="signal-badge">
                    <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.7px; opacity: 0.75;">
                        Combined Signal
                    </div>
                    <div style="font-size: 2rem; font-weight: 800; color: {sig_color}; margin: 0.25rem 0;">
                        {html.escape(sig_name)}
                    </div>
                    <div class="signal-pill">Total Score: {total_score:+d}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            sc1, sc2 = st.columns(2)
            with sc1:
                st.metric("Sentiment", f"{sent_score:+d}", help="Bounded to [-2, +2] so news alone never triggers Strong Buy/Sell")
            with sc2:
                st.metric("Technical", f"{tech_score:+d}", help="Sum of MA trend, 20D momentum, Wilder RSI-14 & Bollinger position")

        with rec_col2:
            st.markdown(f"**Summary:** {signal_result['summary']}")
            if signal_result.get("has_conflict") and signal_result.get("conflict_note"):
                st.warning(signal_result["conflict_note"])

            st.markdown("**Factors Influencing This Signal:**")
            for f in signal_result.get("factors") or []:
                impact_val = int(f.get("impact", 0))
                if impact_val > 0:
                    badge = f"+{impact_val}"
                    dot_color = "#10b981"
                elif impact_val < 0:
                    badge = f"{impact_val}"
                    dot_color = "#ef4444"
                else:
                    badge = "0"
                    dot_color = "#9ca3af"
                st.markdown(
                    f'<div class="factor-row">'
                    f'<span style="color:{dot_color}; font-weight:700; margin-right:0.45rem;">[{badge}]</span>'
                    f'<strong>{html.escape(f["category"])} — {html.escape(f["factor"])}:</strong> '
                    f'{html.escape(f["detail"])}'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.caption(
                "Note: Strong Buy / Strong Sell require agreement between FinBERT sentiment and at least "
                "two confirming technical/momentum checks. Educational analysis only — not financial advice."
            )

        st.divider()

        if stock_df is not None and len(stock_df) > 1:
            st.markdown("#### Price & Volume Analysis")
            plot_df = stock_df.copy()

            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                row_heights=[0.7, 0.3],
                subplot_titles=("Price Movement", "Trading Volume"),
            )

            fig.add_trace(
                go.Candlestick(
                    x=plot_df["Date"],
                    open=plot_df["Open"],
                    high=plot_df["High"],
                    low=plot_df["Low"],
                    close=plot_df["Close"],
                    name="OHLC",
                    increasing_line_color="#10b981",
                    decreasing_line_color="#ef4444",
                ),
                row=1,
                col=1,
            )

            if len(plot_df) >= 20:
                plot_df["MA20"] = plot_df["Close"].rolling(window=20).mean()
                fig.add_trace(
                    go.Scatter(
                        x=plot_df["Date"],
                        y=plot_df["MA20"],
                        mode="lines",
                        name="20-Day MA",
                        line=dict(color="#f59e0b", width=1.5),
                    ),
                    row=1,
                    col=1,
                )

            if len(plot_df) >= 50:
                plot_df["MA50"] = plot_df["Close"].rolling(window=50).mean()
                fig.add_trace(
                    go.Scatter(
                        x=plot_df["Date"],
                        y=plot_df["MA50"],
                        mode="lines",
                        name="50-Day MA",
                        line=dict(color="#8b5cf6", width=1.5),
                    ),
                    row=1,
                    col=1,
                )

            vol_colors = np.where(
                plot_df["Close"] >= plot_df["Open"], "#10b981", "#ef4444"
            ).tolist()

            fig.add_trace(
                go.Bar(
                    x=plot_df["Date"],
                    y=plot_df["Volume"],
                    name="Volume",
                    marker_color=vol_colors,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

            fig.update_layout(
                template=theme["template"],
                paper_bgcolor=theme["paper_bgcolor"],
                plot_bgcolor=theme["plot_bgcolor"],
                font_color=theme["font_color"],
                height=600,
                hovermode="x unified",
                margin=dict(l=0, r=0, t=40, b=0),
                showlegend=True,
                xaxis_rangeslider_visible=False,
            )
            fig.update_xaxes(gridcolor=theme["grid_color"])
            fig.update_yaxes(gridcolor=theme["grid_color"])

            st.plotly_chart(
                fig,
                width="stretch",
                alt=f"{ticker} candlestick price chart with moving averages and trading volume over {period}",
            )

            st.markdown("#### Market Statistics")
            stat_col1, stat_col2, stat_col3, stat_col4, stat_col5 = st.columns(5)

            current_price = float(plot_df["Close"].iloc[-1])
            prev_close = float(plot_df["Close"].iloc[-2])
            change_pct = ((current_price - prev_close) / prev_close * 100) if prev_close != 0 else 0.0

            with stat_col1:
                st.metric(
                    "Current Price",
                    format_price(current_price, currency),
                    delta=f"{change_pct:+.2f}%",
                )

            with stat_col2:
                st.metric("Day High", format_price(float(plot_df["High"].iloc[-1]), currency))

            with stat_col3:
                st.metric("Day Low", format_price(float(plot_df["Low"].iloc[-1]), currency))

            with stat_col4:
                avg_volume = float(plot_df["Volume"].mean())
                current_volume = float(plot_df["Volume"].iloc[-1])
                if avg_volume > 0:
                    volume_change = ((current_volume - avg_volume) / avg_volume) * 100
                    st.metric(
                        "Volume",
                        f"{current_volume / 1e6:.2f}M",
                        delta=f"{volume_change:+.1f}%",
                    )
                else:
                    st.metric("Volume", "N/A")

            with stat_col5:
                first_close = float(plot_df["Close"].iloc[0])
                period_return = (
                    ((current_price - first_close) / first_close * 100) if first_close != 0 else 0.0
                )
                st.metric(f"{period} Return", f"{period_return:+.2f}%")
        else:
            st.info(f"Price chart unavailable for {ticker}. Check the ticker or try again later.")

    # ---------------- TAB 2: TECHNICAL ANALYSIS ----------------
    with tab_technical:
        if stock_df is not None and len(stock_df) >= 20:
            st.markdown("#### Technical Indicators & Risk Metrics")
            tech_df = stock_df.copy()

            tech_df["Returns"] = tech_df["Close"].pct_change()
            tech_df["Cumulative_Returns"] = (1 + tech_df["Returns"].fillna(0.0)).cumprod() - 1
            tech_df["RSI"] = compute_rsi_wilder(tech_df["Close"], window=14)

            rolling_mean = tech_df["Close"].rolling(window=20).mean()
            rolling_std = tech_df["Close"].rolling(window=20).std()
            tech_df["Upper_BB"] = rolling_mean + (2 * rolling_std)
            tech_df["Lower_BB"] = rolling_mean - (2 * rolling_std)

            tech_col1, tech_col2 = st.columns(2)

            with tech_col1:
                fig_bb = go.Figure()
                fig_bb.add_trace(
                    go.Scatter(
                        x=tech_df["Date"],
                        y=tech_df["Upper_BB"],
                        name="Upper Band",
                        line=dict(color="#ef4444", width=1, dash="dash"),
                        mode="lines",
                    )
                )
                fig_bb.add_trace(
                    go.Scatter(
                        x=tech_df["Date"],
                        y=tech_df["Close"],
                        name="Close Price",
                        line=dict(color="#3b82f6", width=2),
                        fill="tonexty",
                        fillcolor="rgba(59, 130, 246, 0.1)",
                    )
                )
                fig_bb.add_trace(
                    go.Scatter(
                        x=tech_df["Date"],
                        y=tech_df["Lower_BB"],
                        name="Lower Band",
                        line=dict(color="#10b981", width=1, dash="dash"),
                        fill="tonexty",
                        fillcolor="rgba(59, 130, 246, 0.1)",
                    )
                )
                fig_bb.update_layout(
                    title="Bollinger Bands (20-day, 2σ)",
                    template=theme["template"],
                    paper_bgcolor=theme["paper_bgcolor"],
                    plot_bgcolor=theme["plot_bgcolor"],
                    font_color=theme["font_color"],
                    height=400,
                    xaxis=dict(gridcolor=theme["grid_color"]),
                    yaxis=dict(gridcolor=theme["grid_color"]),
                )
                st.plotly_chart(
                    fig_bb,
                    width="stretch",
                    alt=f"{ticker} 20-day Bollinger Bands chart",
                )

            with tech_col2:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(
                    go.Scatter(
                        x=tech_df["Date"],
                        y=tech_df["RSI"],
                        mode="lines",
                        name="RSI (Wilder 14)",
                        line=dict(color="#3b82f6", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(59, 130, 246, 0.2)",
                    )
                )
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="Overbought (70)")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10b981", annotation_text="Oversold (30)")
                fig_rsi.add_hline(y=50, line_dash="dot", line_color="#6b7280", annotation_text="Neutral (50)")
                fig_rsi.update_layout(
                    title="Relative Strength Index (14-day, Wilder)",
                    template=theme["template"],
                    paper_bgcolor=theme["paper_bgcolor"],
                    plot_bgcolor=theme["plot_bgcolor"],
                    font_color=theme["font_color"],
                    height=400,
                    yaxis=dict(range=[0, 100], gridcolor=theme["grid_color"]),
                    xaxis=dict(gridcolor=theme["grid_color"]),
                )
                st.plotly_chart(
                    fig_rsi,
                    width="stretch",
                    alt=f"{ticker} 14-day Wilder RSI momentum chart",
                )

            st.markdown("#### Risk & Performance Metrics")
            risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)

            returns = tech_df["Returns"].dropna()
            daily_volatility = float(returns.std()) if len(returns) > 1 else 0.0
            annual_volatility = daily_volatility * (252 ** 0.5)
            sharpe_ratio = (
                float(returns.mean() / daily_volatility * (252 ** 0.5))
                if daily_volatility > 0
                else 0.0
            )
            cummax = tech_df["Close"].cummax().replace(0, np.nan)
            drawdowns = (tech_df["Close"] / cummax) - 1
            max_drawdown = float(drawdowns.min() * 100) if drawdowns.notna().any() else 0.0

            with risk_col1:
                st.metric("Daily Volatility", f"{daily_volatility * 100:.2f}%")
                st.caption("Std. dev. of daily returns")

            with risk_col2:
                st.metric("Annual Volatility", f"{annual_volatility * 100:.2f}%")
                st.caption("Annualized (252 trading days)")

            with risk_col3:
                st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
                st.caption("Risk-adjusted return (Rf = 0%)")

            with risk_col4:
                st.metric("Max Drawdown", f"{max_drawdown:.2f}%")
                st.caption("Largest peak-to-trough decline")

            fig_cum = go.Figure()
            fig_cum.add_trace(
                go.Scatter(
                    x=tech_df["Date"],
                    y=tech_df["Cumulative_Returns"] * 100,
                    mode="lines",
                    fill="tozeroy",
                    name="Cumulative Returns",
                    line=dict(color="#3b82f6", width=2),
                    fillcolor="rgba(59, 130, 246, 0.2)",
                )
            )
            fig_cum.update_layout(
                title=f"Cumulative Returns Over {period}",
                template=theme["template"],
                paper_bgcolor=theme["paper_bgcolor"],
                plot_bgcolor=theme["plot_bgcolor"],
                font_color=theme["font_color"],
                height=400,
                yaxis_title="Cumulative Return (%)",
                xaxis_title="Date",
                xaxis=dict(gridcolor=theme["grid_color"]),
                yaxis=dict(gridcolor=theme["grid_color"]),
            )
            st.plotly_chart(
                fig_cum,
                width="stretch",
                alt=f"{ticker} cumulative returns percentage over {period}",
            )
        else:
            st.warning("Insufficient data for technical analysis. Need at least 20 trading sessions.")

    # ---------------- TAB 3: COMPARISON (Date-aligned inner join) ----------------
    with tab_comparison:
        if comparison_ticker:
            if stock_df is None or stock_df.empty:
                st.warning(f"Primary ticker ({ticker}) data is unavailable for comparison.")
            elif comparison_df is None or comparison_df.empty:
                st.warning(
                    comparison_meta.get("error")
                    or f"Could not fetch data for comparison ticker: {comparison_ticker}"
                )
            else:
                aligned = align_comparison_data(stock_df, comparison_df)
                if len(aligned) < 2:
                    st.warning(
                        f"Not enough overlapping trading dates between {ticker} and "
                        f"{comparison_ticker} for comparison."
                    )
                else:
                    p0 = float(aligned["Primary_Close"].iloc[0])
                    b0 = float(aligned["Benchmark_Close"].iloc[0])
                    if p0 == 0 or b0 == 0:
                        st.warning("Invalid starting price (0) prevented normalization.")
                    else:
                        st.markdown(
                            f"#### Performance Comparison: {ticker} vs {comparison_ticker} "
                            f"({len(aligned)} overlapping trading days)"
                        )

                        stock_norm = (aligned["Primary_Close"] / p0) * 100
                        bench_norm = (aligned["Benchmark_Close"] / b0) * 100

                        fig_comp = go.Figure()
                        fig_comp.add_trace(
                            go.Scatter(
                                x=aligned["Date"],
                                y=stock_norm,
                                mode="lines",
                                name=ticker,
                                line=dict(color="#3b82f6", width=2.5),
                            )
                        )
                        fig_comp.add_trace(
                            go.Scatter(
                                x=aligned["Date"],
                                y=bench_norm,
                                mode="lines",
                                name=comparison_ticker,
                                line=dict(color="#f59e0b", width=2.5),
                            )
                        )
                        fig_comp.update_layout(
                            title="Date-Aligned Normalized Price Comparison (Base = 100)",
                            template=theme["template"],
                            paper_bgcolor=theme["paper_bgcolor"],
                            plot_bgcolor=theme["plot_bgcolor"],
                            font_color=theme["font_color"],
                            height=500,
                            hovermode="x unified",
                            yaxis_title="Normalized Price (Base = 100)",
                            xaxis_title="Date",
                            xaxis=dict(gridcolor=theme["grid_color"]),
                            yaxis=dict(gridcolor=theme["grid_color"]),
                        )
                        st.plotly_chart(
                            fig_comp,
                            width="stretch",
                            alt=f"Normalized date-aligned performance comparing {ticker} against {comparison_ticker}",
                        )

                        perf_col1, perf_col2, perf_col3 = st.columns(3)
                        ticker_ret = ((float(aligned["Primary_Close"].iloc[-1]) - p0) / p0) * 100
                        comp_ret = ((float(aligned["Benchmark_Close"].iloc[-1]) - b0) / b0) * 100
                        outperf = ticker_ret - comp_ret

                        with perf_col1:
                            st.metric(f"{ticker} Return", f"{ticker_ret:+.2f}%")
                        with perf_col2:
                            st.metric(f"{comparison_ticker} Return", f"{comp_ret:+.2f}%")
                        with perf_col3:
                            st.metric(
                                "Outperformance",
                                f"{outperf:+.2f}%",
                                delta=f"{outperf:+.2f}%",
                            )

                        st.divider()
                        st.markdown("#### Correlation Analysis")

                        aligned_rets = pd.DataFrame(
                            {
                                "primary": aligned["Primary_Close"].pct_change(),
                                "benchmark": aligned["Benchmark_Close"].pct_change(),
                            }
                        ).dropna()

                        corr_col1, corr_col2 = st.columns(2)
                        if len(aligned_rets) >= 2:
                            p_std = float(aligned_rets["primary"].std())
                            b_std = float(aligned_rets["benchmark"].std())
                            correlation = (
                                float(aligned_rets["primary"].corr(aligned_rets["benchmark"]))
                                if p_std > 0 and b_std > 0
                                else np.nan
                            )

                            with corr_col1:
                                if pd.notna(correlation):
                                    st.metric("Correlation Coefficient", f"{correlation:.3f}")
                                    if abs(correlation) > 0.7:
                                        st.caption("Strong correlation — assets move closely together")
                                    elif abs(correlation) > 0.3:
                                        st.caption("Moderate correlation")
                                    else:
                                        st.caption("Weak correlation — potential diversification benefit")
                                else:
                                    st.metric("Correlation Coefficient", "N/A")
                                    st.caption("Insufficient return variance to compute correlation")

                            with corr_col2:
                                fig_scatter = go.Figure()
                                fig_scatter.add_trace(
                                    go.Scatter(
                                        x=aligned_rets["benchmark"] * 100,
                                        y=aligned_rets["primary"] * 100,
                                        mode="markers",
                                        marker=dict(color="#3b82f6", size=5, opacity=0.6),
                                        name="Daily Returns",
                                    )
                                )
                                fig_scatter.update_layout(
                                    title="Daily Returns Correlation",
                                    template=theme["template"],
                                    paper_bgcolor=theme["paper_bgcolor"],
                                    plot_bgcolor=theme["plot_bgcolor"],
                                    font_color=theme["font_color"],
                                    height=300,
                                    xaxis_title=f"{comparison_ticker} Daily Return (%)",
                                    yaxis_title=f"{ticker} Daily Return (%)",
                                    xaxis=dict(gridcolor=theme["grid_color"]),
                                    yaxis=dict(gridcolor=theme["grid_color"]),
                                )
                                st.plotly_chart(
                                    fig_scatter,
                                    width="stretch",
                                    alt=f"Daily returns scatter plot comparing {ticker} and {comparison_ticker}",
                                )
                        else:
                            st.info("Need at least 3 overlapping dates to calculate return correlation.")
        else:
            st.markdown(
                """
                <div class="analysis-box">
                    <div class="analysis-box-header">Comparison Analysis</div>
                    <div class="analysis-box-content">Enter a comparison ticker or company name (e.g., SPY, Microsoft, NASDAQ) in the parameters above to view date-aligned performance and correlation metrics.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------------- TAB 4: EXPLAINABILITY & MODEL EVALUATION ----------------
    with tab_xai:
        st.markdown("#### Prediction Uncertainty & Decision Boundary")
        probs_dict = result.get("probabilities") or {}
        unc = compute_uncertainty_metrics(probs_dict)

        u1, u2, u3, u4 = st.columns(4)
        with u1:
            st.metric(
                "Certainty Band",
                unc["certainty_band"],
                help="Derived from top-1 probability and top-2 margin",
            )
        with u2:
            st.metric(
                "Top-2 Margin",
                f"{unc['margin'] * 100:.1f}%",
                help="Gap between predicted class and runner-up class probability",
            )
            st.caption(f"{unc['top1_label'].title()} vs {unc['top2_label'].title()}")
        with u3:
            st.metric(
                "Normalized Entropy",
                f"{unc['normalized_entropy']:.3f}",
                help="0.00 = maximally confident, 1.00 = uniform uncertainty across 3 classes",
            )
            st.caption(f"{unc['entropy_bits']:.3f} bits (max 1.585)")
        with u4:
            j_sent = str(result.get("jargon_sentiment", "NEUTRAL")).upper()
            raw_m = str(result.get("raw_model_label", "NEUTRAL")).upper()
            if j_sent == "NEUTRAL":
                align_lbl = "No keyword cue"
            elif j_sent == "MIXED":
                align_lbl = "Mixed keywords"
            elif j_sent == raw_m:
                align_lbl = "Aligned"
            else:
                align_lbl = "Conflict"
            st.metric("FinBERT vs Keywords", align_lbl)
            st.caption(f"FinBERT: {raw_m.title()} | Keywords: {j_sent.title()}")

        st.divider()

        # ---- Token-Level Occlusion Attribution ----
        st.markdown("#### Token-Level Attribution (Leave-One-Out Occlusion)")
        st.caption(
            "Measures the real causal polarity change S(x) - S(x \\ {w}) by removing each word "
            "from the headline and re-running ProsusAI/FinBERT. Zero fabricated weights."
        )

        headline_key = analysis.get("headline", "").strip()
        cached_xai = st.session_state["xai_cache"].get(headline_key)

        if st.button(
            "Run Token Attribution on Current Headline",
            icon=":material/psychology:",
            type="primary",
            width="content",
            key="run_xai_btn",
        ):
            with st.spinner("Running batched leave-one-out occlusion with FinBERT..."):
                cached_xai = explain_headline_cached(headline_key)
                if cached_xai.get("available"):
                    st.session_state["xai_cache"][headline_key] = cached_xai

        if cached_xai and cached_xai.get("available"):
            tokens = cached_xai["tokens"]
            if cached_xai.get("truncated"):
                st.caption(
                    f"Showing first {cached_xai['max_tokens']} words for responsive CPU inference."
                )

            # Inline color-coded token heatmap (all tokens strictly html-escaped)
            chips: list[str] = []
            for row in tokens:
                norm = float(row["normalized_impact"])
                alpha = round(min(0.85, abs(norm) * 0.72), 2)
                if norm > 0.08:
                    bg = f"rgba(16, 185, 129, {alpha})"
                    border = "rgba(16, 185, 129, 0.55)"
                elif norm < -0.08:
                    bg = f"rgba(239, 68, 68, {alpha})"
                    border = "rgba(239, 68, 68, 0.55)"
                else:
                    bg = "rgba(148, 163, 184, 0.14)"
                    border = "rgba(148, 163, 184, 0.3)"
                chips.append(
                    f'<span title="Δ polarity: {row["delta_polarity"]:+.4f}" '
                    f'style="display:inline-block; padding:0.2rem 0.45rem; margin:0.18rem; '
                    f'border-radius:6px; background:{bg}; border:1px solid {border}; '
                    f'font-size:0.95rem; font-weight:{600 if abs(norm) > 0.35 else 400};">'
                    f'{html.escape(row["token"])}</span>'
                )
            st.markdown(
                f'<div class="analysis-box" style="line-height:2.1;">{"".join(chips)}</div>',
                unsafe_allow_html=True,
            )
            st.caption("Green = pushes FinBERT more Positive · Red = pushes more Negative · Hover any word for exact Δ polarity.")

            # Diverging bar chart of top impactful words
            sorted_tokens = sorted(tokens, key=lambda r: r["delta_polarity"])
            fig_xai = go.Figure(
                go.Bar(
                    x=[r["delta_polarity"] for r in sorted_tokens],
                    y=[f"{r['token']} (#{r['index'] + 1})" for r in sorted_tokens],
                    orientation="h",
                    marker_color=[
                        "#10b981" if r["delta_polarity"] >= 0 else "#ef4444"
                        for r in sorted_tokens
                    ],
                )
            )
            fig_xai.update_layout(
                title="Causal Word Attribution (Δ Expected Polarity on Removal)",
                template=theme["template"],
                paper_bgcolor=theme["paper_bgcolor"],
                plot_bgcolor=theme["plot_bgcolor"],
                font_color=theme["font_color"],
                height=max(320, 24 * len(sorted_tokens) + 90),
                xaxis_title="Polarity Contribution (Positive → / ← Negative)",
                xaxis=dict(gridcolor=theme["grid_color"], zeroline=True),
                yaxis=dict(gridcolor=theme["grid_color"]),
            )
            st.plotly_chart(
                fig_xai,
                width="stretch",
                alt="Diverging bar chart of word-level FinBERT occlusion polarity contributions",
            )

            # Faithfulness / comprehensiveness check
            faith = cached_xai.get("faithfulness") or {}
            removed = faith.get("removed_tokens") or []
            if removed:
                st.markdown("**Faithfulness Check (Comprehensiveness):**")
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    st.metric(
                        "Removed Top-2 Words",
                        ", ".join(removed),
                    )
                with fc2:
                    st.metric(
                        "Confidence Drop",
                        f"{faith.get('comprehensiveness_prob_drop', 0.0) * 100:+.1f} pp",
                        help="Drop in base predicted class probability when the top-2 supporting words are removed",
                    )
                with fc3:
                    st.metric(
                        "Ablated Label",
                        str(faith.get("ablated_label", "N/A")).title(),
                        delta=f"{faith.get('ablated_polarity', 0.0):+.3f} polarity",
                    )

            dcol1, dcol2 = st.columns(2)
            with dcol1:
                st.markdown("**Top Positive Drivers**")
                if cached_xai["top_positive"]:
                    st.dataframe(
                        pd.DataFrame(cached_xai["top_positive"])[["token", "delta_polarity", "delta_pred_prob"]],
                        width="stretch",
                        hide_index=True,
                        alt="Words contributing most positively to the FinBERT score",
                    )
                else:
                    st.caption("No words exceeded +0.005 positive attribution.")
            with dcol2:
                st.markdown("**Top Negative Drivers**")
                if cached_xai["top_negative"]:
                    st.dataframe(
                        pd.DataFrame(cached_xai["top_negative"])[["token", "delta_polarity", "delta_pred_prob"]],
                        width="stretch",
                        hide_index=True,
                        alt="Words contributing most negatively to the FinBERT score",
                    )
                else:
                    st.caption("No words exceeded -0.005 negative attribution.")
        elif cached_xai and not cached_xai.get("available"):
            st.warning(cached_xai.get("reason", "Attribution unavailable."))
        else:
            st.info(
                "Click **Run Token Attribution on Current Headline** above to inspect exact word-by-word "
                "causal contributions using your loaded FinBERT model."
            )

        st.divider()

        # ---- Measured Model Evaluation Benchmark ----
        st.markdown("#### Measured Model Evaluation (ProsusAI/FinBERT vs. Keyword Baseline)")
        eval_report = load_saved_evaluation_results(DEFAULT_EVAL_RESULTS_PATH)

        if eval_report:
            fb = eval_report["finbert"]
            bl = eval_report["keyword_baseline"]
            lat = eval_report["latency_ms"]
            delta_acc = eval_report["comparison_delta"]["accuracy_gain"]
            delta_f1 = eval_report["comparison_delta"]["macro_f1_gain"]

            st.caption(
                f"Dataset: `{eval_report['dataset_name']}` (n={eval_report['sample_count']} balanced headlines) · "
                f"Measured: {eval_report['evaluated_at_utc']} · "
                f"{eval_report['dataset_note']}"
            )

            e1, e2, e3, e4, e5 = st.columns(5)
            with e1:
                st.metric("Accuracy", f"{fb['accuracy'] * 100:.1f}%", delta=f"{delta_acc * 100:+.1f}% vs rules")
            with e2:
                st.metric("Macro F1", f"{fb['macro_f1']:.3f}", delta=f"{delta_f1:+.3f} vs rules")
            with e3:
                st.metric(
                    "ECE (10-bin)",
                    f"{fb['ece']:.4f}",
                    help="Expected Calibration Error — lower is better calibrated (0 = perfect)",
                )
            with e4:
                st.metric(
                    "Brier Score",
                    f"{fb['brier_score']:.4f}",
                    help="Multi-class Brier score — lower is better (0 = perfect)",
                )
            with e5:
                st.metric(
                    "CPU Latency",
                    f"{lat['mean']:.1f} ms",
                    help=f"Single-headline inference (median {lat['median']:.1f} ms, p95 {lat['p95']:.1f} ms)",
                )

            ev_col1, ev_col2 = st.columns(2)

            with ev_col1:
                fig_cmp = go.Figure(
                    data=[
                        go.Bar(
                            name="ProsusAI/FinBERT",
                            x=["Accuracy", "Macro F1", "Weighted F1"],
                            y=[fb["accuracy"], fb["macro_f1"], fb["weighted_f1"]],
                            marker_color="#3b82f6",
                        ),
                        go.Bar(
                            name="Keyword Baseline",
                            x=["Accuracy", "Macro F1", "Weighted F1"],
                            y=[bl["accuracy"], bl["macro_f1"], bl["weighted_f1"]],
                            marker_color="#94a3b8",
                        ),
                    ]
                )
                fig_cmp.update_layout(
                    barmode="group",
                    title="FinBERT vs. Lexical Keyword Baseline",
                    template=theme["template"],
                    paper_bgcolor=theme["paper_bgcolor"],
                    plot_bgcolor=theme["plot_bgcolor"],
                    font_color=theme["font_color"],
                    height=350,
                    yaxis=dict(range=[0, 1.05], gridcolor=theme["grid_color"]),
                )
                st.plotly_chart(
                    fig_cmp,
                    width="stretch",
                    alt="Grouped bar chart comparing FinBERT accuracy and F1 against the keyword baseline",
                )

            with ev_col2:
                labels = eval_report["labels"]
                cm = np.array(fb["confusion_matrix"])
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=[f"Pred: {l.title()}" for l in labels],
                        y=[f"True: {l.title()}" for l in labels],
                        text=cm,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=True,
                    )
                )
                fig_cm.update_layout(
                    title="FinBERT Confusion Matrix",
                    template=theme["template"],
                    paper_bgcolor=theme["paper_bgcolor"],
                    plot_bgcolor=theme["plot_bgcolor"],
                    font_color=theme["font_color"],
                    height=350,
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(
                    fig_cm,
                    width="stretch",
                    alt="Confusion matrix heatmap for FinBERT predictions across positive, neutral, and negative classes",
                )

            # Per-class metrics & Reliability Diagram
            pc_col, rel_col = st.columns(2)
            with pc_col:
                st.markdown("**Per-Class Metrics (FinBERT)**")
                pc_rows = [
                    {"Class": lbl.title(), **vals}
                    for lbl, vals in fb["per_class"].items()
                ]
                st.dataframe(
                    pd.DataFrame(pc_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Per-class precision, recall, F1, and support for FinBERT",
                )

            with rel_col:
                bins = fb.get("reliability_bins") or []
                if bins:
                    fig_rel = go.Figure()
                    fig_rel.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode="lines",
                            name="Perfect Calibration",
                            line=dict(color="#6b7280", dash="dash"),
                        )
                    )
                    fig_rel.add_trace(
                        go.Scatter(
                            x=[b["avg_confidence"] for b in bins],
                            y=[b["accuracy"] for b in bins],
                            mode="lines+markers",
                            name="FinBERT (binned)",
                            marker=dict(
                                size=[max(8, min(24, b["count"] + 6)) for b in bins],
                                color="#3b82f6",
                            ),
                            text=[f"n={b['count']}" for b in bins],
                            hovertemplate="Confidence: %{x:.2f}<br>Accuracy: %{y:.2f}<br>%{text}<extra></extra>",
                        )
                    )
                    fig_rel.update_layout(
                        title=f"Reliability Diagram (ECE = {fb['ece']:.4f})",
                        template=theme["template"],
                        paper_bgcolor=theme["paper_bgcolor"],
                        plot_bgcolor=theme["plot_bgcolor"],
                        font_color=theme["font_color"],
                        height=300,
                        xaxis=dict(title="Mean Confidence", range=[0, 1.05], gridcolor=theme["grid_color"]),
                        yaxis=dict(title="Empirical Accuracy", range=[0, 1.05], gridcolor=theme["grid_color"]),
                    )
                    st.plotly_chart(
                        fig_rel,
                        width="stretch",
                        alt="Calibration reliability diagram comparing FinBERT confidence against empirical accuracy",
                    )

            # Real error analysis table
            st.markdown(f"**Error Analysis ({eval_report['error_count']} Misclassified Headlines)**")
            if eval_report["errors"]:
                st.dataframe(
                    pd.DataFrame(eval_report["errors"]),
                    width="stretch",
                    hide_index=True,
                    alt="Misclassified headlines from the evaluation benchmark with true and predicted probabilities",
                )
            else:
                st.success("Zero misclassifications on this benchmark.")

            st.download_button(
                label="Download Benchmark Results (JSON)",
                icon=":material/download:",
                data=json.dumps(eval_report, indent=2).encode("utf-8"),
                file_name="evaluation_results.json",
                mime="application/json",
                width="content",
                key="download_eval_json",
            )
        else:
            st.info(
                "No precomputed `evaluation_results.json` found. "
                "Run `python evaluation.py` locally to generate measured metrics."
            )

        # ---- Custom Labeled CSV Evaluation ----
        with st.expander("Benchmark FinBERT on Your Own Labeled CSV"):
            st.caption(
                "Upload a CSV containing `Headline` and `Label` columns "
                "(`positive`, `neutral`, `negative`)."
            )
            uploaded_eval = st.file_uploader(
                "Upload labeled CSV",
                type=["csv"],
                key="custom_eval_uploader",
            )
            if uploaded_eval is not None and st.button(
                "Evaluate Uploaded Dataset",
                width="content",
                key="run_custom_eval_btn",
            ):
                max_upload_bytes = 2 * 1024 * 1024  # 2 MB safety cap
                max_upload_rows = 250               # Keep CPU inference responsive
                if uploaded_eval.size > max_upload_bytes:
                    st.error("Uploaded CSV exceeds the 2 MB size limit. Please upload a smaller dataset.")
                else:
                    try:
                        custom_df = load_evaluation_dataset(uploaded_eval)
                        if len(custom_df) > max_upload_rows:
                            st.error(
                                f"Uploaded CSV has {len(custom_df)} rows (limit: {max_upload_rows}). "
                                "Trim the file to keep CPU evaluation responsive."
                            )
                        else:
                            with st.spinner(f"Evaluating FinBERT on {len(custom_df)} uploaded rows..."):
                                st.session_state["custom_eval_result"] = evaluate_model(
                                    custom_df,
                                    dataset_name=html.escape(uploaded_eval.name),
                                )
                    except ValueError as val_exc:
                        st.error(f"Invalid CSV format: {val_exc}")
                    except Exception as exc:
                        logger.exception("Custom evaluation failed: %s", exc)
                        st.error("Could not evaluate the uploaded CSV due to an unexpected error.")

            custom_res = st.session_state.get("custom_eval_result")
            if custom_res:
                cfb = custom_res["finbert"]
                cbl = custom_res["keyword_baseline"]
                cc1, cc2, cc3, cc4 = st.columns(4)
                with cc1:
                    st.metric("Custom Accuracy", f"{cfb['accuracy'] * 100:.1f}%")
                with cc2:
                    st.metric("Custom Macro F1", f"{cfb['macro_f1']:.3f}")
                with cc3:
                    st.metric("Baseline Accuracy", f"{cbl['accuracy'] * 100:.1f}%")
                with cc4:
                    st.metric("Custom ECE", f"{cfb['ece']:.4f}")
                st.download_button(
                    label="Download Custom Evaluation (JSON)",
                    icon=":material/download:",
                    data=json.dumps(custom_res, indent=2).encode("utf-8"),
                    file_name=f"custom_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    width="content",
                    key="download_custom_eval_json",
                )

    # ---------------- TAB 5: RAW DATA ----------------
    with tab_raw:
        st.markdown("#### Raw Analysis Data")

        col_json1, col_json2 = st.columns(2)

        with col_json1:
            st.markdown("**Sentiment Analysis Results:**")
            analysis_data = {
                "company_name": company_name,
                "resolved_ticker": result.get("resolved_ticker", ticker),
                "market": result.get("market", primary_meta.get("market", "N/A")),
                "category": result["category"],
                "polarity": result["polarity"],
                "confidence": result["confidence"],
                "probabilities": result.get("probabilities", {}),
                "relevance_score": result["relevance_score"],
                "relevance_reason": result.get("relevance_reason", ""),
                "is_relevant": result["is_relevant"],
                "raw_model_label": result.get("raw_model_label", result.get("raw_sentiment", "N/A")),
                "combined_signal": signal_result["signal"],
                "signal_scores": {
                    "total": signal_result["total_score"],
                    "sentiment": signal_result["sentiment_score"],
                    "technical": signal_result["technical_score"],
                    "has_conflict": signal_result["has_conflict"],
                },
                "jargon_detected": result.get("jargon_detected", []),
                "warnings": result.get("warnings", []),
                "reason": result["reason"],
            }
            st.json(analysis_data)

        with col_json2:
            st.markdown("**Stock Data Summary:**")
            if stock_df is not None and not stock_df.empty:
                start_str = pd.to_datetime(stock_df["Date"].iloc[0]).strftime("%Y-%m-%d")
                end_str = pd.to_datetime(stock_df["Date"].iloc[-1]).strftime("%Y-%m-%d")
                summary_data = {
                    "ticker": ticker,
                    "market": primary_meta.get("market", "N/A"),
                    "currency": currency,
                    "period": period,
                    "data_points": len(stock_df),
                    "date_range": f"{start_str} to {end_str}",
                    "price_range": (
                        f"{format_price(float(stock_df['Low'].min()), currency)} - "
                        f"{format_price(float(stock_df['High'].max()), currency)}"
                    ),
                    "latest_close": format_price(float(stock_df["Close"].iloc[-1]), currency),
                    "total_volume": f"{float(stock_df['Volume'].sum()) / 1e9:.2f}B",
                }
                st.json(summary_data)
            else:
                st.info("No stock data available for the selected ticker.")

        st.divider()

        st.markdown("**Similar Historical Headlines:**")
        matched_df = result.get("matched")
        if matched_df is not None and not matched_df.empty:
            st.dataframe(
                matched_df,
                width="stretch",
                hide_index=True,
                alt="Top matching historical headlines with similarity and FinBERT sentiment scores",
            )
        else:
            st.markdown(
                """
                <div class="analysis-box">
                    <div class="analysis-box-content">No similar historical headlines found in the database.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if stock_df is not None and not stock_df.empty:
            csv_stock = sanitize_csv_dataframe(stock_df).to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download {ticker} Stock Data (CSV)",
                icon=":material/download:",
                data=csv_stock,
                file_name=f"{ticker}_{period}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="content",
                key="download_stock_csv",
            )

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------

st.divider()
st.markdown(
    '<div class="fia-footer" style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;">'
    '<span>Market data provided by Yahoo Finance</span>'
    '<span>AI Engine: ProsusAI/FinBERT</span>'
    '<span>Finance Impact Analyzer &middot; Rohit Mahajan</span>'
    '</div>',
    unsafe_allow_html=True,
)
