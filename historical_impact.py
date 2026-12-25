"""Historical News Impact Analysis (Event-Study Engine) — Phase 4.

Institutional-style safeguards:
- Zero fabricated news, timestamps, or future prices.
- Reuses ``live_news.py``, ``utils.get_stock_data_with_meta()``,
  ``utils.validate_and_correct_ticker()``, and ``utils.get_company_display_name()``.
- Exchange timezone conversion (US ET, India IST, UK, EU, JP, UTC fallback)
  with graceful fallback when OS tzdata is unavailable.
- Strict no-look-ahead-bias trading-session alignment for pre-close,
  post-close, weekend, and holiday news publications.
- Explicit missing/pending horizon reporting and sample-size disclosures.
- Results describe **historical associations**, never causal claims.
"""

from __future__ import annotations

import logging
from datetime import datetime, time as dt_time, timedelta, timezone, tzinfo
from typing import Any

import numpy as np
import pandas as pd

from live_news import (
    HIGH_RELEVANCE_THRESHOLD,
    deduplicate_articles,
    fetch_live_news_cached,
)
from utils import (
    get_company_display_name,
    get_currency_symbol,
    get_stock_data_with_meta,
    validate_and_correct_ticker,
)

logger = logging.getLogger(__name__)

EVENT_HORIZONS: tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_MIN_RELEVANCE_PCT = 40  # Include Medium & High relevance by default
PRE_WINDOW_DAYS = 5


# ---------------------------------------------------------------------------
# TIMEZONE HELPERS (Windows & Linux safe without extra dependencies)
# ---------------------------------------------------------------------------

def _us_eastern_fallback(dt_utc: datetime) -> tzinfo:
    """Approximate US Eastern (EDT/EST) offset if system tzdata is unavailable.

    Uses standard US DST rule (second Sunday in March to first Sunday in November).
    """
    year = dt_utc.year
    # Second Sunday in March
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    first_sun_mar = 1 + (6 - mar1.weekday()) % 7
    second_sun_mar = first_sun_mar + 7
    dst_start = datetime(year, 3, second_sun_mar, 7, 0, tzinfo=timezone.utc)

    # First Sunday in November
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    first_sun_nov = 1 + (6 - nov1.weekday()) % 7
    dst_end = datetime(year, 11, first_sun_nov, 6, 0, tzinfo=timezone.utc)

    if dst_start <= dt_utc < dst_end:
        return timezone(timedelta(hours=-4), name="EDT")
    return timezone(timedelta(hours=-5), name="EST")


def get_market_schedule(resolved_ticker: str) -> dict[str, Any]:
    """Return exchange timezone name, regular close time, and label for a ticker."""
    t = (resolved_ticker or "").strip().upper()
    if t.endswith((".NS", ".BO")) or t in {"^NSEI", "^BSESN"}:
        return {
            "tz_name": "Asia/Kolkata",
            "close_time": dt_time(15, 30),
            "label": "IST (NSE/BSE)",
            "fallback_offset_hours": 5.5,
        }
    if t.endswith(".L"):
        return {
            "tz_name": "Europe/London",
            "close_time": dt_time(16, 30),
            "label": "London (LSE)",
            "fallback_offset_hours": 0.0,
        }
    if t.endswith((".DE", ".PA", ".AS", ".MI", ".MC", ".BR")):
        return {
            "tz_name": "Europe/Berlin",
            "close_time": dt_time(17, 30),
            "label": "CET/CEST (EU)",
            "fallback_offset_hours": 1.0,
        }
    if t.endswith(".T"):
        return {
            "tz_name": "Asia/Tokyo",
            "close_time": dt_time(15, 0),
            "label": "JST (TSE)",
            "fallback_offset_hours": 9.0,
        }
    return {
        "tz_name": "America/New_York",
        "close_time": dt_time(16, 0),
        "label": "ET (US)",
        "fallback_offset_hours": -5.0,
    }


def convert_utc_ts_to_market_time(
    published_ts: float,
    resolved_ticker: str,
) -> tuple[datetime, dict[str, Any]]:
    """Convert a UTC epoch timestamp to the stock exchange's local datetime."""
    schedule = get_market_schedule(resolved_ticker)
    dt_utc = datetime.fromtimestamp(float(published_ts), tz=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(schedule["tz_name"])
        return dt_utc.astimezone(tz), schedule
    except Exception:
        if schedule["tz_name"] == "America/New_York":
            tz_fb = _us_eastern_fallback(dt_utc)
        else:
            tz_fb = timezone(timedelta(hours=float(schedule["fallback_offset_hours"])))
        return dt_utc.astimezone(tz_fb), schedule


# ---------------------------------------------------------------------------
# TRADING-DAY ALIGNMENT (Strict No Look-Ahead Bias)
# ---------------------------------------------------------------------------

def _prepare_price_frame(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV frame to sorted unique trading dates with numeric Close."""
    if stock_df is None or stock_df.empty or "Date" not in stock_df.columns or "Close" not in stock_df.columns:
        return pd.DataFrame(columns=["Date", "Close"])

    df = stock_df.copy()
    dates = pd.to_datetime(df["Date"], errors="coerce")
    try:
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
    except Exception:
        pass
    df["Date"] = dates.dt.normalize()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = (
        df.dropna(subset=["Date", "Close"])
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return df


def align_news_to_trading_sessions(
    published_ts: float,
    resolved_ticker: str,
    price_df: pd.DataFrame,
) -> dict[str, Any]:
    """Align a news publication timestamp to pre-event and first reaction sessions.

    No-look-ahead-bias rules (in the exchange's local timezone):
    - **Trading day, before market close** (``local_time < close``):
      ``pre_idx`` = previous trading session close strictly before ``local_date``;
      ``event_idx`` = ``local_date`` close.
    - **Trading day, at/after market close** (``local_time >= close``):
      ``pre_idx`` = ``local_date`` close (already settled before publication);
      ``event_idx`` = first trading session strictly after ``local_date``.
    - **Weekend or holiday** (``local_date`` not in trading calendar):
      ``pre_idx`` = last trading session strictly before ``local_date``;
      ``event_idx`` = first trading session strictly after ``local_date``.
    """
    if not published_ts or float(published_ts) <= 0:
        return {"aligned": False, "reason": "Missing or invalid publication timestamp."}

    clean_df = _prepare_price_frame(price_df)
    if clean_df.empty:
        return {"aligned": False, "reason": "No valid historical stock prices available."}

    local_dt, schedule = convert_utc_ts_to_market_time(published_ts, resolved_ticker)
    pub_date = pd.Timestamp(local_dt.date())
    close_time: dt_time = schedule["close_time"]
    published_after_close = local_dt.time() >= close_time

    trading_dates = clean_df["Date"].tolist()
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    is_trading_day = pub_date in date_to_idx
    if is_trading_day:
        day_idx = date_to_idx[pub_date]
        if published_after_close:
            timing_label = "After market close (next session reacts)"
            pre_idx: int | None = day_idx
            event_idx: int | None = day_idx + 1 if day_idx + 1 < len(trading_dates) else None
        else:
            timing_label = "Before/during market session (same-day close reacts)"
            pre_idx = day_idx - 1 if day_idx - 1 >= 0 else None
            event_idx = day_idx
    else:
        timing_label = (
            "Weekend publication (next trading session reacts)"
            if local_dt.weekday() >= 5
            else "Market holiday / non-trading day (next session reacts)"
        )
        # Find last session strictly before pub_date and first session strictly after
        before_indices = [i for i, d in enumerate(trading_dates) if d < pub_date]
        after_indices = [i for i, d in enumerate(trading_dates) if d > pub_date]
        pre_idx = before_indices[-1] if before_indices else None
        event_idx = after_indices[0] if after_indices else None

    return {
        "aligned": pre_idx is not None and event_idx is not None,
        "local_datetime_str": local_dt.strftime("%Y-%m-%d %H:%M"),
        "market_tz_label": schedule["label"],
        "market_close_str": close_time.strftime("%H:%M"),
        "is_trading_day": is_trading_day,
        "published_after_close": published_after_close,
        "timing_label": timing_label,
        "pre_idx": pre_idx,
        "event_idx": event_idx,
        "pre_date": trading_dates[pre_idx].strftime("%Y-%m-%d") if pre_idx is not None else None,
        "event_date": trading_dates[event_idx].strftime("%Y-%m-%d") if event_idx is not None else None,
        "reason": (
            ""
            if (pre_idx is not None and event_idx is not None)
            else (
                "No post-event trading session completed yet (event too recent)."
                if pre_idx is not None and event_idx is None
                else "No pre-event trading session available in fetched price range."
            )
        ),
    }


# ---------------------------------------------------------------------------
# SINGLE-EVENT RETURN CALCULATIONS
# ---------------------------------------------------------------------------

def calculate_event_impact(
    article: dict[str, Any],
    resolved_ticker: str,
    stock_df: pd.DataFrame | None,
    horizons: tuple[int, ...] = EVENT_HORIZONS,
) -> dict[str, Any]:
    """Compute post-news price changes & returns for 1, 3, 5, and 10 trading days.

    Formulas (strictly relative to ``P_pre = Close[pre_idx]``):
        - ``abs_change(h) = P_after(h) - P_pre``
        - ``pct_return(h) = ((P_after(h) - P_pre) / P_pre) * 100``
    where ``P_after(h) = Close[event_idx + h - 1]`` (``h = 1`` is the first
    tradable close after the headline became public).
    """
    base_result: dict[str, Any] = {
        "headline": str(article.get("headline", "")),
        "publisher": str(article.get("publisher", "Unknown Publisher")),
        "source": str(article.get("source", "")),
        "url": str(article.get("url", "")),
        "published_at": str(article.get("published_at", "Unknown date")),
        "published_ts": float(article.get("published_ts", 0.0) or 0.0),
        "sentiment": str(article.get("sentiment", "Unavailable")),
        "confidence": float(article.get("confidence", 0.0) or 0.0),
        "polarity": float(article.get("polarity", 0.0) or 0.0),
        "probabilities": article.get("probabilities") or {},
        "relevance_pct": int(article.get("relevance_pct", 0) or 0),
        "relevance_tier": str(article.get("relevance_tier", "Low")),
        "relevance_reason": str(article.get("relevance_reason", "")),
        "resolved_ticker": resolved_ticker,
        "currency": get_currency_symbol(resolved_ticker),
        "alignment": None,
        "pre_price": None,
        "pre_date": None,
        "event_date": None,
        "horizons": {
            h: {
                "trading_days": h,
                "status": "missing",
                "target_date": None,
                "price_after": None,
                "abs_change": None,
                "pct_return": None,
            }
            for h in horizons
        },
        "window_series": [],
        "status": "unavailable",
        "status_note": "",
    }

    if stock_df is None or stock_df.empty:
        base_result["status_note"] = "Historical stock price data unavailable."
        return base_result

    clean_df = _prepare_price_frame(stock_df)
    alignment = align_news_to_trading_sessions(
        base_result["published_ts"], resolved_ticker, clean_df
    )
    base_result["alignment"] = alignment
    base_result["pre_date"] = alignment.get("pre_date")
    base_result["event_date"] = alignment.get("event_date")

    if not alignment.get("aligned"):
        base_result["status"] = "pending_or_unaligned"
        base_result["status_note"] = alignment.get("reason", "Could not align event to trading session.")
        if alignment.get("pre_idx") is not None:
            p_pre_val = float(clean_df["Close"].iloc[alignment["pre_idx"]])
            base_result["pre_price"] = round(p_pre_val, 4) if p_pre_val > 0 else None
        return base_result

    pre_idx = int(alignment["pre_idx"])
    event_idx = int(alignment["event_idx"])
    pre_price = float(clean_df["Close"].iloc[pre_idx])

    if pre_price <= 0 or not np.isfinite(pre_price):
        base_result["status"] = "invalid_price"
        base_result["status_note"] = "Pre-event closing price is missing or zero."
        return base_result

    base_result["pre_price"] = round(pre_price, 4)
    base_result["status"] = "ok"

    n_rows = len(clean_df)
    available_count = 0
    for h in horizons:
        target_idx = event_idx + (h - 1)
        if 0 <= target_idx < n_rows:
            p_after = float(clean_df["Close"].iloc[target_idx])
            if np.isfinite(p_after):
                abs_chg = p_after - pre_price
                pct_ret = (abs_chg / pre_price) * 100.0
                base_result["horizons"][h] = {
                    "trading_days": h,
                    "status": "ok",
                    "target_date": clean_df["Date"].iloc[target_idx].strftime("%Y-%m-%d"),
                    "price_after": round(p_after, 4),
                    "abs_change": round(abs_chg, 4),
                    "pct_return": round(pct_ret, 4),
                }
                available_count += 1
                continue
        base_result["horizons"][h] = {
            "trading_days": h,
            "status": "pending",
            "target_date": None,
            "price_after": None,
            "abs_change": None,
            "pct_return": None,
        }

    # Build event-centered price path ([-PRE_WINDOW_DAYS .. +10] relative to pre_idx)
    start_idx = max(0, pre_idx - PRE_WINDOW_DAYS)
    max_h = max(horizons)
    end_idx = min(n_rows - 1, event_idx + max_h - 1)
    window_series: list[dict[str, Any]] = []
    for idx in range(start_idx, end_idx + 1):
        close_val = float(clean_df["Close"].iloc[idx])
        if not np.isfinite(close_val):
            continue
        if idx <= pre_idx:
            rel_day = idx - pre_idx  # ..., -2, -1, 0 (pre-event baseline)
        else:
            rel_day = idx - event_idx + 1  # +1, +2, ..., +10
        window_series.append({
            "rel_day": rel_day,
            "date": clean_df["Date"].iloc[idx].strftime("%Y-%m-%d"),
            "close": round(close_val, 4),
            "pct_vs_pre": round(((close_val - pre_price) / pre_price) * 100.0, 4),
            "phase": "Pre-event" if idx <= pre_idx else "Post-event",
        })

    base_result["window_series"] = window_series
    if available_count < len(horizons):
        base_result["status_note"] = (
            f"{available_count}/{len(horizons)} post-event horizon(s) available; "
            "longer horizons are pending future trading sessions."
        )
    return base_result


# ---------------------------------------------------------------------------
# MULTIPLE-EVENT AGGREGATION (Sentiment Comparison)
# ---------------------------------------------------------------------------

def aggregate_event_impacts(
    events: list[dict[str, Any]],
    horizons: tuple[int, ...] = EVENT_HORIZONS,
) -> dict[str, Any]:
    """Aggregate historical return associations grouped by FinBERT sentiment.

    Reports mean, median, positive hit rate, valid observation counts, and
    missing/pending counts for every sentiment group and horizon.
    """
    groups = ("Positive", "Neutral", "Negative")
    by_sentiment: dict[str, dict[str, Any]] = {}

    for group in groups:
        grp_events = [e for e in events if e.get("sentiment") == group]
        horizon_stats: dict[int, dict[str, Any]] = {}
        for h in horizons:
            rets = [
                float(e["horizons"][h]["pct_return"])
                for e in grp_events
                if e.get("horizons", {}).get(h, {}).get("status") == "ok"
                and e["horizons"][h]["pct_return"] is not None
            ]
            n_obs = len(rets)
            n_missing = len(grp_events) - n_obs
            if n_obs > 0:
                horizon_stats[h] = {
                    "n_obs": n_obs,
                    "n_missing": n_missing,
                    "mean_pct": round(float(np.mean(rets)), 4),
                    "median_pct": round(float(np.median(rets)), 4),
                    "positive_rate_pct": round(
                        (sum(1 for r in rets if r > 0) / n_obs) * 100.0, 1
                    ),
                }
            else:
                horizon_stats[h] = {
                    "n_obs": 0,
                    "n_missing": n_missing,
                    "mean_pct": None,
                    "median_pct": None,
                    "positive_rate_pct": None,
                }
        by_sentiment[group] = {
            "event_count": len(grp_events),
            "horizons": horizon_stats,
        }

    total_events = len(events)
    aligned_events = sum(1 for e in events if e.get("status") == "ok")
    missing_counts = {
        h: sum(
            1
            for e in events
            if e.get("horizons", {}).get(h, {}).get("status") != "ok"
        )
        for h in horizons
    }

    return {
        "total_events": total_events,
        "aligned_events": aligned_events,
        "unaligned_events": total_events - aligned_events,
        "missing_by_horizon": missing_counts,
        "by_sentiment": by_sentiment,
        "disclaimer": (
            "Historical return averages reflect observed price associations after "
            "published news and do not imply causation."
        ),
    }


# ---------------------------------------------------------------------------
# HIGH-LEVEL ORCHESTRATOR (Reuses live_news + yfinance cached helpers)
# ---------------------------------------------------------------------------

def filter_eligible_historical_news(
    articles: list[dict[str, Any]],
    min_relevance_pct: int = DEFAULT_MIN_RELEVANCE_PCT,
) -> list[dict[str, Any]]:
    """Keep only deduplicated articles with real timestamps and sufficient relevance."""
    eligible: list[dict[str, Any]] = []
    for art in deduplicate_articles(articles):
        ts = float(art.get("published_ts", 0.0) or 0.0)
        rel = int(art.get("relevance_pct", 0) or 0)
        if ts > 0 and rel >= min_relevance_pct:
            eligible.append(art)
    # Sort newest first for selector clarity
    eligible.sort(key=lambda a: float(a.get("published_ts", 0.0)), reverse=True)
    return eligible


def run_historical_impact_study(
    company_query: str,
    existing_articles: list[dict[str, Any]] | None = None,
    min_relevance_pct: int = DEFAULT_MIN_RELEVANCE_PCT,
    period: str = "6mo",
    max_articles: int = 20,
    refresh_token: int = 0,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Run a complete historical event study using real live news & OHLCV prices."""
    resolved, market = validate_and_correct_ticker(company_query)
    if not resolved:
        return {
            "ok": False,
            "error": (
                f"Unrecognized or invalid company/ticker: '{company_query.strip()}'. "
                "Try examples like NVIDIA, Apple, Tesla, Infosys, or RELIANCE.NS."
            ),
            "events": [],
            "aggregation": aggregate_event_impacts([]),
        }

    company_name = get_company_display_name(resolved, company_query)
    currency = get_currency_symbol(resolved)
    pool: list[dict[str, Any]] = list(existing_articles or [])
    providers_used: list[str] = []
    warnings: list[str] = []

    if fetch_live:
        news_bundle = fetch_live_news_cached(
            company_query=resolved,
            provider_mode="auto",
            max_articles=max_articles,
            refresh_token=refresh_token,
        )
        if news_bundle.get("ok"):
            pool.extend(news_bundle.get("articles") or [])
            providers_used = list(news_bundle.get("providers_used") or [])
            warnings.extend(news_bundle.get("errors") or [])
        else:
            warnings.extend(news_bundle.get("errors") or [])

    eligible = filter_eligible_historical_news(pool, min_relevance_pct=min_relevance_pct)
    stock_df, stock_meta = get_stock_data_with_meta(resolved, period=period)
    if stock_meta.get("error"):
        warnings.append(stock_meta["error"])

    events = [
        calculate_event_impact(art, resolved, stock_df)
        for art in eligible
    ]
    aggregation = aggregate_event_impacts(events)

    return {
        "ok": True,
        "resolved_ticker": resolved,
        "company_name": company_name,
        "market": market,
        "currency": currency,
        "period": period,
        "min_relevance_pct": min_relevance_pct,
        "providers_used": providers_used,
        "warnings": warnings,
        "total_pool_count": len(deduplicate_articles(pool)),
        "eligible_count": len(eligible),
        "events": events,
        "aggregation": aggregation,
        "stock_points": 0 if stock_df is None else len(stock_df),
    }


__all__ = [
    "DEFAULT_MIN_RELEVANCE_PCT",
    "EVENT_HORIZONS",
    "HIGH_RELEVANCE_THRESHOLD",
    "aggregate_event_impacts",
    "align_news_to_trading_sessions",
    "calculate_event_impact",
    "convert_utc_ts_to_market_time",
    "filter_eligible_historical_news",
    "get_market_schedule",
    "run_historical_impact_study",
]
