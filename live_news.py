"""Live Financial News fetching, parsing, deduplication, and FinBERT scoring.

Provider architecture (zero hardcoded headlines, zero hardcoded API keys):
1. Optional **Finnhub Company News API** (when ``FINNHUB_API_KEY`` is set in
   ``.streamlit/secrets.toml`` or environment variables).
2. **Yahoo Finance News** (``yfinance.Ticker.news``) — primary zero-key source
   for both US/global and Indian (``.NS`` / ``.BO``) tickers.
3. **Google News RSS** (standard-library ``urllib`` + ``xml.etree.ElementTree``)
   — zero-key fallback/supplement with regional edition selection (India vs US).

Sentiment scoring strictly reuses the existing cached ``ProsusAI/finbert`` model
from ``utils.get_finbert_model()`` without loading a second copy.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import streamlit as st
import yfinance as yf

from utils import (
    TICKER_TO_COMPANY,
    _contains_term,
    _parse_finbert_scores,
    get_company_display_name,
    get_finbert_model,
    get_secret,
    preprocess_headline,
    validate_and_correct_ticker,
)

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; FinanceImpactAnalyzer/1.0; +https://github.com/)"
)
DEFAULT_TIMEOUT_SECONDS = 10
DEFAULT_MAX_ARTICLES = 12


# ---------------------------------------------------------------------------
# NORMALIZATION, URL SAFETY & DEDUPLICATION HELPERS
# ---------------------------------------------------------------------------

def _is_safe_http_url(url: Any) -> bool:
    """Allow only absolute http/https URLs."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped:
        return False
    parsed = urllib.parse.urlparse(stripped)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _normalize_headline_key(headline: str) -> str:
    """Canonical fingerprint for duplicate headline detection."""
    text = headline.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_pub_date(raw_date: Any) -> tuple[str, float]:
    """Convert ISO strings, RFC-2822 RSS dates, or epoch seconds to display string + sort ts."""
    if raw_date is None or raw_date == "":
        return "Unknown date", 0.0

    dt: datetime | None = None
    try:
        if isinstance(raw_date, (int, float)):
            # Guard millisecond epochs vs seconds
            ts = raw_date / 1000.0 if raw_date > 1e12 else float(raw_date)
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        elif isinstance(raw_date, str):
            text = raw_date.strip()
            if not text:
                return "Unknown date", 0.0
            if text.isdigit():
                val = float(text)
                ts = val / 1000.0 if val > 1e12 else val
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            else:
                try:
                    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                except ValueError:
                    dt = parsedate_to_datetime(text)
    except Exception:
        return "Unknown date", 0.0

    if dt is None:
        return "Unknown date", 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M UTC"), dt.timestamp()


def _clean_rss_title(title: str, publisher: str) -> str:
    """Strip trailing ' - Publisher' suffix commonly appended by Google News RSS."""
    clean = title.strip()
    if publisher and publisher != "Unknown Publisher":
        suffix = f" - {publisher}"
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)].strip()
    return clean


def deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate headlines while preserving highest-quality record, newest first."""
    seen: dict[str, dict[str, Any]] = {}
    for art in articles:
        title = str(art.get("headline", "")).strip()
        if not title:
            continue
        key = _normalize_headline_key(title)
        if not key:
            continue

        existing = seen.get(key)
        if existing is None:
            seen[key] = art
        else:
            # Prefer record with a valid URL and newer valid timestamp
            art_has_url = bool(art.get("url"))
            ext_has_url = bool(existing.get("url"))
            if (art_has_url and not ext_has_url) or (
                art_has_url == ext_has_url
                and float(art.get("published_ts", 0.0)) > float(existing.get("published_ts", 0.0))
            ):
                seen[key] = art

    ordered = sorted(
        seen.values(),
        key=lambda item: float(item.get("published_ts", 0.0)),
        reverse=True,
    )
    return ordered


# ---------------------------------------------------------------------------
# PARSERS (Pure & unit-testable)
# ---------------------------------------------------------------------------

def parse_yfinance_news(raw_items: Any, source_label: str = "Yahoo Finance") -> list[dict[str, Any]]:
    """Parse ``yfinance.Ticker.news`` items (supports both 1.x nested and legacy schemas)."""
    if not isinstance(raw_items, list):
        return []

    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        # yfinance >= 0.2.50 / 1.x nests fields inside item["content"]
        content = item.get("content") if isinstance(item.get("content"), dict) else item

        title = content.get("title") or item.get("title") or ""
        if not isinstance(title, str) or not title.strip():
            continue

        # Publisher extraction
        publisher_raw = content.get("provider") or item.get("publisher")
        if isinstance(publisher_raw, dict):
            publisher = str(publisher_raw.get("displayName") or "").strip()
        elif isinstance(publisher_raw, str):
            publisher = publisher_raw.strip()
        else:
            publisher = ""
        if not publisher:
            publisher = "Unknown Publisher"

        # URL extraction (prefer canonicalUrl -> clickThroughUrl -> link)
        url_candidate = ""
        for field in ("canonicalUrl", "clickThroughUrl", "url", "link"):
            val = content.get(field) if field in content else item.get(field)
            if isinstance(val, dict):
                val = val.get("url")
            if isinstance(val, str) and _is_safe_http_url(val):
                url_candidate = val.strip()
                break

        raw_date = (
            content.get("pubDate")
            or content.get("displayTime")
            or item.get("providerPublishTime")
        )
        pub_display, pub_ts = _format_pub_date(raw_date)

        summary = content.get("summary") or content.get("description") or ""
        if not isinstance(summary, str):
            summary = ""

        parsed.append({
            "headline": title.strip(),
            "publisher": publisher,
            "published_at": pub_display,
            "published_ts": pub_ts,
            "url": url_candidate,
            "summary": summary.strip(),
            "source": source_label,
        })

    return parsed


def parse_google_news_rss(xml_bytes: bytes | str, source_label: str = "Google News RSS") -> list[dict[str, Any]]:
    """Parse Google News RSS XML into normalized article dictionaries."""
    if not xml_bytes:
        return []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        logger.warning("Malformed RSS XML: %s", exc)
        return []

    parsed: list[dict[str, Any]] = []
    for item in root.findall("./channel/item"):
        raw_title = (item.findtext("title") or "").strip()
        if not raw_title:
            continue

        source_el = item.find("source")
        publisher = source_el.text.strip() if (source_el is not None and source_el.text) else ""
        if not publisher:
            publisher = "Unknown Publisher"

        headline = _clean_rss_title(raw_title, publisher)
        if not headline:
            continue

        raw_link = (item.findtext("link") or "").strip()
        url = raw_link if _is_safe_http_url(raw_link) else ""

        pub_display, pub_ts = _format_pub_date(item.findtext("pubDate"))

        parsed.append({
            "headline": headline,
            "publisher": publisher,
            "published_at": pub_display,
            "published_ts": pub_ts,
            "url": url,
            "summary": "",
            "source": source_label,
        })

    return parsed


def parse_finnhub_news(payload: Any, source_label: str = "Finnhub API") -> list[dict[str, Any]]:
    """Parse Finnhub ``/api/v1/company-news`` JSON response."""
    if not isinstance(payload, list):
        return []

    parsed: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        headline = str(item.get("headline") or "").strip()
        if not headline:
            continue

        publisher = str(item.get("source") or "").strip() or "Unknown Publisher"
        raw_url = item.get("url")
        url = raw_url.strip() if _is_safe_http_url(raw_url) else ""
        pub_display, pub_ts = _format_pub_date(item.get("datetime"))
        summary = str(item.get("summary") or "").strip()

        parsed.append({
            "headline": headline,
            "publisher": publisher,
            "published_at": pub_display,
            "published_ts": pub_ts,
            "url": url,
            "summary": summary,
            "source": source_label,
        })

    return parsed


# ---------------------------------------------------------------------------
# LIVE FETCHERS (Error & rate-limit resilient, zero fake data)
# ---------------------------------------------------------------------------

def fetch_finnhub_news(
    resolved_ticker: str,
    api_key: str,
    days_back: int = 14,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch company news from Finnhub REST API using a user-supplied secret key."""
    if not api_key:
        return [], "FINNHUB_API_KEY is not configured."

    # Finnhub company-news supports US tickers directly (strip exchange suffix only when US)
    if resolved_ticker.endswith((".NS", ".BO")) or resolved_ticker.startswith("^"):
        return [], "Finnhub free company-news endpoint primarily covers US tickers."

    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days_back)
    params = urllib.parse.urlencode({
        "symbol": resolved_ticker,
        "from": start_date.isoformat(),
        "to": end_date.isoformat(),
        "token": api_key,
    })
    url = f"https://finnhub.io/api/v1/company-news?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        articles = parse_finnhub_news(data)
        return articles, None
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            return [], "Finnhub API rate limit reached (HTTP 429). Please retry shortly."
        if exc.code in {401, 403}:
            return [], "Finnhub API authentication failed. Verify FINNHUB_API_KEY in secrets."
        logger.warning("Finnhub HTTP error %s for %s", exc.code, resolved_ticker)
        return [], f"Finnhub API returned HTTP {exc.code}."
    except Exception as exc:
        logger.warning("Finnhub fetch failed for %s: %s", resolved_ticker, exc)
        return [], "Could not reach Finnhub API (network error or timeout)."


def fetch_yfinance_news(resolved_ticker: str) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch live news for US or Indian stocks from Yahoo Finance."""
    try:
        raw_items = yf.Ticker(resolved_ticker).news
        articles = parse_yfinance_news(raw_items)
        return articles, None
    except Exception as exc:
        msg = str(exc).lower()
        logger.warning("yfinance news fetch failed for %s: %s", resolved_ticker, exc)
        if "429" in msg or "too many requests" in msg or "rate limit" in msg:
            return [], "Yahoo Finance news rate limit reached. Please wait and refresh."
        return [], "Unable to fetch news from Yahoo Finance right now."


def fetch_google_news_rss(
    company_name: str,
    resolved_ticker: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch live financial news from Google News RSS (no API key required)."""
    is_indian = resolved_ticker.endswith((".NS", ".BO")) or resolved_ticker in {"^NSEI", "^BSESN"}
    base_sym = resolved_ticker.split(".")[0].lstrip("^")
    query_term = f'"{company_name}" stock OR {base_sym}' if company_name else f"{base_sym} stock"
    encoded_q = urllib.parse.quote(query_term)

    if is_indian:
        url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"
    else:
        url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"

    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        articles = parse_google_news_rss(xml_bytes)
        return articles, None
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            return [], "Google News RSS rate limit reached (HTTP 429). Please retry shortly."
        logger.warning("Google News RSS HTTP %s for %s", exc.code, resolved_ticker)
        return [], f"Google News RSS returned HTTP {exc.code}."
    except Exception as exc:
        logger.warning("Google News RSS fetch failed for %s: %s", resolved_ticker, exc)
        return [], "Could not reach Google News RSS (network error or timeout)."


# ---------------------------------------------------------------------------
# FINBERT SENTIMENT ENRICHMENT (Reuses existing cached model!)
# ---------------------------------------------------------------------------

def analyze_articles_sentiment(
    articles: list[dict[str, Any]],
    model: Any | None = None,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Run ProsusAI/FinBERT on every retrieved headline using the shared cached model."""
    if not articles:
        return []

    if model is None:
        model = get_finbert_model()

    if model is None:
        enriched: list[dict[str, Any]] = []
        for art in articles:
            copy = dict(art)
            copy.update({
                "sentiment": "Unavailable",
                "confidence": 0.0,
                "polarity": 0.0,
                "probabilities": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
                "sentiment_error": "FinBERT model unavailable",
            })
            enriched.append(copy)
        return enriched

    texts = [preprocess_headline(a.get("headline", "")) or "neutral news" for a in articles]
    all_probs: list[dict[str, float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            raw = model(batch, truncation=True, max_length=512)
            if isinstance(raw, dict) or (len(batch) == 1 and raw and isinstance(raw[0], dict)):
                raw = [raw]
            for item in raw:
                all_probs.append(_parse_finbert_scores(item))
        except Exception as exc:
            logger.warning("FinBERT news batch failed at index %d: %s", i, exc)
            all_probs.extend(
                [{"positive": 0.0, "neutral": 0.0, "negative": 0.0} for _ in batch]
            )

    enriched = []
    for art, probs in zip(articles, all_probs):
        copy = dict(art)
        if not any(probs.values()):
            copy.update({
                "sentiment": "Unavailable",
                "confidence": 0.0,
                "polarity": 0.0,
                "probabilities": probs,
            })
        else:
            top_label = max(probs, key=lambda k: probs[k])
            copy.update({
                "sentiment": top_label.title(),  # Positive / Neutral / Negative
                "confidence": round(float(probs[top_label]), 4),
                "polarity": round(float(probs["positive"] - probs["negative"]), 4),
                "probabilities": {k: round(float(v), 4) for k, v in probs.items()},
            })
        enriched.append(copy)

    return enriched


# ---------------------------------------------------------------------------
# COMPANY RELEVANCE SCORING & FILTERING (Documented 0-100 Methodology)
# ---------------------------------------------------------------------------

HIGH_RELEVANCE_THRESHOLD = 70  # >= 70% classified as "High" relevance

# Common/short names that can appear outside corporate/financial contexts
_AMBIGUOUS_ALIASES: set[str] = {
    "apple", "meta", "target", "shell", "ford", "block", "visa", "square",
    "chase", "tata", "hero", "titan", "itc", "mac", "prime", "spark",
    "threads", "oracle", "coach", "gap", "snap", "uber", "box", "zoom",
}

# Well-known US & Indian companies for unrelated / multi-company detection
_KNOWN_COMPANIES: dict[str, str] = {
    "aapl": "apple",
    "tsla": "tesla",
    "nvda": "nvidia",
    "msft": "microsoft",
    "googl": "google",
    "amzn": "amazon",
    "meta": "meta",
    "nflx": "netflix",
    "amd": "amd",
    "intc": "intel",
    "avgo": "broadcom",
    "qcom": "qualcomm",
    "orcl": "oracle",
    "crm": "salesforce",
    "adbe": "adobe",
    "pltr": "palantir",
    "uber": "uber",
    "lyft": "lyft",
    "abnb": "airbnb",
    "pypl": "paypal",
    "coin": "coinbase",
    "jpm": "jpmorgan",
    "gs": "goldman sachs",
    "bac": "bank of america",
    "wmt": "walmart",
    "dis": "disney",
    "ba": "boeing",
    "f": "ford",
    "pfe": "pfizer",
    "reliance": "reliance",
    "tcs": "tcs",
    "infy": "infosys",
    "wipro": "wipro",
    "hdfcbank": "hdfc",
    "icicibank": "icici",
    "sbin": "sbi",
    "bhartiartl": "airtel",
    "adanient": "adani",
    "hcltech": "hcl",
    "maruti": "maruti",
    "tatamotors": "tata motors",
    "tatasteel": "tata steel",
}

# Extra tickers/names that frequently appear as unrelated noise on feeds
_EXTRA_COMPETITOR_TERMS: list[str] = [
    "nuscale", "palantir", "snowflake", "cloudflare", "rivian", "lucid",
    "gamestop", "amc", "robinhood", "alibaba", "byd", "nio", "xpeng",
    "coforge", "ltimindtree", "persistent", "zomato", "paytm", "nykaa",
]

_FINANCIAL_CONTEXT_TERMS: list[str] = [
    "stock", "stocks", "share", "shares", "market", "markets", "trading",
    "earnings", "revenue", "revenues", "sales", "profit", "profits", "loss", "losses", "eps",
    "beats", "beat", "misses", "miss", "estimates", "raises", "cuts", "slashes",
    "guidance", "outlook", "forecast", "dividend", "buyback", "valuation",
    "analyst", "rating", "upgrade", "downgrade", "price target", "ipo",
    "merger", "acquisition", "deal", "contract", "quarter", "quarterly",
    "fiscal", "investor", "investors", "equity", "equities", "sec", "sebi",
    "nasdaq", "nyse", "nse", "bse", "etf", "rally", "surge", "plunge",
    "tumble", "selloff", "lawsuit", "antitrust", "recall", "regulation",
    "regulatory", "tariff", "tariffs", "chip", "chips", "ai", "gpu",
    "data center", "cloud", "ev", "delivery", "deliveries", "ceo", "cfo",
    "board", "capex", "margin", "margins", "debt", "credit", "split",
]

_NON_BUSINESS_TERMS: list[str] = [
    "recipe", "cooking", "concert", "album", "movie", "film", "actor",
    "actress", "celebrity", "gossip", "sports", "football", "cricket",
    "soccer", "weather", "horoscope", "fashion", "wedding", "restaurant",
]


def _get_target_aliases(resolved_ticker: str, company_name: str) -> tuple[list[str], set[str]]:
    """Build ordered target aliases and normalized set for matching."""
    base = resolved_ticker.split(".")[0].lstrip("^").lower()
    aliases = set(TICKER_TO_COMPANY.get(base, []))
    aliases.add(base)

    # Add cleaned display company name (strip parenthetical like "(Google)")
    if company_name:
        clean_cn = re.sub(r"\([^)]*\)", " ", company_name)
        clean_cn = re.sub(r"\s+", " ", clean_cn).strip().lower()
        if clean_cn:
            aliases.add(clean_cn)
        # Keep first distinctive word if multi-word company name
        parts = clean_cn.split()
        if parts and len(parts[0]) >= 3 and parts[0] not in {"the", "bank", "state", "tata", "global"}:
            aliases.add(parts[0])

    # Sort longest-first so specific phrases match before short tickers
    ordered = sorted((a for a in aliases if len(a) >= 2), key=len, reverse=True)
    return ordered, set(ordered)


def _first_match_word_index(text_lower: str, terms: list[str]) -> int | None:
    """Return 0-based word index of earliest boundary match, or None."""
    best: int | None = None
    for term in terms:
        escaped = re.escape(term)
        match = re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_lower)
        if match:
            word_idx = len(text_lower[: match.start()].split())
            if best is None or word_idx < best:
                best = word_idx
    return best


def _find_other_companies(
    headline_lower: str,
    target_base: str,
    target_alias_set: set[str],
) -> list[str]:
    """Identify other distinct major companies named in the headline."""
    found: list[str] = []
    seen: set[str] = set()

    for code, display in _KNOWN_COMPANIES.items():
        if code == target_base or display in target_alias_set:
            continue
        code_aliases = set(TICKER_TO_COMPANY.get(code, [])) | {code, display}
        # Skip if any alias overlaps target company (e.g. GOOG vs GOOGL)
        if code_aliases & target_alias_set:
            continue
        if any(_contains_term(headline_lower, term) for term in (display, code) if len(term) >= 2):
            if display not in seen:
                seen.add(display)
                found.append(display.title())

    for extra in _EXTRA_COMPETITOR_TERMS:
        if extra in target_alias_set:
            continue
        if _contains_term(headline_lower, extra) and extra not in seen:
            seen.add(extra)
            found.append(extra.title())

    return found


def score_article_relevance(
    article: dict[str, Any],
    resolved_ticker: str,
    company_name: str = "",
) -> dict[str, Any]:
    """Score how genuinely relevant a single article is to the searched company.

    Transparent 0-100 point methodology:
    - Direct headline match (name/ticker/alias): +50
    - Summary-only mention (when headline misses): +20 (flagged incidental)
    - Financial context keywords: +7 each, capped at +20
    - Headline focus bonus (match in first 5 words): +15
    - Ambiguous-name penalty (generic term w/o finance context): -15
    - Unrelated / multi-company penalties:
        * No target in headline + other company in headline: -25
        * Target + 2 or more other companies (listicle/roundup): -15 (incidental)
        * Comparative headline where target appears after another company: -10
    - Non-business noise penalty: -25

    Tiers:
    - High: >= 70%
    - Medium: 40% - 69%
    - Incidental: 20% - 39%
    - Low: < 20%
    """
    headline = str(article.get("headline") or "").strip()
    summary = str(article.get("summary") or "").strip()
    h_lower = headline.lower()
    s_lower = summary.lower()
    combined_lower = f"{h_lower} {s_lower}".strip()

    target_base = resolved_ticker.split(".")[0].lstrip("^").lower()
    aliases, alias_set = _get_target_aliases(resolved_ticker, company_name)

    headline_matches = [a for a in aliases if _contains_term(h_lower, a)]
    summary_matches = [a for a in aliases if _contains_term(s_lower, a)]
    fin_hits = [kw for kw in _FINANCIAL_CONTEXT_TERMS if _contains_term(combined_lower, kw)]
    noise_hits = [kw for kw in _NON_BUSINESS_TERMS if _contains_term(h_lower, kw)]
    other_companies = _find_other_companies(h_lower, target_base, alias_set)

    # Deduplicate overlapping matched aliases for cleaner explanation text
    display_h_matches = list(dict.fromkeys(headline_matches))[:3]
    points = 0
    reasons: list[str] = []
    is_incidental = False
    is_multi_company = False

    # 1. Direct target match vs summary-only incidental match
    if headline_matches:
        points += 50
        reasons.append(f"Headline matches {', '.join(display_h_matches)}")
        first_idx = _first_match_word_index(h_lower, headline_matches)
        if first_idx is not None and first_idx <= 4:
            points += 15
            reasons.append("Company is a lead focus in headline")
    elif summary_matches:
        points += 20
        is_incidental = True
        reasons.append(f"Mentioned only in snippet/summary ({summary_matches[0]}), not headline")
    else:
        reasons.append("Company name/ticker not found in headline or summary")

    # 2. Financial context
    if fin_hits:
        fin_pts = min(20, len(fin_hits) * 7)
        points += fin_pts
        reasons.append(f"{len(fin_hits)} financial context term(s)")

    # 3. Ambiguous company name safeguard (e.g., "apple pie", "target audience")
    if headline_matches and all(m in _AMBIGUOUS_ALIASES for m in headline_matches) and len(fin_hits) == 0:
        points -= 15
        is_incidental = True
        reasons.append("Ambiguous name without financial context")

    # 4. Multi-company / unrelated-ticker checks
    if other_companies:
        if not headline_matches:
            points -= 25
            is_multi_company = True
            reasons.append(f"Headline focuses on unrelated company ({', '.join(other_companies[:2])})")
        elif len(other_companies) >= 2:
            points -= 15
            is_multi_company = True
            is_incidental = True
            reasons.append(f"Multi-company roundup ({', '.join(other_companies[:3])})")
        else:
            # Single other company alongside target — check who leads the headline
            is_multi_company = True
            other_terms = [c.lower() for c in other_companies]
            t_idx = _first_match_word_index(h_lower, headline_matches)
            o_idx = _first_match_word_index(h_lower, other_terms)
            if t_idx is not None and o_idx is not None and o_idx < t_idx:
                points -= 10
                is_incidental = True
                reasons.append(f"Comparative mention after {other_companies[0]}")
            else:
                reasons.append(f"Also mentions {other_companies[0]}")

    # 5. Non-business noise check
    if noise_hits:
        points -= 25
        reasons.append(f"Non-business keyword(s): {', '.join(noise_hits[:2])}")

    pct = max(0, min(100, int(round(points))))
    if pct >= HIGH_RELEVANCE_THRESHOLD:
        tier = "High"
    elif pct >= 40:
        tier = "Medium"
    elif pct >= 20:
        tier = "Incidental"
    else:
        tier = "Low"

    return {
        "relevance_score": round(pct / 100.0, 4),
        "relevance_pct": pct,
        "relevance_tier": tier,
        "is_highly_relevant": pct >= HIGH_RELEVANCE_THRESHOLD,
        "is_incidental": is_incidental,
        "is_multi_company": is_multi_company,
        "other_companies": other_companies[:3],
        "relevance_reason": "; ".join(reasons),
    }


def enrich_articles_relevance(
    articles: list[dict[str, Any]],
    resolved_ticker: str,
    company_name: str = "",
) -> list[dict[str, Any]]:
    """Attach relevance score, tier, flags, and reason to every article."""
    enriched: list[dict[str, Any]] = []
    for art in articles:
        copy = dict(art)
        copy.update(score_article_relevance(art, resolved_ticker, company_name))
        enriched.append(copy)
    # Sort by relevance descending, then newest first
    enriched.sort(
        key=lambda a: (int(a.get("relevance_pct", 0)), float(a.get("published_ts", 0.0))),
        reverse=True,
    )
    return enriched


def filter_live_news_articles(
    articles: list[dict[str, Any]],
    sentiments: list[str] | set[str] | None = None,
    highly_relevant_only: bool = False,
) -> list[dict[str, Any]]:
    """Apply combined sentiment and 'Highly Relevant Only' filters cleanly."""
    if not articles:
        return []
    active_sents = set(sentiments) if sentiments is not None else {"Positive", "Neutral", "Negative"}
    if not active_sents:
        return []

    filtered: list[dict[str, Any]] = []
    for art in articles:
        if highly_relevant_only and not bool(art.get("is_highly_relevant", False)):
            continue
        if str(art.get("sentiment", "")) not in active_sents:
            continue
        filtered.append(art)
    return filtered


def summarize_news_sentiment(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute real aggregate sentiment & relevance counts and average polarity."""
    total = len(articles)
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    polarities: list[float] = []
    highly_relevant_count = 0
    relevance_pcts: list[int] = []

    for art in articles:
        sent = str(art.get("sentiment", ""))
        if sent in counts:
            counts[sent] += 1
            polarities.append(float(art.get("polarity", 0.0)))
        if art.get("is_highly_relevant"):
            highly_relevant_count += 1
        if "relevance_pct" in art:
            relevance_pcts.append(int(art.get("relevance_pct", 0)))

    scored = sum(counts.values())
    avg_polarity = round(sum(polarities) / scored, 4) if scored > 0 else 0.0
    avg_relevance_pct = round(sum(relevance_pcts) / len(relevance_pcts), 1) if relevance_pcts else 0.0
    dominant = max(counts, key=lambda k: counts[k]) if scored > 0 else "N/A"

    return {
        "total": total,
        "scored": scored,
        "counts": counts,
        "avg_polarity": avg_polarity,
        "avg_relevance_pct": avg_relevance_pct,
        "highly_relevant_count": highly_relevant_count,
        "dominant_sentiment": dominant,
    }


# ---------------------------------------------------------------------------
# ORCHESTRATOR (Cached with TTL + explicit refresh support)
# ---------------------------------------------------------------------------

def _fetch_live_news_uncached(
    company_query: str,
    provider_mode: str = "auto",
    max_articles: int = DEFAULT_MAX_ARTICLES,
) -> dict[str, Any]:
    """Core pipeline: resolve ticker -> fetch real news -> deduplicate -> FinBERT."""
    resolved, market = validate_and_correct_ticker(company_query)
    if not resolved:
        return {
            "ok": False,
            "query": company_query,
            "resolved_ticker": None,
            "company_name": None,
            "market": None,
            "providers_used": [],
            "errors": [
                f"Unrecognized or invalid company/ticker: '{company_query.strip()}'. "
                "Try examples like NVIDIA, Apple, Tesla, Infosys, Reliance, or RELIANCE.NS."
            ],
            "articles": [],
            "summary": summarize_news_sentiment([]),
            "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }

    company_name = get_company_display_name(resolved, company_query)
    collected: list[dict[str, Any]] = []
    providers_used: list[str] = []
    errors: list[str] = []

    finnhub_key = get_secret("FINNHUB_API_KEY")

    def _run_finnhub() -> None:
        if not finnhub_key:
            errors.append(
                "FINNHUB_API_KEY is not configured. Add it to .streamlit/secrets.toml "
                "or switch provider to Auto / Yahoo Finance / Google News RSS."
            )
            return
        arts, err = fetch_finnhub_news(resolved, finnhub_key)
        if err:
            errors.append(err)
        if arts:
            collected.extend(arts)
            providers_used.append("Finnhub API")

    def _run_yfinance() -> None:
        arts, err = fetch_yfinance_news(resolved)
        if err:
            errors.append(err)
        if arts:
            collected.extend(arts)
            providers_used.append("Yahoo Finance")

    def _run_rss() -> None:
        arts, err = fetch_google_news_rss(company_name, resolved)
        if err:
            errors.append(err)
        if arts:
            collected.extend(arts)
            providers_used.append("Google News RSS")

    mode = provider_mode.lower()
    if mode == "finnhub":
        _run_finnhub()
    elif mode == "yahoo":
        _run_yfinance()
    elif mode == "rss":
        _run_rss()
    else:
        # Auto mode: Finnhub (if key configured) -> Yahoo Finance -> Google News RSS fallback
        if finnhub_key:
            _run_finnhub()
        _run_yfinance()
        # Supplement with Google News RSS if few *highly relevant* articles came back
        pre_dedup = deduplicate_articles(collected)
        pre_scored = enrich_articles_relevance(pre_dedup, resolved, company_name)
        hr_count = sum(1 for a in pre_scored if a.get("is_highly_relevant"))
        if hr_count < min(4, max_articles // 2) or len(pre_dedup) < max(6, max_articles // 2):
            _run_rss()

    deduped = deduplicate_articles(collected)
    scored_relevance = enrich_articles_relevance(deduped, resolved, company_name)[:max_articles]
    analyzed = analyze_articles_sentiment(scored_relevance) if scored_relevance else []

    return {
        "ok": True,
        "query": company_query.strip(),
        "resolved_ticker": resolved,
        "company_name": company_name,
        "market": market,
        "providers_used": providers_used,
        "errors": errors,
        "articles": analyzed,
        "summary": summarize_news_sentiment(analyzed),
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


@st.cache_data(ttl="10m", show_spinner=False)
def fetch_live_news_cached(
    company_query: str,
    provider_mode: str = "auto",
    max_articles: int = DEFAULT_MAX_ARTICLES,
    refresh_token: int = 0,
) -> dict[str, Any]:
    """Cached live news retrieval & FinBERT sentiment analysis (10-minute TTL).

    Increment ``refresh_token`` to bypass cache on explicit user refresh.
    """
    _ = refresh_token
    return _fetch_live_news_uncached(
        company_query=company_query,
        provider_mode=provider_mode,
        max_articles=max_articles,
    )
