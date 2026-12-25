"""Core NLP, ticker resolution, market data, and similarity utilities.

Architecture notes (Phase 1 stabilization):
- Pure helper logic is decoupled from Streamlit rendering wherever practical
  so modules stay testable and ready for future phases (Explainable AI,
  live news ingestion, historical impact analysis, research assistant).
- Cross-platform paths are resolved relative to the repository root.
- Secrets access is centralized via ``get_secret()`` using Streamlit secrets
  with environment-variable fallback and no hardcoded credentials.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import yfinance as yf

logger = logging.getLogger(__name__)

# Repository root for cross-platform file resolution (Windows, Linux, Cloud)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_NEWS_PATH = BASE_DIR / "news.csv"

# Model configuration (pinned ID; revision can be overridden via secrets/env)
FINBERT_MODEL_NAME = "ProsusAI/finbert"

# Valid ticker symbol pattern (supports ^GSPC, BRK-B, RELIANCE.NS, M&M.NS, etc.)
_TICKER_FORMAT_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=&]{0,14}$")

# Common corporate suffixes stripped when resolving full company names
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|"
    r"group|holdings|holding|class\s+[a-z]|the)\b\.?",
    re.IGNORECASE,
)


def resolve_data_path(filepath: str | os.PathLike[str]) -> Path:
    """Resolve a data path relative to the project root across platforms."""
    path = Path(filepath)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (BASE_DIR / path).resolve()


def get_secret(key: str, default: str | None = None) -> str | None:
    """Safely fetch a secret from ``st.secrets`` with environment fallback.

    Ready for future phases (live news API keys, LLM keys) without failing
    when ``.streamlit/secrets.toml`` is absent in local or public demo runs.
    """
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            value = st.secrets[key]
            return str(value) if value is not None else default
    except Exception:
        # Secrets file may not exist in local/public runs.
        pass
    return os.getenv(key, default)


def _contains_term(text_lower: str, term: str) -> bool:
    """Match ``term`` on word boundaries to avoid substring false positives.

    Prevents matches like ``'ev'`` in ``'revenue'``, ``'ai'`` in ``'said'``,
    ``'itc'`` in ``'pitch'``, or ``'loss'`` in ``'blossom'``.
    """
    if not text_lower or not term:
        return False
    term_lower = term.strip().lower()
    if not term_lower:
        return False
    escaped = re.escape(term_lower)
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_lower) is not None


def _normalize_company_query(raw: str) -> str:
    """Normalize a user-supplied company name or ticker for lookup."""
    text = raw.strip().upper()
    text = re.sub(r"[,'\"()]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_company_suffixes(normalized: str) -> str:
    """Remove trailing/leading corporate designators like Inc., Corp., Ltd."""
    cleaned = _COMPANY_SUFFIX_RE.sub(" ", normalized)
    cleaned = re.sub(r"[.,]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().upper()
    return cleaned


# ---------------------------------------------------------------------------
# SENTIMENT MODEL - FinBERT (CPU-safe, cached once per server process)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_finbert_model():
    """Load ProsusAI/finbert ONCE and cache it across sessions.

    Uses CPU when CUDA is unavailable (matching Streamlit Community Cloud and
    CPU-only PyTorch installs) and returns all class probabilities so polarity
    and confidence reflect the full softmax distribution.
    """
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        revision = get_secret("FINBERT_REVISION")
        kwargs: dict[str, Any] = {
            "task": "sentiment-analysis",
            "model": FINBERT_MODEL_NAME,
            "device": device,
            "top_k": None,
        }
        if revision:
            kwargs["revision"] = revision
        return pipeline(**kwargs)
    except Exception as exc:
        logger.exception("Failed to load FinBERT model: %s", exc)
        return None


def _parse_finbert_scores(raw_output: Any) -> dict[str, float]:
    """Normalize Hugging Face pipeline output into lowercase class probs.

    Handles both single-item and batched outputs across transformers 4.x/5.x
    (list[dict], list[list[dict]], or single dict).
    """
    scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    items: list[Any]
    if isinstance(raw_output, dict):
        items = [raw_output]
    elif isinstance(raw_output, list):
        if raw_output and isinstance(raw_output[0], list):
            items = raw_output[0]
        else:
            items = raw_output
    else:
        return scores

    for entry in items:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", "")).strip().lower()
        score = float(entry.get("score", 0.0))
        if label in scores:
            scores[label] = max(0.0, min(1.0, score))

    total = sum(scores.values())
    if total > 0:
        # Ensure proper probability normalization even if single label returned.
        if total > 1.01 or (len(items) == 3 and abs(total - 1.0) > 1e-3):
            scores = {k: v / total for k, v in scores.items()}
    return scores


# ---------------------------------------------------------------------------
# TEXT PREPROCESSING
# ---------------------------------------------------------------------------

def preprocess_headline(headline: Any) -> str:
    """Clean and normalize headline text before analysis.

    Handles non-ASCII characters/emojis, URLs, repeated punctuation, and
    extra whitespace.
    """
    if not headline or not isinstance(headline, str):
        return ""

    cleaned = headline.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)
    cleaned = re.sub(r"([!?.]){2,}", r"\1", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()


# ---------------------------------------------------------------------------
# FINANCIAL JARGON DETECTION
# ---------------------------------------------------------------------------

FINANCIAL_JARGON: dict[str, list[str]] = {
    "positive": [
        "beats estimates", "exceeds expectations", "raises guidance", "upgrades forecast",
        "strong demand", "record profit", "record revenue", "record high", "record earnings",
        "raises capital", "secures funding", "wins contract", "signs deal", "major deal",
        "outperforms", "market share gains", "subscriber growth", "user growth",
        "cost cutting success", "margin expansion", "debt reduction", "profitability",
        "buyback", "stock buyback", "dividend increase", "dividend hike",
        "rating upgrade", "overweight", "buy rating", "upgrade",
        "regulatory approval", "green light", "approved", "approval",
        "expansion", "milestone", "breakthrough", "innovation",
        "strategic alliance", "joint venture", "partnership", "collaboration",
        "positive results", "strong quarter", "robust performance", "surges", "soars",
    ],
    "negative": [
        "misses estimates", "below expectations", "cuts guidance", "lowers forecast", "slashes outlook",
        "weak demand", "revenue decline", "profit warning", "net loss", "losses", "loss",
        "burns cash", "cash burn", "dilutes shares", "share dilution", "loses market share",
        "margin pressure", "margin compression", "cost overruns", "debt increase", "covenant breach",
        "dividend cut", "suspends dividend", "rating downgrade", "underweight", "underperform", "downgrade",
        "layoffs", "job cuts", "restructuring", "plant closure", "shutdown",
        "investigation", "probe", "scrutiny", "inquiry",
        "lawsuit", "litigation", "legal action", "sued",
        "product recall", "safety recall", "recall",
        "safety concerns", "safety issues", "defect",
        "regulatory scrutiny", "regulatory action", "penalty", "fine",
        "bankruptcy", "insolvency", "chapter 11",
        "disappointing", "struggling", "headwinds", "plummets", "plunges", "crashes",
        "delay", "postponed", "suspended", "halted",
    ],
}


def detect_financial_jargon(headline: str) -> tuple[str, float, list[str]]:
    """Detect domain financial jargon using word-boundary matching.

    Returns: ``(jargon_sentiment, confidence_boost, matched_terms)``
    """
    if not headline or not isinstance(headline, str):
        return "NEUTRAL", 0.0, []

    headline_lower = headline.lower()
    positive_matches = [t for t in FINANCIAL_JARGON["positive"] if _contains_term(headline_lower, t)]
    negative_matches = [t for t in FINANCIAL_JARGON["negative"] if _contains_term(headline_lower, t)]

    # Deduplicate overlapping substrings where a longer phrase already matched.
    positive_matches = _dedupe_subphrases(positive_matches)
    negative_matches = _dedupe_subphrases(negative_matches)

    if positive_matches and negative_matches:
        return "MIXED", 0.0, positive_matches + negative_matches

    if len(positive_matches) >= 2:
        return "POSITIVE", 0.08, positive_matches
    if len(positive_matches) == 1:
        return "POSITIVE", 0.05, positive_matches

    if len(negative_matches) >= 2:
        return "NEGATIVE", 0.08, negative_matches
    if len(negative_matches) == 1:
        return "NEGATIVE", 0.05, negative_matches

    return "NEUTRAL", 0.0, []


def _dedupe_subphrases(terms: list[str]) -> list[str]:
    """Keep longer specific phrases when a shorter phrase is contained inside."""
    kept: list[str] = []
    for term in sorted(set(terms), key=len, reverse=True):
        if not any(term in longer for longer in kept):
            kept.append(term)
    return kept


# ---------------------------------------------------------------------------
# TICKER / COMPANY-NAME RESOLUTION & CURRENCY
# ---------------------------------------------------------------------------

# US / Global company name → ticker symbol
US_COMPANY_TO_TICKER: dict[str, str] = {
    "APPLE": "AAPL",
    "TESLA": "TSLA",
    "NVIDIA": "NVDA",
    "MICROSOFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "AMAZON": "AMZN",
    "META": "META",
    "META PLATFORMS": "META",
    "FACEBOOK": "META",
    "NETFLIX": "NFLX",
    "AMD": "AMD",
    "ADVANCED MICRO DEVICES": "AMD",
    "INTEL": "INTC",
    "BROADCOM": "AVGO",
    "QUALCOMM": "QCOM",
    "ORACLE": "ORCL",
    "SALESFORCE": "CRM",
    "ADOBE": "ADBE",
    "IBM": "IBM",
    "CISCO": "CSCO",
    "PALANTIR": "PLTR",
    "UBER": "UBER",
    "LYFT": "LYFT",
    "AIRBNB": "ABNB",
    "PAYPAL": "PYPL",
    "COINBASE": "COIN",
    "VISA": "V",
    "MASTERCARD": "MA",
    "JPMORGAN": "JPM",
    "JP MORGAN": "JPM",
    "JPMORGAN CHASE": "JPM",
    "GOLDMAN SACHS": "GS",
    "MORGAN STANLEY": "MS",
    "BANK OF AMERICA": "BAC",
    "CITIGROUP": "C",
    "WELLS FARGO": "WFC",
    "BERKSHIRE": "BRK-B",
    "BERKSHIRE HATHAWAY": "BRK-B",
    "WALMART": "WMT",
    "COSTCO": "COST",
    "TARGET": "TGT",
    "HOME DEPOT": "HD",
    "DISNEY": "DIS",
    "WALT DISNEY": "DIS",
    "COCA COLA": "KO",
    "COCA-COLA": "KO",
    "PEPSI": "PEP",
    "PEPSICO": "PEP",
    "STARBUCKS": "SBUX",
    "MCDONALDS": "MCD",
    "NIKE": "NKE",
    "BOEING": "BA",
    "FORD": "F",
    "GENERAL MOTORS": "GM",
    "EXXON": "XOM",
    "EXXONMOBIL": "XOM",
    "CHEVRON": "CVX",
    "PFIZER": "PFE",
    "MODERNA": "MRNA",
    "JOHNSON & JOHNSON": "JNJ",
    "ELI LILLY": "LLY",
    "UNITEDHEALTH": "UNH",
    "S&P 500": "SPY",
    "S&P500": "SPY",
    "SP500": "SPY",
    "NASDAQ": "QQQ",
    "NASDAQ 100": "QQQ",
    "DOW JONES": "DIA",
    "TAIWAN SEMICONDUCTOR": "TSM",
    "TSMC": "TSM",
    "SONY": "SONY",
    "SPOTIFY": "SPOT",
    "SHOPIFY": "SHOP",
    "SNOWFLAKE": "SNOW",
    "CROWDSTRIKE": "CRWD",
}

# Indian NSE stocks / aliases → .NS ticker symbol
INDIAN_STOCKS: dict[str, str] = {
    "RELIANCE": "RELIANCE.NS",
    "RELIANCE INDUSTRIES": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "TATA CONSULTANCY": "TCS.NS",
    "TATA CONSULTANCY SERVICES": "TCS.NS",
    "INFY": "INFY.NS",
    "INFOSYS": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "HDFC": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "ICICI": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "SBI": "SBIN.NS",
    "STATE BANK OF INDIA": "SBIN.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "AIRTEL": "BHARTIARTL.NS",
    "ADANIENT": "ADANIENT.NS",
    "ADANI ENTERPRISES": "ADANIENT.NS",
    "ADANI": "ADANIENT.NS",
    "ADANIPORTS": "ADANIPORTS.NS",
    "ADANI PORTS": "ADANIPORTS.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "ASIAN PAINTS": "ASIANPAINT.NS",
    "AXISBANK": "AXISBANK.NS",
    "AXIS BANK": "AXISBANK.NS",
    "BAJAJ-AUTO": "BAJAJ-AUTO.NS",
    "BAJAJ AUTO": "BAJAJ-AUTO.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BAJAJFINSV": "BAJAJFINSV.NS",
    "BAJAJ FINSERV": "BAJAJFINSV.NS",
    "BRITANNIA": "BRITANNIA.NS",
    "CIPLA": "CIPLA.NS",
    "COALINDIA": "COALINDIA.NS",
    "COAL INDIA": "COALINDIA.NS",
    "DIVISLAB": "DIVISLAB.NS",
    "DRREDDY": "DRREDDY.NS",
    "DR REDDY": "DRREDDY.NS",
    "EICHERMOT": "EICHERMOT.NS",
    "GRASIM": "GRASIM.NS",
    "HCLTECH": "HCLTECH.NS",
    "HCL TECHNOLOGIES": "HCLTECH.NS",
    "HCL": "HCLTECH.NS",
    "HEROMOTOCO": "HEROMOTOCO.NS",
    "HERO MOTOCORP": "HEROMOTOCO.NS",
    "HINDALCO": "HINDALCO.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "HINDUSTAN UNILEVER": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "INDUSINDBK": "INDUSINDBK.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "JSW STEEL": "JSWSTEEL.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "KOTAK BANK": "KOTAKBANK.NS",
    "KOTAK": "KOTAKBANK.NS",
    "LT": "LT.NS",
    "LARSEN & TOUBRO": "LT.NS",
    "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS",
    "MARUTI": "MARUTI.NS",
    "MARUTI SUZUKI": "MARUTI.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "NTPC": "NTPC.NS",
    "ONGC": "ONGC.NS",
    "POWERGRID": "POWERGRID.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "TATA MOTORS": "TATAMOTORS.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "TECHM": "TECHM.NS",
    "TECH MAHINDRA": "TECHM.NS",
    "TITAN": "TITAN.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "ULTRATECH CEMENT": "ULTRACEMCO.NS",
    "UPL": "UPL.NS",
    "WIPRO": "WIPRO.NS",
    "ZOMATO": "ETERNAL.NS",
    "NIFTY 50": "^NSEI",
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
}

# Canonical ticker base → company names, executives, and major brands/products
TICKER_TO_COMPANY: dict[str, list[str]] = {
    # US stocks
    "aapl": ["apple", "aapl", "tim cook", "iphone", "ipad", "mac", "macbook", "airpods", "apple watch", "ios"],
    "tsla": ["tesla", "tsla", "elon musk", "model 3", "model y", "model s", "model x", "cybertruck", "powerwall", "supercharger"],
    "msft": ["microsoft", "msft", "satya nadella", "windows", "azure", "xbox", "office", "teams", "copilot"],
    "googl": ["google", "alphabet", "googl", "goog", "sundar pichai", "youtube", "android", "chrome", "gmail", "waymo", "gemini"],
    "goog": ["google", "alphabet", "goog", "googl", "sundar pichai", "youtube", "android", "chrome", "gmail", "waymo", "gemini"],
    "amzn": ["amazon", "amzn", "jeff bezos", "andy jassy", "aws", "prime", "alexa", "kindle"],
    "meta": ["meta", "facebook", "mark zuckerberg", "instagram", "whatsapp", "oculus", "threads", "llama"],
    "nflx": ["netflix", "nflx", "reed hastings", "ted sarandos", "streaming"],
    "nvda": ["nvidia", "nvda", "jensen huang", "geforce", "rtx", "cuda", "blackwell", "hopper", "h100"],
    "amd": ["amd", "advanced micro devices", "lisa su", "ryzen", "radeon", "epyc"],
    "intc": ["intel", "intc", "core processor", "xeon"],
    "avgo": ["broadcom", "avgo", "vmware"],
    "qcom": ["qualcomm", "qcom", "snapdragon"],
    "orcl": ["oracle", "orcl", "larry ellison"],
    "crm": ["salesforce", "crm", "marc benioff"],
    "adbe": ["adobe", "adbe", "photoshop"],
    "pltr": ["palantir", "pltr", "alex karp"],
    "uber": ["uber", "dara khosrowshahi"],
    "abnb": ["airbnb", "abnb", "brian chesky"],
    "pypl": ["paypal", "pypl", "venmo"],
    "coin": ["coinbase", "coin", "brian armstrong"],
    "jpm": ["jpmorgan", "jp morgan", "jamie dimon", "chase"],
    "gs": ["goldman sachs", "goldman"],
    "bac": ["bank of america", "bofa"],
    "pfe": ["pfizer", "pfe"],
    "wmt": ["walmart", "wmt"],
    "dis": ["disney", "walt disney", "bob iger"],
    "ba": ["boeing", "ba"],
    "xom": ["exxon", "exxonmobil", "xom"],
    "spy": ["s&p 500", "s&p", "sp500", "spy"],
    "qqq": ["nasdaq", "qqq", "nasdaq 100"],
    "brk-b": ["berkshire", "berkshire hathaway", "warren buffett"],
    # Indian stocks
    "reliance": ["reliance", "mukesh ambani", "ambani", "jio", "reliance retail", "reliance industries"],
    "tcs": ["tata consultancy", "tcs", "n chandrasekaran", "tata group"],
    "infy": ["infosys", "infy", "salil parekh", "narayana murthy"],
    "hdfcbank": ["hdfc bank", "hdfc", "sashidhar jagdishan"],
    "icicibank": ["icici bank", "icici"],
    "sbin": ["state bank", "sbi", "state bank of india"],
    "bhartiartl": ["bharti airtel", "airtel", "sunil mittal", "bharti"],
    "adanient": ["adani enterprises", "adani", "gautam adani", "adani group"],
    "adaniports": ["adani ports", "adani", "gautam adani"],
    "wipro": ["wipro", "azim premji"],
    "hindunilvr": ["hindustan unilever", "hul", "unilever"],
    "itc": ["itc limited", "itc"],
    "maruti": ["maruti suzuki", "maruti", "suzuki"],
    "tatamotors": ["tata motors", "tata", "jlr", "tata group"],
    "tatasteel": ["tata steel", "tata", "tata group"],
    "hcltech": ["hcl technologies", "hcl", "shiv nadar"],
}


def validate_and_correct_ticker(ticker: str | None) -> tuple[str | None, str | None]:
    """Validate ticker/company name and resolve to a Yahoo Finance symbol.

    Supports:
    - Company names (e.g., ``"Apple"`` → ``"AAPL"``, ``"NVIDIA"`` → ``"NVDA"``,
      ``"Tesla Inc."`` → ``"TSLA"``, ``"Infosys"`` → ``"INFY.NS"``).
    - Direct tickers with exchange suffixes (e.g., ``"RELIANCE.NS"``, ``"TSLA"``).
    - Rejects empty or malformed/unsafe strings containing HTML or invalid chars.

    Returns: ``(resolved_ticker, market_name)`` or ``(None, None)``.
    """
    if not ticker or not isinstance(ticker, str):
        return None, None

    normalized = _normalize_company_query(ticker)
    if not normalized:
        return None, None

    # Exact lookup with and without corporate suffix (e.g., "Apple Inc.")
    stripped = _strip_company_suffixes(normalized)
    for candidate in (normalized, stripped):
        if not candidate:
            continue
        if candidate in INDIAN_STOCKS:
            return INDIAN_STOCKS[candidate], "NSE (India)"
        if candidate in US_COMPANY_TO_TICKER:
            return US_COMPANY_TO_TICKER[candidate], "US/Global"

    # Already has exchange suffix (e.g., RELIANCE.NS, VOD.L)
    if "." in normalized:
        if _TICKER_FORMAT_RE.match(normalized):
            if normalized.endswith(".NS"):
                return normalized, "NSE (India)"
            if normalized.endswith(".BO"):
                return normalized, "BSE (India)"
            return normalized, "International"
        return None, None

    # Index symbol or standard ticker
    if _TICKER_FORMAT_RE.match(normalized):
        return normalized, "US/International"

    # Partial company-name fallback only when safe alpha characters
    if re.match(r"^[A-Z0-9\s&.-]+$", stripped) and len(stripped) >= 3:
        for name, sym in INDIAN_STOCKS.items():
            if stripped == name:
                return sym, "NSE (India)"
        for name, sym in US_COMPANY_TO_TICKER.items():
            if stripped == name:
                return sym, "US/Global"

    return None, None


def get_currency_symbol(ticker: str | None) -> str:
    """Return the display currency symbol implied by the ticker exchange suffix."""
    if not ticker or not isinstance(ticker, str):
        return "$"
    t = ticker.strip().upper()
    if t.endswith((".NS", ".BO")) or t in {"^NSEI", "^BSESN"}:
        return "₹"
    if t.endswith(".L"):
        return "£"
    if t.endswith((".DE", ".PA", ".AS", ".MI", ".MC", ".BR")):
        return "€"
    if t.endswith(".T"):
        return "¥"
    if t.endswith(".TO"):
        return "CA$"
    if t.endswith(".AX"):
        return "A$"
    if t.endswith(".HK"):
        return "HK$"
    return "$"


# ---------------------------------------------------------------------------
# MULTI-COMPANY DETECTION & TEMPORAL CHECK
# ---------------------------------------------------------------------------

def detect_multiple_companies(headline: str, target_ticker: str) -> tuple[bool, str]:
    """Detect comparative headlines involving companies other than the target."""
    if not headline or not target_ticker:
        return False, ""

    company_keywords = [
        # US
        "tesla", "apple", "microsoft", "google", "alphabet", "amazon", "meta", "facebook",
        "netflix", "nvidia", "amd", "intel", "twitter", "uber", "lyft", "airbnb",
        # Indian
        "reliance", "tata", "infosys", "wipro", "adani", "hdfc", "icici",
        "bharti", "airtel", "mahindra", "bajaj", "maruti", "hindalco",
    ]

    headline_lower = headline.lower()
    resolved, _ = validate_and_correct_ticker(target_ticker)
    target_base = (resolved or target_ticker).split(".")[0].lower()

    # Build the set of names that belong to the target company itself so
    # e.g. "google" is NOT flagged as a competitor to GOOGL.
    target_aliases = set(TICKER_TO_COMPANY.get(target_base, [target_base]))
    target_aliases.add(target_base)

    other_companies: list[str] = []
    for comp in company_keywords:
        if comp in target_aliases:
            continue
        if _contains_term(headline_lower, comp):
            other_companies.append(comp)

    if other_companies:
        comparative_words = [
            "vs", "versus", "overtakes", "beats", "outperforms",
            "compared to", "against", "rivalry", "competition", "surpasses",
        ]
        if any(_contains_term(headline_lower, word) for word in comparative_words):
            return True, f"Comparative headline (mentions {', '.join(other_companies[:2])})"

    return False, ""


def check_temporal_relevance(headline: str) -> tuple[bool, str]:
    """Flag headlines referencing years earlier than the prior calendar year."""
    if not headline or not isinstance(headline, str):
        return True, ""

    year_pattern = r"\b(19\d{2}|20\d{2})\b"
    years = re.findall(year_pattern, headline)
    if years:
        current_year = datetime.now().year
        old_years = [int(y) for y in years if int(y) < current_year - 1]
        if old_years:
            return False, f"Historical reference ({min(old_years)})"
    return True, ""


# ---------------------------------------------------------------------------
# RELEVANCE CHECKING
# ---------------------------------------------------------------------------

def check_relevance(headline: str, ticker: str) -> tuple[bool, float, str]:
    """Check whether ``headline`` is relevant to ``ticker`` or its company.

    Uses word-boundary matching against company names, executives, products,
    financial terms, and industry terms.
    Returns: ``(is_relevant, relevance_score, reason)``
    """
    if not headline or not ticker:
        return False, 0.0, "Missing headline or ticker"

    try:
        headline_lower = headline.lower()
        resolved, _ = validate_and_correct_ticker(ticker)
        ticker_base = (resolved or ticker).split(".")[0].lower()

        financial_keywords = [
            "stock", "shares", "market", "trading", "earnings", "revenue", "profit",
            "loss", "sec", "sebi", "fda", "investor", "dividend", "buyback", "merger",
            "acquisition", "ipo", "quarter", "quarterly", "annual", "forecast",
            "guidance", "analyst", "rating", "upgrade", "downgrade", "price target",
            "recall", "lawsuit", "investigation", "regulatory", "compliance",
            "ceo", "cfo", "cto", "executive", "board", "shareholder", "sales", "growth",
            "decline", "bankruptcy", "debt", "credit", "bond", "valuation",
            "ebitda", "pe ratio", "market cap", "stock split", "estimates", "fed",
            "interest rate", "inflation",
        ]

        possible_names = set(TICKER_TO_COMPANY.get(ticker_base, [ticker_base]))
        possible_names.add(ticker_base)
        # Include raw user company name if it cleanly resolved (e.g., "nvidia")
        raw_clean = _strip_company_suffixes(_normalize_company_query(ticker)).lower()
        if raw_clean and len(raw_clean) >= 2:
            possible_names.add(raw_clean)

        ticker_mentioned = any(_contains_term(headline_lower, name) for name in possible_names)
        financial_keyword_count = sum(1 for kw in financial_keywords if _contains_term(headline_lower, kw))

        industry_keywords = [
            "tech", "technology", "automotive", "electric vehicle", "ev",
            "software", "hardware", "pharmaceutical", "banking", "finance",
            "telecom", "energy", "steel", "cement", "fmcg", "retail",
            "cloud", "ai", "artificial intelligence", "semiconductor", "chip", "gpu",
        ]
        industry_mentioned = any(_contains_term(headline_lower, kw) for kw in industry_keywords)

        score = 0.0
        reasons: list[str] = []

        if ticker_mentioned:
            score += 0.6
            reasons.append("Company/executive/brand mentioned")

        if financial_keyword_count > 0:
            score += min(0.3, financial_keyword_count * 0.1)
            reasons.append(f"{financial_keyword_count} financial keyword(s)")

        if industry_mentioned and ticker_mentioned:
            score += 0.1
            reasons.append("Industry context present")

        irrelevant_keywords = [
            "concert", "tour", "album", "movie", "film", "actor", "actress",
            "sports", "game", "match", "weather", "restaurant",
            "recipe", "fashion", "celebrity", "gossip", "wedding", "party",
        ]
        irrelevant_count = sum(1 for kw in irrelevant_keywords if _contains_term(headline_lower, kw))
        if irrelevant_count > 0:
            score -= 0.3
            reasons.append("Non-business keywords detected")

        score = max(0.0, min(1.0, score))
        is_relevant = score >= 0.35
        reason = "; ".join(reasons) if reasons else "No clear relevance indicators"
        return is_relevant, score, reason
    except Exception as exc:
        logger.warning("Error checking relevance: %s", exc)
        return False, 0.0, "Error checking relevance"


# ---------------------------------------------------------------------------
# DATA LOADING & MARKET DATA
# ---------------------------------------------------------------------------

def load_data(filepath: str | os.PathLike[str]) -> pd.DataFrame:
    """Load CSV data and detect headline/date columns (pandas 2.x & 3.x safe)."""
    try:
        path = resolve_data_path(filepath)
        if not path.exists():
            logger.error("CSV file not found: %s", path)
            return pd.DataFrame()

        df = pd.read_csv(path)
        if df.empty:
            logger.warning("CSV file is empty: %s", path)
            return pd.DataFrame()

        possible_headline_cols = [
            "Headline", "headline", "HEADLINE",
            "Title", "title", "TITLE",
            "News", "news", "NEWS",
            "Text", "text", "TEXT",
            "Description", "description", "DESCRIPTION",
            "Article", "article",
        ]
        headline_col = next((col for col in possible_headline_cols if col in df.columns), None)
        if headline_col:
            if headline_col != "Headline":
                df = df.rename(columns={headline_col: "Headline"})
        else:
            # Compatible with both pandas 2.x (object) and pandas 3.x (string/str)
            text_columns = df.select_dtypes(include=["object", "string"]).columns
            if len(text_columns) == 0:
                raise KeyError(
                    f"Could not find a headline column. Available columns: {df.columns.tolist()}"
                )
            df = df.rename(columns={text_columns[0]: "Headline"})

        possible_date_cols = [
            "Date", "date", "DATE", "Time", "time",
            "Timestamp", "timestamp", "Published", "published",
        ]
        date_col = next((col for col in possible_date_cols if col in df.columns), None)
        if date_col and date_col != "Date":
            df = df.rename(columns={date_col: "Date"})
        elif "Date" not in df.columns:
            df["Date"] = pd.Timestamp.now().strftime("%Y-%m-%d")

        return df
    except Exception as exc:
        logger.exception("Error loading data from %s: %s", filepath, exc)
        return pd.DataFrame()


@st.cache_data(ttl="15m", show_spinner=False)
def _fetch_stock_history_cached(
    resolved_ticker: str,
    period: str,
) -> tuple[pd.DataFrame | None, str | None]:
    """Fetch OHLCV history from Yahoo Finance with 15-minute caching.

    No Streamlit UI calls happen inside the cached function.
    """
    try:
        stock = yf.Ticker(resolved_ticker)
        df = stock.history(period=period)

        if df is None or df.empty:
            return None, (
                f"No stock data returned for '{resolved_ticker}'. "
                "Please verify the ticker symbol or company name."
            )

        df = df.reset_index()

        if "Date" not in df.columns:
            for col_name in ("Datetime", "Timestamp", "index", "date"):
                if col_name in df.columns:
                    df = df.rename(columns={col_name: "Date"})
                    break
            else:
                df.insert(
                    0,
                    "Date",
                    pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq="D"),
                )

        if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        # Normalize tz-aware timestamps to naive calendar dates for safe joins/display
        try:
            if getattr(df["Date"].dt, "tz", None) is not None:
                df["Date"] = df["Date"].dt.tz_localize(None)
        except Exception:
            pass

        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            return None, f"Yahoo Finance response missing required columns: {missing_columns}"

        df = df.dropna(subset=["Close", "Date"]).sort_values("Date").reset_index(drop=True)
        if df.empty:
            return None, f"All returned price rows were invalid for '{resolved_ticker}'."

        return df, None
    except Exception as exc:
        msg = str(exc)
        logger.warning("yfinance error for %s (%s): %s", resolved_ticker, period, msg)
        lower = msg.lower()
        if "429" in lower or "too many requests" in lower or "rate limit" in lower:
            return None, "Yahoo Finance rate limit reached. Please wait a moment and try again."
        if "connection" in lower or "timeout" in lower or "timed out" in lower:
            return None, "Network timeout while contacting Yahoo Finance. Please retry."
        return None, f"Could not fetch market data for '{resolved_ticker}'."


def get_stock_data_with_meta(
    ticker: str,
    period: str = "1y",
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Fetch stock data plus resolution metadata without emitting UI side effects."""
    meta: dict[str, Any] = {
        "input_ticker": ticker,
        "resolved_ticker": None,
        "market": None,
        "currency": "$",
        "error": None,
        "tip": None,
    }

    if not ticker or not isinstance(ticker, str):
        meta["error"] = "Invalid ticker symbol or company name provided."
        return None, meta

    resolved, market = validate_and_correct_ticker(ticker)
    if not resolved:
        meta["error"] = (
            f"Unrecognized or invalid ticker/company name: '{ticker.strip()}'. "
            "Try symbols like AAPL, NVDA, TSLA, or RELIANCE.NS."
        )
        return None, meta

    meta["resolved_ticker"] = resolved
    meta["market"] = market
    meta["currency"] = get_currency_symbol(resolved)

    df, err = _fetch_stock_history_cached(resolved, period)
    if err:
        meta["error"] = err
        if market == "US/International" and "." not in resolved and not resolved.startswith("^"):
            meta["tip"] = f"For Indian stocks, try adding .NS (NSE) or .BO (BSE), e.g., {resolved}.NS."
        return None, meta

    # Always return a fresh copy so downstream callers cannot mutate the cache
    return df.copy(), meta


def get_stock_data(ticker: str, period: str = "1y", show_messages: bool = True) -> pd.DataFrame | None:
    """Backward-compatible wrapper returning a stock DataFrame or ``None``."""
    df, meta = get_stock_data_with_meta(ticker, period)
    if show_messages:
        if meta.get("error"):
            st.warning(meta["error"])
            if meta.get("tip"):
                st.info(meta["tip"])
        elif meta["resolved_ticker"] and meta["resolved_ticker"] != ticker.strip().upper():
            st.info(f"Resolved '{ticker.strip()}' to {meta['resolved_ticker']} ({meta['market']}).")
    return df


# ---------------------------------------------------------------------------
# ENHANCED SENTIMENT COMPUTATION - FinBERT with Calibrated Probabilities
# ---------------------------------------------------------------------------

def _classify_from_probs(
    probs: dict[str, float],
    jargon_sentiment: str,
    jargon_boost: float,
    jargon_terms: list[str],
    is_relevant: bool,
    relevance_score: float,
    relevance_reason: str,
    is_comparison: bool,
    comparison_note: str,
    is_current: bool,
    temporal_warning: str,
    ticker_display: str,
) -> dict[str, Any]:
    """Compute calibrated polarity, confidence, and 5-tier label from FinBERT probs.

    Key Phase 1 fix:
    - Expected polarity is ``P(positive) - P(negative)`` in [-1, 1], reflecting
      uncertainty smoothly rather than collapsing abruptly.
    - Financial jargon NEVER unconditionally flips a confident FinBERT prediction.
      It provides a small boost when agreeing, and is noted as a conflicting signal
      when disagreeing with a confident model output.
    """
    p_pos = probs.get("positive", 0.0)
    p_neg = probs.get("negative", 0.0)
    p_neu = probs.get("neutral", 0.0)

    # Top predicted class from FinBERT
    raw_label = max(probs, key=lambda k: probs[k]).upper() if any(probs.values()) else "NEUTRAL"
    top_prob = probs.get(raw_label.lower(), 0.0)
    expected_polarity = max(-1.0, min(1.0, p_pos - p_neg))

    reason_parts: list[str] = []
    if jargon_terms:
        reason_parts.append(f"Financial signals: {', '.join(jargon_terms[:3])}")

    sentiment_label = raw_label
    confidence = top_prob

    # Carefully calibrate with financial jargon (no blind overrides)
    if jargon_sentiment in {"POSITIVE", "NEGATIVE"}:
        if jargon_sentiment == raw_label:
            confidence = min(0.99, top_prob + jargon_boost)
        elif top_prob < 0.60 and abs(expected_polarity) < 0.25:
            # Model is genuinely uncertain — gently tilt with domain signal
            sentiment_label = jargon_sentiment
            confidence = min(0.75, top_prob + jargon_boost)
            shift = 0.12 if jargon_sentiment == "POSITIVE" else -0.12
            expected_polarity = max(-1.0, min(1.0, expected_polarity + shift))
            reason_parts.append(f"Jargon tie-breaker applied ({jargon_sentiment.lower()})")
        else:
            # Respect confident FinBERT prediction and transparently note conflict
            reason_parts.append(f"Keyword cue leaned {jargon_sentiment.lower()} (FinBERT retained)")
    elif jargon_sentiment == "MIXED":
        reason_parts.append("Mixed positive and negative financial keywords detected")

    if is_comparison and comparison_note:
        reason_parts.append(comparison_note)
    if not is_current and temporal_warning:
        reason_parts.append(temporal_warning)

    # Final 5-tier classification
    if not is_relevant:
        final_label = "NEUTRAL"
        final_polarity = 0.0
        reason = f"Low direct relevance to {ticker_display}. {relevance_reason}"
    elif sentiment_label == "NEUTRAL" or (abs(expected_polarity) < 0.15 and confidence < 0.65):
        final_label = "NEUTRAL"
        final_polarity = expected_polarity if abs(expected_polarity) < 0.15 else 0.0
        detail = "; ".join(reason_parts)
        reason = f"Neutral or mixed signal (polarity {final_polarity:+.2f}, {confidence:.2f} confidence)."
        if detail:
            reason = f"{reason} {detail}"
    elif sentiment_label == "POSITIVE":
        if expected_polarity >= 0.70 and confidence >= 0.80 and relevance_score >= 0.65:
            final_label = "STRONG_POSITIVE"
        else:
            final_label = "POSITIVE"
        final_polarity = expected_polarity if expected_polarity > 0 else confidence
        detail = "; ".join(reason_parts)
        reason = f"Positive sentiment ({confidence:.2f} confidence, polarity {final_polarity:+.2f})."
        if detail:
            reason = f"{reason} {detail}"
    else:  # NEGATIVE
        if expected_polarity <= -0.70 and confidence >= 0.80 and relevance_score >= 0.65:
            final_label = "STRONG_NEGATIVE"
        else:
            final_label = "NEGATIVE"
        final_polarity = expected_polarity if expected_polarity < 0 else -confidence
        detail = "; ".join(reason_parts)
        reason = f"Negative sentiment ({confidence:.2f} confidence, polarity {final_polarity:+.2f})."
        if detail:
            reason = f"{reason} {detail}"

    return {
        "label": final_label,
        "polarity": round(final_polarity, 4),
        "confidence": round(confidence, 4),
        "relevance_score": round(relevance_score, 4),
        "relevance_reason": relevance_reason,
        "is_relevant": is_relevant,
        "reason": reason.strip(),
        "raw_sentiment": sentiment_label,
        "raw_model_label": raw_label,
        "jargon_sentiment": jargon_sentiment,
        "is_comparison": is_comparison,
        "temporal_warning": temporal_warning,
        "jargon_detected": jargon_terms[:5],
        "probabilities": {
            "positive": round(p_pos, 4),
            "negative": round(p_neg, 4),
            "neutral": round(p_neu, 4),
        },
    }


def compute_sentiment_enhanced(
    headline: str,
    ticker: str,
    use_finbert: bool = True,
) -> dict[str, Any]:
    """Run FinBERT sentiment analysis with calibrated confidence & context checks."""
    cleaned_headline = preprocess_headline(headline)
    if not cleaned_headline:
        return {
            "label": "NEUTRAL",
            "polarity": 0.0,
            "confidence": 0.0,
            "relevance_score": 0.0,
            "relevance_reason": "No valid headline provided",
            "is_relevant": False,
            "reason": "Invalid or empty headline",
            "raw_sentiment": "NEUTRAL",
            "raw_model_label": "NEUTRAL",
            "jargon_sentiment": "NEUTRAL",
            "is_comparison": False,
            "temporal_warning": "",
            "jargon_detected": [],
            "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
        }

    try:
        is_current, temporal_warning = check_temporal_relevance(cleaned_headline)
        is_comparison, comparison_note = detect_multiple_companies(cleaned_headline, ticker)
        is_relevant, relevance_score, relevance_reason = check_relevance(cleaned_headline, ticker)
        jargon_sentiment, jargon_boost, jargon_terms = detect_financial_jargon(cleaned_headline)

        model = get_finbert_model()
        if model is None:
            return {
                "label": "NEUTRAL",
                "polarity": 0.0,
                "confidence": 0.0,
                "relevance_score": relevance_score,
                "relevance_reason": relevance_reason,
                "is_relevant": is_relevant,
                "reason": "FinBERT model is currently unavailable.",
                "raw_sentiment": "ERROR",
                "raw_model_label": "ERROR",
                "jargon_sentiment": jargon_sentiment,
                "is_comparison": is_comparison,
                "temporal_warning": temporal_warning,
                "jargon_detected": jargon_terms[:5],
                "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
            }

        raw_output = model(cleaned_headline, truncation=True, max_length=512)
        probs = _parse_finbert_scores(raw_output)

        resolved, _ = validate_and_correct_ticker(ticker)
        ticker_display = (resolved or ticker).split(".")[0]

        return _classify_from_probs(
            probs=probs,
            jargon_sentiment=jargon_sentiment,
            jargon_boost=jargon_boost,
            jargon_terms=jargon_terms,
            is_relevant=is_relevant,
            relevance_score=relevance_score,
            relevance_reason=relevance_reason,
            is_comparison=is_comparison,
            comparison_note=comparison_note,
            is_current=is_current,
            temporal_warning=temporal_warning,
            ticker_display=ticker_display,
        )
    except Exception as exc:
        logger.exception("Error in compute_sentiment_enhanced: %s", exc)
        return {
            "label": "NEUTRAL",
            "polarity": 0.0,
            "confidence": 0.0,
            "relevance_score": 0.0,
            "is_relevant": False,
            "reason": "Sentiment analysis failed unexpectedly.",
            "raw_sentiment": "ERROR",
            "is_comparison": False,
            "temporal_warning": "",
            "jargon_detected": [],
            "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
        }


# ---------------------------------------------------------------------------
# BATCH SENTIMENT (Used lazily on matched headlines or offline precompute)
# ---------------------------------------------------------------------------

def score_headlines_batch(headlines: list[str], batch_size: int = 16) -> list[float]:
    """Score a list of headlines with FinBERT returning expected polarity [-1, 1]."""
    if not headlines:
        return []

    model = get_finbert_model()
    if model is None:
        return [0.0] * len(headlines)

    cleaned = [preprocess_headline(h) or "neutral news" for h in headlines]
    scores: list[float] = []

    for i in range(0, len(cleaned), batch_size):
        batch = cleaned[i : i + batch_size]
        try:
            outputs = model(batch, truncation=True, max_length=512)
            # Single-item batch safety across transformers versions
            if isinstance(outputs, dict) or (
                len(batch) == 1 and outputs and isinstance(outputs[0], dict)
            ):
                outputs = [outputs]
            for out in outputs:
                probs = _parse_finbert_scores(out)
                polarity = round(max(-1.0, min(1.0, probs["positive"] - probs["negative"])), 4)
                scores.append(polarity)
        except Exception as exc:
            logger.warning("Error scoring batch %d: %s", i, exc)
            scores.extend([0.0] * len(batch))

    return scores


def compute_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add FinBERT ``sentiment`` polarity column if not already present."""
    if df is None or df.empty:
        return df
    if "sentiment" in df.columns:
        return df
    if "Headline" not in df.columns:
        raise KeyError(f"'Headline' column not found. Available: {df.columns.tolist()}")

    result_df = df.copy()
    result_df["sentiment"] = score_headlines_batch(result_df["Headline"].fillna("").tolist())
    return result_df


# ---------------------------------------------------------------------------
# SIMILARITY COMPUTATION (Cached TF-IDF Index)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _build_tfidf_index(corpus_tuple: tuple[str, ...]) -> tuple[TfidfVectorizer | None, Any]:
    """Fit and cache TF-IDF vectorizer + matrix once per corpus fingerprint."""
    valid = [h for h in corpus_tuple if h.strip()]
    if not valid:
        return None, None
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    matrix = vectorizer.fit_transform(corpus_tuple)
    return vectorizer, matrix


def compute_similarity(news_df: pd.DataFrame, headline: str, top_n: int = 10) -> pd.DataFrame:
    """Find most similar historical headlines using a cached TF-IDF index."""
    empty_cols = ["Date", "Headline", "sentiment", "similarity"]
    try:
        if news_df is None or news_df.empty:
            return pd.DataFrame(columns=empty_cols)
        if "Headline" not in news_df.columns:
            raise KeyError(f"'Headline' column not found. Available: {news_df.columns.tolist()}")

        cleaned_query = preprocess_headline(headline)
        if not cleaned_query:
            return pd.DataFrame(columns=empty_cols)

        corpus = tuple(preprocess_headline(h) for h in news_df["Headline"].fillna("").tolist())
        vectorizer, matrix = _build_tfidf_index(corpus)
        if vectorizer is None or matrix is None:
            return pd.DataFrame(columns=empty_cols)

        query_vec = vectorizer.transform([cleaned_query])
        similarity_scores = cosine_similarity(query_vec, matrix).flatten()

        result_df = news_df.copy()
        result_df["similarity"] = similarity_scores

        if "Date" not in result_df.columns:
            result_df["Date"] = "N/A"
        if "sentiment" not in result_df.columns:
            result_df["sentiment"] = 0.0

        return result_df.nlargest(top_n, "similarity")
    except Exception as exc:
        logger.warning("Error computing similarity: %s", exc)
        return pd.DataFrame(columns=empty_cols)


# ---------------------------------------------------------------------------
# COMPANY DISPLAY NAME & COMBINED FINANCIAL SIGNAL ENGINE
# ---------------------------------------------------------------------------

_TICKER_DISPLAY_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet (Google)",
    "GOOG": "Alphabet (Google)",
    "AMZN": "Amazon",
    "META": "Meta Platforms",
    "NFLX": "Netflix",
    "AMD": "AMD",
    "INTC": "Intel",
    "AVGO": "Broadcom",
    "QCOM": "Qualcomm",
    "ORCL": "Oracle",
    "CRM": "Salesforce",
    "ADBE": "Adobe",
    "PLTR": "Palantir",
    "UBER": "Uber",
    "ABNB": "Airbnb",
    "PYPL": "PayPal",
    "COIN": "Coinbase",
    "JPM": "JPMorgan Chase",
    "GS": "Goldman Sachs",
    "MS": "Morgan Stanley",
    "BAC": "Bank of America",
    "BRK-B": "Berkshire Hathaway",
    "WMT": "Walmart",
    "COST": "Costco",
    "DIS": "Walt Disney",
    "BA": "Boeing",
    "XOM": "ExxonMobil",
    "PFE": "Pfizer",
    "SPY": "S&P 500 ETF (SPY)",
    "QQQ": "Nasdaq 100 ETF (QQQ)",
    "DIA": "Dow Jones ETF (DIA)",
    "TSM": "TSMC",
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "ADANIENT.NS": "Adani Enterprises",
    "ADANIPORTS.NS": "Adani Ports",
    "WIPRO.NS": "Wipro",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ITC.NS": "ITC",
    "MARUTI.NS": "Maruti Suzuki",
    "TATAMOTORS.NS": "Tata Motors",
    "TATASTEEL.NS": "Tata Steel",
    "HCLTECH.NS": "HCL Technologies",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "AXISBANK.NS": "Axis Bank",
    "LT.NS": "Larsen & Toubro",
    "M&M.NS": "Mahindra & Mahindra",
    "SUNPHARMA.NS": "Sun Pharma",
    "TECHM.NS": "Tech Mahindra",
    "TITAN.NS": "Titan Company",
    "BAJFINANCE.NS": "Bajaj Finance",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "ETERNAL.NS": "Zomato (Eternal)",
    "^NSEI": "NIFTY 50",
    "^BSESN": "BSE SENSEX",
}


def get_company_display_name(resolved_ticker: str | None, raw_input: str | None = None) -> str:
    """Return a clean human-readable company name for a resolved ticker."""
    if resolved_ticker:
        upper = resolved_ticker.strip().upper()
        if upper in _TICKER_DISPLAY_NAMES:
            return _TICKER_DISPLAY_NAMES[upper]
        if raw_input and raw_input.strip().upper() != upper:
            return raw_input.strip().title()
        return upper
    if raw_input and raw_input.strip():
        return raw_input.strip()
    return "Unknown"


def _compute_rsi_series(close_series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder's RSI-14 safely (handles zero-loss and flat series)."""
    delta = close_series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rsi = pd.Series(float("nan"), index=close_series.index, dtype="float64")
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    zero_loss = (avg_loss == 0) & (avg_gain > 0)
    normal = avg_loss > 0

    rsi.loc[both_zero] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_financial_signal(
    sentiment_result: dict[str, Any],
    stock_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Combine FinBERT sentiment with real technical & momentum indicators.

    Rules designed to prevent misleading sentiment-only calls:
    - Sentiment contribution is bounded to ``[-2, +2]`` so positive/negative news
      **alone** can NEVER trigger ``Strong Buy`` or ``Strong Sell``.
    - ``Strong Buy`` requires total >= 4 AND sentiment >= +1 AND technical >= +2.
    - ``Strong Sell`` requires total <= -4 AND sentiment <= -1 AND technical <= -2.
    - Conflicting sentiment vs. technical direction is explicitly flagged.
    - Missing or insufficient market data (< 20 sessions) defaults to ``Hold``
      with a clear explanation rather than guessing.
    """
    category = str(sentiment_result.get("category", sentiment_result.get("label", "NEUTRAL")))
    confidence = float(sentiment_result.get("confidence", 0.0) or 0.0)
    polarity = float(sentiment_result.get("polarity", 0.0) or 0.0)
    is_relevant = bool(sentiment_result.get("is_relevant", False))

    factors: list[dict[str, Any]] = []
    indicators: dict[str, float | None] = {
        "price": None,
        "ma20": None,
        "ma50": None,
        "momentum_20d": None,
        "rsi14": None,
        "upper_bb": None,
        "lower_bb": None,
    }

    # --- 1. Sentiment component (bounded to [-2, +2]) ---
    if not is_relevant:
        sentiment_score = 0
        factors.append({
            "category": "Sentiment",
            "factor": "Headline relevance",
            "impact": 0,
            "detail": "Low direct relevance to the selected company — sentiment excluded from directional score.",
        })
    elif category == "STRONG_POSITIVE":
        sentiment_score = 2 if confidence >= 0.80 else 1
        factors.append({
            "category": "Sentiment",
            "factor": "FinBERT sentiment",
            "impact": sentiment_score,
            "detail": f"Strong Positive news signal (polarity {polarity:+.2f}, confidence {confidence * 100:.1f}%).",
        })
    elif category == "POSITIVE":
        sentiment_score = 1
        factors.append({
            "category": "Sentiment",
            "factor": "FinBERT sentiment",
            "impact": sentiment_score,
            "detail": f"Positive news signal (polarity {polarity:+.2f}, confidence {confidence * 100:.1f}%).",
        })
    elif category == "STRONG_NEGATIVE":
        sentiment_score = -2 if confidence >= 0.80 else -1
        factors.append({
            "category": "Sentiment",
            "factor": "FinBERT sentiment",
            "impact": sentiment_score,
            "detail": f"Strong Negative news signal (polarity {polarity:+.2f}, confidence {confidence * 100:.1f}%).",
        })
    elif category == "NEGATIVE":
        sentiment_score = -1
        factors.append({
            "category": "Sentiment",
            "factor": "FinBERT sentiment",
            "impact": sentiment_score,
            "detail": f"Negative news signal (polarity {polarity:+.2f}, confidence {confidence * 100:.1f}%).",
        })
    else:
        sentiment_score = 0
        factors.append({
            "category": "Sentiment",
            "factor": "FinBERT sentiment",
            "impact": 0,
            "detail": f"Neutral or mixed news signal (polarity {polarity:+.2f}, confidence {confidence * 100:.1f}%).",
        })

    # --- 2. Technical & momentum component (real OHLCV only) ---
    if stock_df is None or stock_df.empty or len(stock_df) < 20 or "Close" not in stock_df.columns:
        factors.append({
            "category": "Technical",
            "factor": "Market data availability",
            "impact": 0,
            "detail": "Fewer than 20 trading sessions available — technical confirmation unavailable, defaulting to Hold.",
        })
        return {
            "signal": "Hold",
            "total_score": sentiment_score,
            "sentiment_score": sentiment_score,
            "technical_score": 0,
            "has_conflict": False,
            "conflict_note": "",
            "factors": factors,
            "indicators": indicators,
            "technical_available": False,
            "summary": (
                "Signal held at Hold because sufficient historical price data (20+ sessions) "
                "is unavailable to confirm news sentiment."
            ),
        }

    close_s = pd.to_numeric(stock_df["Close"], errors="coerce").dropna().reset_index(drop=True)
    if len(close_s) < 20:
        factors.append({
            "category": "Technical",
            "factor": "Market data availability",
            "impact": 0,
            "detail": "Insufficient valid closing prices (need 20+ sessions) — defaulting to Hold.",
        })
        return {
            "signal": "Hold",
            "total_score": sentiment_score,
            "sentiment_score": sentiment_score,
            "technical_score": 0,
            "has_conflict": False,
            "conflict_note": "",
            "factors": factors,
            "indicators": indicators,
            "technical_available": False,
            "summary": "Signal held at Hold due to insufficient valid closing prices.",
        }

    price = float(close_s.iloc[-1])
    ma20 = float(close_s.rolling(window=20).mean().iloc[-1])
    ma50 = float(close_s.rolling(window=50).mean().iloc[-1]) if len(close_s) >= 50 else None
    rolling_std = float(close_s.rolling(window=20).std().iloc[-1])
    upper_bb = ma20 + (2 * rolling_std)
    lower_bb = ma20 - (2 * rolling_std)

    momentum_20d: float | None = None
    if len(close_s) >= 21 and float(close_s.iloc[-21]) != 0:
        momentum_20d = ((price - float(close_s.iloc[-21])) / float(close_s.iloc[-21])) * 100.0

    rsi_series = _compute_rsi_series(close_s, window=14)
    rsi14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else None

    indicators.update({
        "price": price,
        "ma20": ma20,
        "ma50": ma50,
        "momentum_20d": momentum_20d,
        "rsi14": rsi14,
        "upper_bb": upper_bb,
        "lower_bb": lower_bb,
    })

    tech_score = 0

    # Factor A: Moving-average trend
    if ma50 is not None:
        if price > ma20 and ma20 > ma50:
            tech_score += 1
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": 1,
                "detail": f"Bullish alignment: price ({price:.2f}) > MA20 ({ma20:.2f}) > MA50 ({ma50:.2f}).",
            })
        elif price < ma20 and ma20 < ma50:
            tech_score -= 1
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": -1,
                "detail": f"Bearish alignment: price ({price:.2f}) < MA20 ({ma20:.2f}) < MA50 ({ma50:.2f}).",
            })
        else:
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": 0,
                "detail": f"Mixed trend: price {price:.2f}, MA20 {ma20:.2f}, MA50 {ma50:.2f}.",
            })
    else:
        if price > ma20 * 1.005:
            tech_score += 1
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": 1,
                "detail": f"Price ({price:.2f}) trading above 20-day MA ({ma20:.2f}).",
            })
        elif price < ma20 * 0.995:
            tech_score -= 1
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": -1,
                "detail": f"Price ({price:.2f}) trading below 20-day MA ({ma20:.2f}).",
            })
        else:
            factors.append({
                "category": "Technical",
                "factor": "Moving-average trend",
                "impact": 0,
                "detail": f"Price ({price:.2f}) near 20-day MA ({ma20:.2f}).",
            })

    # Factor B: 20-day price momentum
    if momentum_20d is not None:
        if momentum_20d > 5.0:
            tech_score += 1
            factors.append({
                "category": "Momentum",
                "factor": "20-day return momentum",
                "impact": 1,
                "detail": f"Strong upward 20-day momentum ({momentum_20d:+.2f}%).",
            })
        elif momentum_20d < -5.0:
            tech_score -= 1
            factors.append({
                "category": "Momentum",
                "factor": "20-day return momentum",
                "impact": -1,
                "detail": f"Negative 20-day momentum ({momentum_20d:+.2f}%).",
            })
        else:
            factors.append({
                "category": "Momentum",
                "factor": "20-day return momentum",
                "impact": 0,
                "detail": f"Moderate/flat 20-day momentum ({momentum_20d:+.2f}%).",
            })

    # Factor C: RSI-14 (Wilder)
    if rsi14 is not None:
        if rsi14 > 70.0:
            tech_score -= 1
            factors.append({
                "category": "Technical",
                "factor": "RSI (14-day, Wilder)",
                "impact": -1,
                "detail": f"RSI at {rsi14:.1f} (> 70 overbought zone — pullback risk).",
            })
        elif rsi14 < 30.0:
            tech_score += 1
            factors.append({
                "category": "Technical",
                "factor": "RSI (14-day, Wilder)",
                "impact": 1,
                "detail": f"RSI at {rsi14:.1f} (< 30 oversold zone — rebound potential).",
            })
        else:
            factors.append({
                "category": "Technical",
                "factor": "RSI (14-day, Wilder)",
                "impact": 0,
                "detail": f"RSI at {rsi14:.1f} (neutral 30–70 range).",
            })

    # Factor D: Bollinger Band (20, 2σ) position
    if rolling_std > 0:
        if price > upper_bb:
            tech_score -= 1
            factors.append({
                "category": "Technical",
                "factor": "Bollinger Bands (20, 2σ)",
                "impact": -1,
                "detail": f"Price ({price:.2f}) above upper band ({upper_bb:.2f}) — stretched upside.",
            })
        elif price < lower_bb:
            tech_score += 1
            factors.append({
                "category": "Technical",
                "factor": "Bollinger Bands (20, 2σ)",
                "impact": 1,
                "detail": f"Price ({price:.2f}) below lower band ({lower_bb:.2f}) — stretched downside.",
            })
        else:
            factors.append({
                "category": "Technical",
                "factor": "Bollinger Bands (20, 2σ)",
                "impact": 0,
                "detail": f"Price ({price:.2f}) inside bands ({lower_bb:.2f} – {upper_bb:.2f}).",
            })

    total_score = sentiment_score + tech_score
    has_conflict = (sentiment_score > 0 and tech_score < 0) or (
        sentiment_score < 0 and tech_score > 0
    )

    conflict_note = ""
    if sentiment_score > 0 and tech_score < 0:
        conflict_note = (
            f"Conflicting signals: positive news sentiment ({sentiment_score:+d}) contrasts with "
            f"weak/overextended technicals ({tech_score:+d}). Signal is tempered until aligned."
        )
    elif sentiment_score < 0 and tech_score > 0:
        conflict_note = (
            f"Conflicting signals: negative news sentiment ({sentiment_score:+d}) contrasts with "
            f"supportive technicals ({tech_score:+d}). Signal is tempered until aligned."
        )

    # Final classification — Strong Buy/Sell strictly require BOTH sentiment & technical agreement
    if total_score >= 4 and sentiment_score >= 1 and tech_score >= 2:
        signal = "Strong Buy"
        summary = "Positive FinBERT sentiment is confirmed by bullish technical and momentum indicators."
    elif total_score >= 2 and not (sentiment_score < 0 and tech_score > 0):
        signal = "Buy"
        summary = (
            "Moderately bullish combined view from sentiment and technical context."
            if not has_conflict
            else "Slightly constructive net score despite conflicting news and technical cues."
        )
    elif total_score <= -4 and sentiment_score <= -1 and tech_score <= -2:
        signal = "Strong Sell"
        summary = "Negative FinBERT sentiment is confirmed by bearish technical and momentum indicators."
    elif total_score <= -2 and not (sentiment_score > 0 and tech_score < 0):
        signal = "Sell"
        summary = (
            "Moderately bearish combined view from sentiment and technical context."
            if not has_conflict
            else "Slightly defensive net score despite conflicting news and technical cues."
        )
    else:
        signal = "Hold"
        if has_conflict:
            summary = "Hold due to conflicting sentiment and technical signals."
        elif not is_relevant:
            summary = "Hold because the headline has low direct relevance and technicals are mixed."
        else:
            summary = "Hold — combined sentiment and technical evidence is balanced or inconclusive."

    return {
        "signal": signal,
        "total_score": total_score,
        "sentiment_score": sentiment_score,
        "technical_score": tech_score,
        "has_conflict": has_conflict,
        "conflict_note": conflict_note,
        "factors": factors,
        "indicators": indicators,
        "technical_available": True,
        "summary": summary,
    }
