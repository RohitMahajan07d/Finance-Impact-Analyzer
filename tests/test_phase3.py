"""Unit tests for Phase 3: Live Financial News Integration.

Covers parsing (Yahoo Finance 1.x & legacy, Google News RSS, Finnhub),
duplicate removal, URL safety, missing/invalid fields, API/rate-limit error
handling, and FinBERT sentiment enrichment using deterministic mocks.
"""

from __future__ import annotations

import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live_news


class _StubNewsFinBERT:
    def __call__(self, texts, truncation=True, max_length=512):
        batch = [texts] if isinstance(texts, str) else list(texts)
        out = []
        for t in batch:
            tl = t.lower()
            if "record" in tl or "beats" in tl:
                out.append([
                    {"label": "positive", "score": 0.90},
                    {"label": "neutral", "score": 0.07},
                    {"label": "negative", "score": 0.03},
                ])
            elif "lawsuit" in tl or "plunge" in tl:
                out.append([
                    {"label": "negative", "score": 0.88},
                    {"label": "neutral", "score": 0.08},
                    {"label": "positive", "score": 0.04},
                ])
            else:
                out.append([
                    {"label": "neutral", "score": 0.80},
                    {"label": "positive", "score": 0.12},
                    {"label": "negative", "score": 0.08},
                ])
        return out[0] if isinstance(texts, str) else out


class TestNewsParsing(unittest.TestCase):
    def test_parse_yfinance_nested_schema(self):
        raw = [
            {
                "id": "abc",
                "content": {
                    "title": "NVIDIA beats quarterly estimates on AI demand",
                    "pubDate": "2026-12-25T14:00:00Z",
                    "provider": {"displayName": "Yahoo Finance"},
                    "canonicalUrl": {"url": "https://finance.yahoo.com/news/nvda-123.html"},
                    "summary": "Strong data-center revenue.",
                },
            }
        ]
        arts = live_news.parse_yfinance_news(raw)
        self.assertEqual(len(arts), 1)
        self.assertEqual(arts[0]["headline"], "NVIDIA beats quarterly estimates on AI demand")
        self.assertEqual(arts[0]["publisher"], "Yahoo Finance")
        self.assertEqual(arts[0]["published_at"], "2026-12-25 14:00 UTC")
        self.assertTrue(arts[0]["url"].startswith("https://"))

    def test_parse_yfinance_legacy_and_missing_fields(self):
        raw = [
            {
                "title": "Apple announces event",
                "publisher": "Reuters",
                "providerPublishTime": 1735135200,
                "link": "javascript:alert(1)",  # unsafe URL must be stripped
            },
            {"title": "   "},  # blank skipped
            "not-a-dict",      # invalid skipped
            {},                # missing title skipped
        ]
        arts = live_news.parse_yfinance_news(raw)
        self.assertEqual(len(arts), 1)
        self.assertEqual(arts[0]["url"], "")
        self.assertEqual(arts[0]["publisher"], "Reuters")
        self.assertNotEqual(arts[0]["published_at"], "Unknown date")

    def test_parse_google_news_rss_and_malformed_xml(self):
        xml_ok = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss><channel>
          <item>
            <title>Infosys signs major deal - Livemint</title>
            <link>https://news.google.com/rss/articles/abc</link>
            <pubDate>Fri, 25 Dec 2026 10:49:48 GMT</pubDate>
            <source url="https://www.livemint.com">Livemint</source>
          </item>
          <item>
            <title>Headline without source or date</title>
            <link>not-a-url</link>
          </item>
        </channel></rss>"""
        arts = live_news.parse_google_news_rss(xml_ok)
        self.assertEqual(len(arts), 2)
        self.assertEqual(arts[0]["headline"], "Infosys signs major deal")  # suffix stripped
        self.assertEqual(arts[0]["publisher"], "Livemint")
        self.assertEqual(arts[1]["publisher"], "Unknown Publisher")
        self.assertEqual(arts[1]["published_at"], "Unknown date")
        self.assertEqual(arts[1]["url"], "")

        # Malformed XML returns empty list safely
        self.assertEqual(live_news.parse_google_news_rss(b"<rss><broken"), [])
        self.assertEqual(live_news.parse_google_news_rss(b""), [])

    def test_parse_finnhub_news(self):
        payload = [
            {
                "headline": "Tesla posts record deliveries",
                "source": "CNBC",
                "datetime": 1735135200,
                "url": "https://www.cnbc.com/tesla-123",
                "summary": "Deliveries rose.",
            },
            {"source": "NoHeadline"},
        ]
        arts = live_news.parse_finnhub_news(payload)
        self.assertEqual(len(arts), 1)
        self.assertEqual(arts[0]["publisher"], "CNBC")
        self.assertTrue(arts[0]["url"].startswith("https://"))
        self.assertEqual(live_news.parse_finnhub_news({"error": "bad"}), [])


class TestDeduplicationAndErrors(unittest.TestCase):
    def test_deduplicate_removes_case_and_punct_duplicates(self):
        articles = [
            {"headline": "NVIDIA beats estimates!", "url": "", "published_ts": 100},
            {"headline": "nvidia beats estimates", "url": "https://example.com/1", "published_ts": 200},
            {"headline": "Apple schedules annual event", "url": "https://example.com/2", "published_ts": 150},
        ]
        deduped = live_news.deduplicate_articles(articles)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["url"], "https://example.com/1")  # prefers valid URL & newer

    def test_finnhub_http_429_and_401_handling(self):
        err_429 = urllib.error.HTTPError("https://finnhub.io", 429, "Too Many Requests", {}, None)
        with patch("urllib.request.urlopen", side_effect=err_429):
            arts, err = live_news.fetch_finnhub_news("NVDA", "dummy-key")
        self.assertEqual(arts, [])
        self.assertIn("rate limit", err.lower())

        err_401 = urllib.error.HTTPError("https://finnhub.io", 401, "Unauthorized", {}, None)
        with patch("urllib.request.urlopen", side_effect=err_401):
            arts, err = live_news.fetch_finnhub_news("NVDA", "dummy-key")
        self.assertEqual(arts, [])
        self.assertIn("authentication", err.lower())

    def test_yfinance_failure_returns_no_fake_headlines(self):
        with patch("yfinance.Ticker", side_effect=RuntimeError("429 Too Many Requests")):
            arts, err = live_news.fetch_yfinance_news("NVDA")
        self.assertEqual(arts, [])
        self.assertIn("rate limit", err.lower())

    def test_invalid_ticker_query_rejected(self):
        res = live_news._fetch_live_news_uncached("<script>bad</script>")
        self.assertFalse(res["ok"])
        self.assertEqual(res["articles"], [])
        self.assertTrue(len(res["errors"]) >= 1)

    def test_missing_finnhub_key_message(self):
        with patch("live_news.get_secret", return_value=None):
            res = live_news._fetch_live_news_uncached("NVDA", provider_mode="finnhub")
        self.assertEqual(res["articles"], [])
        self.assertTrue(any("FINNHUB_API_KEY" in e for e in res["errors"]))


class TestSentimentEnrichment(unittest.TestCase):
    def test_analyze_articles_reuses_model_and_summarizes(self):
        articles = [
            {"headline": "NVIDIA beats estimates with record sales", "publisher": "A", "published_at": "d", "published_ts": 3, "url": "", "source": "s"},
            {"headline": "Company faces major lawsuit", "publisher": "B", "published_at": "d", "published_ts": 2, "url": "", "source": "s"},
            {"headline": "Annual shareholder meeting scheduled", "publisher": "C", "published_at": "d", "published_ts": 1, "url": "", "source": "s"},
        ]
        enriched = live_news.analyze_articles_sentiment(articles, model=_StubNewsFinBERT())
        self.assertEqual([a["sentiment"] for a in enriched], ["Positive", "Negative", "Neutral"])
        self.assertAlmostEqual(enriched[0]["confidence"], 0.90, places=3)
        self.assertAlmostEqual(enriched[0]["probabilities"]["positive"], 0.90, places=3)
        self.assertGreater(enriched[0]["polarity"], 0.8)

        summary = live_news.summarize_news_sentiment(enriched)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["counts"], {"Positive": 1, "Neutral": 1, "Negative": 1})

    def test_unavailable_model_safe_fallback(self):
        articles = [{"headline": "Sample news", "publisher": "A", "published_at": "d", "published_ts": 1, "url": "", "source": "s"}]
        with patch("live_news.get_finbert_model", return_value=None):
            enriched = live_news.analyze_articles_sentiment(articles, model=None)
        self.assertEqual(enriched[0]["sentiment"], "Unavailable")
        self.assertEqual(enriched[0]["confidence"], 0.0)


class TestCompanyRelevanceScoring(unittest.TestCase):
    def test_highly_relevant_lead_company_headline(self):
        art = {
            "headline": "NVIDIA raises quarterly revenue guidance on strong AI chip demand",
            "summary": "Data-center sales beat expectations.",
        }
        rel = live_news.score_article_relevance(art, "NVDA", "NVIDIA")
        self.assertTrue(rel["is_highly_relevant"])
        self.assertEqual(rel["relevance_tier"], "High")
        self.assertGreaterEqual(rel["relevance_pct"], 70)
        self.assertFalse(rel["is_incidental"])
        self.assertIn("nvidia", rel["relevance_reason"].lower())

    def test_irrelevant_feed_noise_scored_low(self):
        # Actual real Yahoo Finance feed noise observed on NVDA
        art = {
            "headline": "Should NuScale Investors Worry About a Reverse Split in 2027?",
            "summary": "Nuclear energy stock outlook.",
        }
        rel = live_news.score_article_relevance(art, "NVDA", "NVIDIA")
        self.assertFalse(rel["is_highly_relevant"])
        self.assertEqual(rel["relevance_tier"], "Low")
        self.assertLess(rel["relevance_pct"], 20)
        self.assertTrue(rel["is_multi_company"])
        self.assertIn("Nuscale", rel["other_companies"])

    def test_executive_and_product_alias_matching(self):
        art = {
            "headline": "Jensen Huang unveils Blackwell GPUs driving record quarterly revenue",
            "summary": "",
        }
        rel = live_news.score_article_relevance(art, "NVDA", "NVIDIA")
        self.assertTrue(rel["is_highly_relevant"])
        self.assertGreaterEqual(rel["relevance_pct"], 70)

    def test_ticker_symbol_match(self):
        art = {
            "headline": "INFY quarterly profit tops market estimates",
            "summary": "",
        }
        rel = live_news.score_article_relevance(art, "INFY.NS", "Infosys")
        self.assertTrue(rel["is_highly_relevant"])
        self.assertGreaterEqual(rel["relevance_pct"], 70)

    def test_ambiguous_company_name_non_financial_penalized(self):
        art = {
            "headline": "Best apple pie recipe for holiday dinners",
            "summary": "Baking tips for crispy crust.",
        }
        rel = live_news.score_article_relevance(art, "AAPL", "Apple")
        self.assertFalse(rel["is_highly_relevant"])
        self.assertTrue(rel["is_incidental"])
        self.assertLess(rel["relevance_pct"], 40)

    def test_multi_company_roundup_and_comparative_order(self):
        roundup = {
            "headline": "Best IT stocks to buy: TCS, Infosys, HCL Tech and Wipro",
            "summary": "Brokerage picks across Indian IT.",
        }
        rel_r = live_news.score_article_relevance(roundup, "INFY.NS", "Infosys")
        self.assertTrue(rel_r["is_multi_company"])
        self.assertTrue(rel_r["is_incidental"])
        self.assertLess(rel_r["relevance_pct"], 70)

        # Actual real Yahoo Finance comparative article observed on NVDA
        comp = {
            "headline": "$10,000 in AMD Became $22,460 in 2026. The Same in Nvidia Is $7,600",
            "summary": "",
        }
        rel_c = live_news.score_article_relevance(comp, "NVDA", "NVIDIA")
        self.assertTrue(rel_c["is_multi_company"])
        self.assertTrue(rel_c["is_incidental"])
        self.assertIn("AMD", [c.upper() for c in rel_c["other_companies"]])

    def test_summary_only_mention_is_incidental(self):
        art = {
            "headline": "3 Indian IT Stocks Holding Up Better Against New US Tariffs",
            "summary": "Infosys and peer exporters show resilience amid tariff changes.",
        }
        rel = live_news.score_article_relevance(art, "INFY.NS", "Infosys")
        self.assertFalse(rel["is_highly_relevant"])
        self.assertTrue(rel["is_incidental"])
        self.assertIn("snippet/summary", rel["relevance_reason"].lower())

    def test_enrich_sorts_by_relevance_then_recency(self):
        items = [
            {"headline": "Unrelated NuScale split news", "summary": "", "published_ts": 500},
            {"headline": "NVIDIA raises revenue outlook", "summary": "", "published_ts": 100},
            {"headline": "NVIDIA beats earnings estimates", "summary": "", "published_ts": 300},
        ]
        enriched = live_news.enrich_articles_relevance(items, "NVDA", "NVIDIA")
        self.assertEqual(enriched[0]["headline"], "NVIDIA beats earnings estimates")
        self.assertEqual(enriched[-1]["headline"], "Unrelated NuScale split news")

    def test_combined_sentiment_and_relevance_filters(self):
        articles = [
            {"sentiment": "Positive", "is_highly_relevant": True, "relevance_pct": 85},
            {"sentiment": "Positive", "is_highly_relevant": False, "relevance_pct": 35},
            {"sentiment": "Negative", "is_highly_relevant": True, "relevance_pct": 80},
            {"sentiment": "Neutral", "is_highly_relevant": True, "relevance_pct": 72},
        ]
        # Both filters active
        res = live_news.filter_live_news_articles(
            articles, sentiments=["Positive"], highly_relevant_only=True
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["relevance_pct"], 85)

        # Only sentiment filter active
        res_all_pos = live_news.filter_live_news_articles(
            articles, sentiments=["Positive"], highly_relevant_only=False
        )
        self.assertEqual(len(res_all_pos), 2)

        # Empty sentiment selection returns none
        self.assertEqual(
            live_news.filter_live_news_articles(articles, sentiments=[], highly_relevant_only=True),
            [],
        )

    def test_summary_includes_relevance_stats(self):
        articles = [
            {"sentiment": "Positive", "polarity": 0.8, "is_highly_relevant": True, "relevance_pct": 85},
            {"sentiment": "Neutral", "polarity": 0.0, "is_highly_relevant": False, "relevance_pct": 25},
        ]
        s = live_news.summarize_news_sentiment(articles)
        self.assertEqual(s["highly_relevant_count"], 1)
        self.assertAlmostEqual(s["avg_relevance_pct"], 55.0, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
