"""Unit tests for Phase 1 stabilization of Finance Impact Analyzer.

Runs with Python standard library ``unittest`` (no extra dependencies).
Mocks FinBERT / Yahoo Finance network calls so tests are fast and deterministic.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyser
import app as app_mod  # noqa: E402
import utils


class TestTickerResolution(unittest.TestCase):
    def test_company_names_resolve_to_tickers(self):
        cases = {
            "NVIDIA": ("NVDA", "US/Global"),
            "nvidia": ("NVDA", "US/Global"),
            "NVIDIA Corporation": ("NVDA", "US/Global"),
            "Apple": ("AAPL", "US/Global"),
            "Apple Inc.": ("AAPL", "US/Global"),
            "Tesla": ("TSLA", "US/Global"),
            "Tesla, Inc.": ("TSLA", "US/Global"),
            "Microsoft": ("MSFT", "US/Global"),
            "Alphabet": ("GOOGL", "US/Global"),
            "Google": ("GOOGL", "US/Global"),
            "Amazon": ("AMZN", "US/Global"),
            "Infosys": ("INFY.NS", "NSE (India)"),
            "Reliance": ("RELIANCE.NS", "NSE (India)"),
            "HDFC Bank": ("HDFCBANK.NS", "NSE (India)"),
            "S&P 500": ("SPY", "US/Global"),
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(utils.validate_and_correct_ticker(query), expected)

    def test_direct_tickers_and_suffixes(self):
        self.assertEqual(utils.validate_and_correct_ticker("NVDA")[0], "NVDA")
        self.assertEqual(utils.validate_and_correct_ticker("RELIANCE.NS"), ("RELIANCE.NS", "NSE (India)"))
        self.assertEqual(utils.validate_and_correct_ticker("TCS.BO"), ("TCS.BO", "BSE (India)"))
        self.assertEqual(utils.validate_and_correct_ticker("^GSPC")[0], "^GSPC")
        self.assertEqual(utils.validate_and_correct_ticker("BRK-B")[0], "BRK-B")

    def test_rejects_malformed_or_html_inputs(self):
        for bad in ("", "   ", None, "<script>alert(1)</script>", "<img src=x>", "AAPL; DROP TABLE"):
            with self.subTest(bad=bad):
                self.assertEqual(utils.validate_and_correct_ticker(bad), (None, None))

    def test_currency_symbol_mapping(self):
        self.assertEqual(utils.get_currency_symbol("AAPL"), "$")
        self.assertEqual(utils.get_currency_symbol("RELIANCE.NS"), "₹")
        self.assertEqual(utils.get_currency_symbol("TCS.BO"), "₹")
        self.assertEqual(utils.get_currency_symbol("^NSEI"), "₹")
        self.assertEqual(utils.get_currency_symbol("VOD.L"), "£")
        self.assertEqual(utils.get_currency_symbol("SAP.DE"), "€")


class TestNLPHeuristics(unittest.TestCase):
    def test_word_boundary_prevents_false_positives(self):
        self.assertFalse(utils._contains_term("revenue rose sharply", "ev"))
        self.assertFalse(utils._contains_term("executives said gain continued", "ai"))
        self.assertFalse(utils._contains_term("pitch switch kitchen", "itc"))
        self.assertFalse(utils._contains_term("metal refinery output", "meta"))
        self.assertTrue(utils._contains_term("tesla launches new ev model", "ev"))
        self.assertTrue(utils._contains_term("strong ai chip demand", "ai"))

    def test_jargon_detection_word_boundaries(self):
        sent, boost, terms = utils.detect_financial_jargon("Company defines new refinery goal")
        self.assertEqual(sent, "NEUTRAL")
        self.assertEqual(terms, [])

        sent, boost, terms = utils.detect_financial_jargon("NVIDIA beats estimates and raises guidance")
        self.assertEqual(sent, "POSITIVE")
        self.assertGreater(boost, 0)
        self.assertIn("beats estimates", terms)

        sent, boost, terms = utils.detect_financial_jargon("Tesla faces lawsuit and product recall")
        self.assertEqual(sent, "NEGATIVE")
        self.assertIn("product recall", terms)
        self.assertNotIn("recall", terms)  # deduped longer phrase

    def test_multi_company_excludes_target_aliases(self):
        is_comp, note = utils.detect_multiple_companies("Google beats expectations in cloud", "GOOGL")
        self.assertFalse(is_comp)
        self.assertEqual(note, "")

        is_comp, note = utils.detect_multiple_companies("Google vs Apple in mobile AI race", "GOOGL")
        self.assertTrue(is_comp)
        self.assertIn("apple", note.lower())
        self.assertNotIn("google", note.lower())

    def test_temporal_relevance_handles_2026_plus(self):
        is_curr, warn = utils.check_temporal_relevance("Back in 2020 revenue fell")
        self.assertFalse(is_curr)
        self.assertIn("2020", warn)

        is_curr, warn = utils.check_temporal_relevance("Outlook for 2027 remains strong")
        self.assertTrue(is_curr)
        self.assertEqual(warn, "")

    def test_relevance_with_company_name_input(self):
        rel, score, _ = utils.check_relevance(
            "Jensen Huang unveils next-gen Blackwell AI chips boosting earnings",
            "NVIDIA",
        )
        self.assertTrue(rel)
        self.assertGreaterEqual(score, 0.7)

        rel_low, score_low, _ = utils.check_relevance(
            "Local restaurant festival draws crowds this weekend",
            "Apple",
        )
        self.assertFalse(rel_low)
        self.assertLess(score_low, 0.35)


class TestFinBERTCalibration(unittest.TestCase):
    def test_parse_finbert_scores_shapes(self):
        nested = [[{"label": "positive", "score": 0.8}, {"label": "neutral", "score": 0.15}, {"label": "negative", "score": 0.05}]]
        probs = utils._parse_finbert_scores(nested)
        self.assertAlmostEqual(probs["positive"], 0.8, places=3)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=3)

        flat = [{"label": "negative", "score": 0.9}, {"label": "neutral", "score": 0.07}, {"label": "positive", "score": 0.03}]
        probs2 = utils._parse_finbert_scores(flat)
        self.assertAlmostEqual(probs2["negative"], 0.9, places=3)

    def test_jargon_does_not_override_confident_finbert(self):
        # Confident NEGATIVE FinBERT output should NOT flip because "approved" appears
        probs = {"positive": 0.04, "negative": 0.91, "neutral": 0.05}
        out = utils._classify_from_probs(
            probs=probs,
            jargon_sentiment="POSITIVE",
            jargon_boost=0.05,
            jargon_terms=["approved"],
            is_relevant=True,
            relevance_score=0.9,
            relevance_reason="ok",
            is_comparison=False,
            comparison_note="",
            is_current=True,
            temporal_warning="",
            ticker_display="TSLA",
        )
        self.assertIn(out["label"], {"NEGATIVE", "STRONG_NEGATIVE"})
        self.assertLess(out["polarity"], -0.7)
        self.assertIn("FinBERT retained", out["reason"])

    def test_jargon_can_tiebreak_uncertain_finbert(self):
        probs = {"positive": 0.40, "negative": 0.25, "neutral": 0.35}
        out = utils._classify_from_probs(
            probs=probs,
            jargon_sentiment="POSITIVE",
            jargon_boost=0.05,
            jargon_terms=["beats estimates"],
            is_relevant=True,
            relevance_score=0.8,
            relevance_reason="ok",
            is_comparison=False,
            comparison_note="",
            is_current=True,
            temporal_warning="",
            ticker_display="NVDA",
        )
        self.assertEqual(out["label"], "POSITIVE")
        self.assertGreater(out["polarity"], 0.0)


class TestDataAndPaths(unittest.TestCase):
    def test_cross_platform_news_path_exists(self):
        self.assertTrue(utils.DEFAULT_NEWS_PATH.exists())
        df = utils.load_data("news.csv")
        self.assertFalse(df.empty)
        self.assertIn("Headline", df.columns)
        self.assertIn("Date", df.columns)

    def test_empty_headline_returns_dataframe_not_none(self):
        res = analyser.analyze_headline("", ticker="Apple")
        self.assertIsInstance(res["matched"], pd.DataFrame)
        self.assertTrue(res["matched"].empty)
        self.assertEqual(res["resolved_ticker"], "AAPL")

    def test_get_secret_env_fallback(self):
        with patch.dict(os.environ, {"TEST_FIA_KEY": "env-value"}, clear=False):
            self.assertEqual(utils.get_secret("TEST_FIA_KEY"), "env-value")
        self.assertEqual(utils.get_secret("DEFINITELY_MISSING_FIA_KEY", "fallback"), "fallback")

    def test_rsi_wilder_edge_cases(self):
        rising = pd.Series(np.linspace(100, 150, 30))
        rsi_up = app_mod.compute_rsi_wilder(rising, window=14)
        self.assertAlmostEqual(float(rsi_up.iloc[-1]), 100.0, places=3)

        flat = pd.Series([100.0] * 30)
        rsi_flat = app_mod.compute_rsi_wilder(flat, window=14)
        self.assertAlmostEqual(float(rsi_flat.iloc[-1]), 50.0, places=3)

    def test_align_comparison_data_joins_by_date(self):
        d1 = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06"]),
            "Close": [100.0, 102.0, 101.0, 105.0],
        })
        d2 = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-04", "2025-01-06"]),
            "Close": [200.0, 204.0, 206.0, 210.0],
        })
        merged = app_mod.align_comparison_data(d1, d2)
        self.assertEqual(len(merged), 3)
        self.assertEqual(
            merged["Date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2025-01-02", "2025-01-03", "2025-01-06"],
        )

    def test_csv_formula_sanitization(self):
        df = pd.DataFrame({"Headline": ["=CMD|' /C calc'!A0", "+1+1", "Normal headline"], "Score": [0.5, 0.2, -0.3]})
        safe = app_mod.sanitize_csv_dataframe(df)
        self.assertTrue(safe["Headline"].iloc[0].startswith("'="))
        self.assertTrue(safe["Headline"].iloc[1].startswith("'+"))
        self.assertEqual(safe["Headline"].iloc[2], "Normal headline")

    def test_no_deprecated_use_container_width_in_source(self):
        for fname in ("app.py", "analyser.py", "utils.py", "login.py"):
            content = (ROOT / fname).read_text(encoding="utf-8")
            self.assertNotIn("use_container_width", content, f"Deprecated arg found in {fname}")

    def test_no_hardcoded_credentials_in_login(self):
        content = (ROOT / "login.py").read_text(encoding="utf-8")
        self.assertNotIn("USER_CREDENTIALS", content)
        self.assertNotIn("1234", content)


class TestFinancialSignalAndHistory(unittest.TestCase):
    def _make_price_df(self, closes):
        dates = pd.date_range("2025-01-01", periods=len(closes), freq="B")
        return pd.DataFrame({
            "Date": dates,
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        })

    def test_company_display_names(self):
        self.assertEqual(utils.get_company_display_name("NVDA"), "NVIDIA")
        self.assertEqual(utils.get_company_display_name("AAPL"), "Apple")
        self.assertEqual(utils.get_company_display_name("INFY.NS"), "Infosys")
        self.assertEqual(utils.get_company_display_name("RELIANCE.NS"), "Reliance Industries")
        self.assertEqual(utils.get_company_display_name("CUSTOM", "custom corp"), "Custom Corp")

    def test_never_strong_buy_from_sentiment_alone_missing_data(self):
        sent = {"category": "STRONG_POSITIVE", "polarity": 0.95, "confidence": 0.96, "is_relevant": True}
        sig = utils.compute_financial_signal(sent, None)
        self.assertEqual(sig["signal"], "Hold")
        self.assertFalse(sig["technical_available"])
        self.assertNotEqual(sig["signal"], "Strong Buy")

    def test_never_strong_buy_from_sentiment_alone_flat_market(self):
        sent = {"category": "STRONG_POSITIVE", "polarity": 0.95, "confidence": 0.96, "is_relevant": True}
        flat_df = self._make_price_df([100.0] * 60)
        sig = utils.compute_financial_signal(sent, flat_df)
        self.assertNotEqual(sig["signal"], "Strong Buy")
        self.assertEqual(sig["signal"], "Buy")  # sentiment +2, tech 0 -> Buy, NOT Strong Buy
        self.assertEqual(sig["technical_score"], 0)

    def test_strong_buy_requires_bullish_technical_confirmation(self):
        sent = {"category": "STRONG_POSITIVE", "polarity": 0.92, "confidence": 0.94, "is_relevant": True}
        # Steadily rising trend with mild pullbacks so RSI stays <= 70 and inside upper BB
        base = list(np.linspace(100, 118, 60))
        wave = [b + (1.5 if i % 4 < 2 else -1.0) for i, b in enumerate(base)]
        wave[-1] = 117.5
        df = self._make_price_df(wave)
        sig = utils.compute_financial_signal(sent, df)
        self.assertEqual(sig["sentiment_score"], 2)
        self.assertGreaterEqual(sig["technical_score"], 2)
        self.assertEqual(sig["signal"], "Strong Buy")
        self.assertFalse(sig["has_conflict"])
        self.assertTrue(sig["technical_available"])
        self.assertIsNotNone(sig["indicators"]["ma20"])
        self.assertIsNotNone(sig["indicators"]["ma50"])
        self.assertIsNotNone(sig["indicators"]["rsi14"])

    def test_strong_sell_requires_bearish_technical_confirmation(self):
        sent = {"category": "STRONG_NEGATIVE", "polarity": -0.91, "confidence": 0.93, "is_relevant": True}
        base = list(np.linspace(140, 112, 60))
        wave = [b + (1.5 if i % 4 == 0 else -1.0) for i, b in enumerate(base)]
        wave[-1] = 113.0
        df = self._make_price_df(wave)
        sig = utils.compute_financial_signal(sent, df)
        self.assertEqual(sig["sentiment_score"], -2)
        self.assertLessEqual(sig["technical_score"], -2)
        self.assertEqual(sig["signal"], "Strong Sell")
        self.assertFalse(sig["has_conflict"])

    def test_conflicting_sentiment_and_technicals_flagged(self):
        sent = {"category": "STRONG_POSITIVE", "polarity": 0.88, "confidence": 0.91, "is_relevant": True}
        falling = list(np.linspace(150, 120, 60))
        wave = [b + (1.5 if i % 3 == 0 else -0.8) for i, b in enumerate(falling)]
        wave[-1] = 123.0  # Keep RSI out of deep oversold so tech_score stays negative
        df = self._make_price_df(wave)
        sig = utils.compute_financial_signal(sent, df)
        self.assertTrue(sig["has_conflict"])
        self.assertTrue(bool(sig["conflict_note"]))
        self.assertEqual(sig["signal"], "Hold")

    def test_low_relevance_excludes_sentiment_from_signal(self):
        sent = {"category": "STRONG_POSITIVE", "polarity": 0.95, "confidence": 0.95, "is_relevant": False}
        df = self._make_price_df([100.0] * 60)
        sig = utils.compute_financial_signal(sent, df)
        self.assertEqual(sig["sentiment_score"], 0)
        self.assertEqual(sig["signal"], "Hold")

    def test_reasoning_metadata_present(self):
        probs = {"positive": 0.85, "negative": 0.05, "neutral": 0.10}
        out = utils._classify_from_probs(
            probs=probs,
            jargon_sentiment="POSITIVE",
            jargon_boost=0.05,
            jargon_terms=["record revenue"],
            is_relevant=True,
            relevance_score=0.9,
            relevance_reason="Company/executive/brand mentioned; 1 financial keyword(s)",
            is_comparison=False,
            comparison_note="",
            is_current=True,
            temporal_warning="",
            ticker_display="NVDA",
        )
        self.assertEqual(out["raw_model_label"], "POSITIVE")
        self.assertIn("Company/executive/brand", out["relevance_reason"])
        self.assertEqual(out["jargon_sentiment"], "POSITIVE")
        self.assertAlmostEqual(sum(out["probabilities"].values()), 1.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
