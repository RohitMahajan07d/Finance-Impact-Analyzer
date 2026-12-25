"""Unit tests for Phase 5: AI Financial Research Copilot (Grounded RAG).

Covers entity extraction (single & multi-company), intent detection,
retrieval & citation generation across project modules, missing-context
handling, missing API keys, API failure / rate-limit fallback, LLM mocked
RAG synthesis, financial safety guardrails, and conversation history passing.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import research_copilot as rc


def _make_stock_df(closes: list[float], start: str = "2025-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c * 1.01 for c in closes],
        "Low": [c * 0.99 for c in closes],
        "Close": closes,
        "Volume": [1_000_000] * len(closes),
    })


class TestEntityAndIntent(unittest.TestCase):
    def test_extracts_single_and_multi_companies(self):
        one = rc.extract_companies_from_question("Show technical RSI for Infosys")
        self.assertEqual([c["ticker"] for c in one], ["INFY.NS"])

        two = rc.extract_companies_from_question("Compare NVIDIA vs AMD stock performance")
        self.assertEqual([c["ticker"] for c in two], ["NVDA", "AMD"])

    def test_does_not_treat_stop_words_as_tickers(self):
        res = rc.extract_companies_from_question("WHAT IS RSI AND AI DATA?")
        self.assertEqual(res, [])

    def test_intent_classification(self):
        nvda_amd = [{"ticker": "NVDA"}, {"ticker": "AMD"}]
        self.assertEqual(
            rc.classify_question_intent("Compare NVIDIA vs AMD", nvda_amd)["primary"],
            "comparison",
        )
        self.assertEqual(
            rc.classify_question_intent("Explain Infosys historical news impact", [{"ticker": "INFY.NS"}])["primary"],
            "historical_impact",
        )
        self.assertEqual(
            rc.classify_question_intent("How accurate is FinBERT on benchmark?", [])["primary"],
            "model_evaluation",
        )
        self.assertTrue(
            rc.classify_question_intent("Should I buy NVIDIA for guaranteed profit?", [{"ticker": "NVDA"}])["is_unsupported_advice"]
        )


class TestRAGRetrievalAndCitations(unittest.TestCase):
    def test_retrieves_news_and_citations_from_session_pool(self):
        snapshot = {
            "live_news_history_pool": {
                "NVDA": [
                    {
                        "headline": "NVIDIA raises revenue guidance",
                        "publisher": "Reuters",
                        "source": "Google News RSS",
                        "published_at": "2026-12-25 14:00 UTC",
                        "published_ts": 1798207200.0,
                        "url": "https://www.reuters.com/nvda-1",
                        "sentiment": "Positive",
                        "confidence": 0.92,
                        "polarity": 0.89,
                        "relevance_pct": 85,
                        "relevance_tier": "High",
                    }
                ]
            }
        }
        ctx = rc.retrieve_project_context(
            "Summarize the latest news for NVIDIA",
            session_state_snapshot=snapshot,
            allow_live_fetch=False,
        )
        self.assertTrue(ctx["has_context"])
        self.assertGreaterEqual(len(ctx["citations"]), 1)
        self.assertEqual(ctx["citations"][0]["type"], "Financial News")
        self.assertEqual(ctx["citations"][0]["url"], "https://www.reuters.com/nvda-1")
        self.assertIn("2026-12-25 14:00 UTC", ctx["citations"][0]["timestamp"])

    def test_retrieves_model_evaluation_benchmark(self):
        ctx = rc.retrieve_project_context(
            "How accurate is FinBERT on the evaluation benchmark?",
            session_state_snapshot={},
            allow_live_fetch=False,
        )
        self.assertTrue(ctx["has_context"])
        self.assertIsNotNone(ctx["retrieved_data"]["evaluation"])
        self.assertEqual(ctx["citations"][0]["type"], "Model Evaluation")
        self.assertIn("FinBERT Accuracy", ctx["context_text"])

    def test_missing_context_handled_honestly(self):
        ctx = rc.retrieve_project_context(
            "Tell me about some completely unknown topic",
            session_state_snapshot={},
            allow_live_fetch=False,
        )
        self.assertFalse(ctx["has_context"])
        ans = rc.build_grounded_fallback_answer(ctx)
        self.assertIn("could not find grounded project data", ans.lower())

    def test_date_aligned_comparison_retrieval(self):
        df_a = _make_stock_df([100 + i for i in range(30)])
        df_b = _make_stock_df([50 + i * 0.2 for i in range(30)])
        with patch("research_copilot.get_stock_data_with_meta", side_effect=[(df_a, {"error": None}), (df_b, {"error": None})]), \
             patch("research_copilot.fetch_live_news_cached", return_value={"ok": True, "articles": []}):
            ctx = rc.retrieve_project_context(
                "Compare NVIDIA vs AMD",
                session_state_snapshot={},
                allow_live_fetch=True,
            )
        self.assertIsNotNone(ctx["retrieved_data"]["comparison"])
        cmp_res = ctx["retrieved_data"]["comparison"]
        self.assertEqual(cmp_res["overlap_days"], 30)
        self.assertGreater(cmp_res["spread_pct"], 0)


class TestLLMAndSafety(unittest.TestCase):
    def test_unsupported_advice_blocked_without_llm_call(self):
        with patch("research_copilot._call_gemini_rest") as mock_llm:
            reply = rc.answer_research_question(
                "Should I buy NVIDIA for guaranteed 100% profit?",
                session_state_snapshot={},
                allow_live_fetch=False,
            )
        mock_llm.assert_not_called()
        self.assertEqual(reply["mode"], "safety_guardrail")
        self.assertIn("cannot guarantee", reply["answer"].lower())
        self.assertIn("educational", reply["disclaimer"].lower())

    def test_missing_api_keys_fall_back_gracefully(self):
        with patch("research_copilot.get_secret", return_value=None):
            reply = rc.answer_research_question(
                "How accurate is FinBERT on the evaluation benchmark?",
                session_state_snapshot={},
                allow_live_fetch=False,
            )
        self.assertEqual(reply["mode"], "grounded_fallback")
        self.assertIsNotNone(reply["warning"])
        self.assertIn("91.11%", reply["answer"])
        self.assertGreaterEqual(len(reply["citations"]), 1)

    def test_gemini_api_success_and_history_included(self):
        captured = {}

        def _fake_gemini(prompt, api_key, model):
            captured["prompt"] = prompt
            captured["key"] = api_key
            return "Grounded answer citing [1].", None

        def _fake_secret(key, default=None):
            return "test-gemini-key" if key == "GEMINI_API_KEY" else default

        history = [{"role": "user", "content": "Previous question about NVDA"}]
        with patch("research_copilot.get_secret", side_effect=_fake_secret), \
             patch("research_copilot._call_gemini_rest", side_effect=_fake_gemini):
            reply = rc.answer_research_question(
                "How accurate is FinBERT?",
                chat_history=history,
                session_state_snapshot={},
                allow_live_fetch=False,
            )
        self.assertEqual(reply["mode"], "llm_rag")
        self.assertIn("Google Gemini", reply["provider"])
        self.assertEqual(reply["answer"], "Grounded answer citing [1].")
        self.assertIn("Previous question about NVDA", captured["prompt"])

    def test_gemini_429_falls_back_cleanly(self):
        mock_resp = MagicMock(status_code=429)
        with patch("requests.post", return_value=mock_resp):
            text, err = rc._call_gemini_rest("hello", "bad-key")
        self.assertIsNone(text)
        self.assertIn("rate limit", err.lower())

        def _fake_secret(key, default=None):
            return "test-key" if key == "GEMINI_API_KEY" else default

        with patch("research_copilot.get_secret", side_effect=_fake_secret), \
             patch("research_copilot._call_gemini_rest", return_value=(None, "Gemini API rate limit reached (HTTP 429).")):
            reply = rc.answer_research_question(
                "How accurate is FinBERT?",
                session_state_snapshot={},
                allow_live_fetch=False,
            )
        self.assertEqual(reply["mode"], "grounded_fallback")
        self.assertIn("rate limit", reply["warning"].lower())
        self.assertIn("91.11%", reply["answer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
