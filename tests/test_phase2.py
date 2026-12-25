"""Unit tests for Phase 2: Explainable AI (XAI) and Model Evaluation.

Uses standard-library ``unittest`` with deterministic mocks for fast CI/local
runs; also validates the real measured ``evaluation_results.json`` artifact.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluation
import explainability


class _StubFinBERT:
    """Deterministic stub simulating word-level sensitivity for unit testing."""

    POS_WORDS = {"record", "beats", "surge", "raises", "profit", "strong"}
    NEG_WORDS = {"loss", "plunge", "lawsuit", "recall", "cuts", "slash"}

    def __call__(self, texts, truncation=True, max_length=512):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        outputs = []
        for t in items:
            words = set(t.lower().split())
            pos_hits = len(words & self.POS_WORDS)
            neg_hits = len(words & self.NEG_WORDS)
            raw_pos = 0.25 + 0.30 * pos_hits
            raw_neg = 0.25 + 0.30 * neg_hits
            raw_neu = 0.35
            total = raw_pos + raw_neg + raw_neu
            outputs.append([
                {"label": "positive", "score": raw_pos / total},
                {"label": "neutral", "score": raw_neu / total},
                {"label": "negative", "score": raw_neg / total},
            ])
        return outputs[0] if single else outputs


class TestUncertaintyMetrics(unittest.TestCase):
    def test_high_certainty_distribution(self):
        u = explainability.compute_uncertainty_metrics(
            {"positive": 0.94, "neutral": 0.04, "negative": 0.02}
        )
        self.assertEqual(u["top1_label"], "positive")
        self.assertEqual(u["certainty_band"], "High")
        self.assertGreater(u["margin"], 0.85)
        self.assertLess(u["normalized_entropy"], 0.30)

    def test_uniform_distribution_max_entropy(self):
        u = explainability.compute_uncertainty_metrics(
            {"positive": 1 / 3, "neutral": 1 / 3, "negative": 1 / 3}
        )
        self.assertAlmostEqual(u["normalized_entropy"], 1.0, places=3)
        self.assertAlmostEqual(u["margin"], 0.0, places=3)
        self.assertEqual(u["certainty_band"], "Low")

    def test_empty_probabilities_safe(self):
        u = explainability.compute_uncertainty_metrics({})
        self.assertEqual(u["certainty_band"], "Unavailable")
        self.assertEqual(u["margin"], 0.0)


class TestOcclusionAttribution(unittest.TestCase):
    def test_identifies_positive_driver_words(self):
        stub = _StubFinBERT()
        res = explainability.compute_occlusion_from_model(
            "Company reports record profit today", stub
        )
        self.assertTrue(res["available"])
        self.assertEqual(len(res["tokens"]), 5)
        pos_tokens = {r["token"] for r in res["top_positive"]}
        self.assertIn("record", pos_tokens)
        self.assertIn("profit", pos_tokens)
        # Comprehensiveness drop must be positive when top driving words removed
        self.assertGreater(res["faithfulness"]["comprehensiveness_prob_drop"], 0.0)
        self.assertEqual(len(res["faithfulness"]["removed_tokens"]), 2)

    def test_identifies_negative_driver_words(self):
        stub = _StubFinBERT()
        res = explainability.compute_occlusion_from_model(
            "Firm faces lawsuit and recall", stub
        )
        self.assertTrue(res["available"])
        neg_tokens = {r["token"] for r in res["top_negative"]}
        self.assertIn("lawsuit", neg_tokens)
        self.assertIn("recall", neg_tokens)

    def test_short_or_empty_headline_handled(self):
        stub = _StubFinBERT()
        self.assertFalse(explainability.compute_occlusion_from_model("", stub)["available"])
        self.assertFalse(explainability.compute_occlusion_from_model("NVIDIA", stub)["available"])
        self.assertFalse(explainability.compute_occlusion_from_model("Apple rises", None)["available"])


class TestEvaluationFramework(unittest.TestCase):
    def test_load_curated_benchmark_balanced(self):
        df = evaluation.load_evaluation_dataset()
        self.assertEqual(len(df), 45)
        counts = df["Label"].value_counts().to_dict()
        self.assertEqual(counts, {"positive": 15, "negative": 15, "neutral": 15})

    def test_ece_and_brier_perfect_predictions(self):
        y_true = np.array([0, 1, 2])
        probs = np.eye(3)
        ece, bins = evaluation.compute_ece_and_bins(y_true, probs, n_bins=10)
        brier = evaluation.compute_multiclass_brier(y_true, probs)
        self.assertAlmostEqual(ece, 0.0, places=4)
        self.assertAlmostEqual(brier, 0.0, places=4)
        self.assertEqual(len(bins), 1)

    def test_evaluate_model_with_stub(self):
        df = pd.DataFrame({
            "Headline": [
                "Company posts record profit",
                "Firm faces lawsuit recall",
                "Scheduled annual meeting date",
            ],
            "Label": ["positive", "negative", "neutral"],
        })
        report = evaluation.evaluate_model(df, model=_StubFinBERT(), dataset_name="stub.csv")
        self.assertEqual(report["sample_count"], 3)
        self.assertAlmostEqual(report["finbert"]["accuracy"], 1.0, places=4)
        self.assertIn("keyword_baseline", report)
        self.assertIn("latency_ms", report)
        self.assertEqual(report["error_count"], 0)

    def test_saved_evaluation_results_artifact_integrity(self):
        path = evaluation.DEFAULT_EVAL_RESULTS_PATH
        self.assertTrue(path.exists(), "evaluation_results.json should exist")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["model_name"], "ProsusAI/finbert")
        self.assertEqual(data["sample_count"], 45)
        self.assertIn("ece", data["finbert"])
        self.assertIn("brier_score", data["finbert"])
        self.assertIn("confusion_matrix", data["finbert"])
        self.assertEqual(len(data["finbert"]["confusion_matrix"]), 3)
        self.assertIn("keyword_baseline", data)
        # Error count must match confusion matrix off-diagonals
        cm = np.array(data["finbert"]["confusion_matrix"])
        expected_errors = int(cm.sum() - np.trace(cm))
        self.assertEqual(data["error_count"], expected_errors)
        self.assertEqual(len(data["errors"]), expected_errors)

    def test_custom_csv_rejects_missing_columns(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            tf.write("Foo,Bar\n1,2\n")
            tmp = tf.name
        try:
            with self.assertRaises(ValueError):
                evaluation.load_evaluation_dataset(tmp)
        finally:
            Path(tmp).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
