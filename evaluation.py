"""Quantitative evaluation framework for ProsusAI/FinBERT vs. keyword baseline.

Computes real, measured classification, calibration, and latency metrics on
a labeled CSV dataset (default: ``evaluation_dataset.csv``, n=45 curated
financial headlines — 15 positive / 15 negative / 15 neutral):
- Accuracy, Macro F1, Weighted F1, per-class Precision / Recall / F1 / Support
- 3x3 Confusion Matrix (positive, neutral, negative)
- Multi-class Brier Score
- Expected Calibration Error (ECE) + reliability bin statistics
- CPU inference latency (mean, median, p95 ms/headline)
- Side-by-side comparison against the lexical keyword baseline
  (``utils.detect_financial_jargon``) on the exact same dataset
- Full error analysis of misclassified examples

Run offline to persist real measured results:
    python evaluation.py
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from utils import (
    BASE_DIR,
    FINBERT_MODEL_NAME,
    _parse_finbert_scores,
    detect_financial_jargon,
    get_finbert_model,
    preprocess_headline,
)

logger = logging.getLogger(__name__)

LABELS = ["positive", "neutral", "negative"]
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(LABELS)}

DEFAULT_EVAL_CSV = BASE_DIR / "evaluation_dataset.csv"
DEFAULT_EVAL_RESULTS_PATH = BASE_DIR / "evaluation_results.json"


def _normalize_label(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if val in LABEL_TO_IDX:
        return val
    aliases = {
        "pos": "positive",
        "bullish": "positive",
        "neg": "negative",
        "bearish": "negative",
        "neu": "neutral",
        "flat": "neutral",
    }
    return aliases.get(val)


def load_evaluation_dataset(path: str | Path = DEFAULT_EVAL_CSV) -> pd.DataFrame:
    """Load and validate a labeled evaluation CSV (requires Headline, Label)."""
    df = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in df.columns}

    h_col = next((cols_lower[k] for k in ("headline", "text", "title", "news") if k in cols_lower), None)
    l_col = next((cols_lower[k] for k in ("label", "sentiment", "target", "class") if k in cols_lower), None)

    if h_col is None or l_col is None:
        raise ValueError(
            f"Evaluation CSV must contain headline and label columns. Found: {df.columns.tolist()}"
        )

    out = pd.DataFrame({
        "Headline": df[h_col].astype(str).str.strip(),
        "Label": df[l_col].map(_normalize_label),
    })
    out = out[(out["Headline"] != "") & out["Label"].notna()].reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid rows with recognized labels (positive, neutral, negative).")
    return out


def compute_ece_and_bins(
    y_true_idx: np.ndarray,
    probs_matrix: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bins."""
    confidences = probs_matrix.max(axis=1)
    predictions = probs_matrix.argmax(axis=1)
    correctness = (predictions == y_true_idx).astype(float)

    n = len(y_true_idx)
    if n == 0:
        return 0.0, []

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correctness[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append({
                "bin_start": round(float(low), 2),
                "bin_end": round(float(high), 2),
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
            })

    return round(float(ece), 4), bins


def compute_multiclass_brier(y_true_idx: np.ndarray, probs_matrix: np.ndarray) -> float:
    """Compute multi-class Brier score (lower is better; 0 = perfect)."""
    n, k = probs_matrix.shape
    if n == 0:
        return 0.0
    one_hot = np.zeros((n, k), dtype=float)
    one_hot[np.arange(n), y_true_idx] = 1.0
    return round(float(np.mean(np.sum((probs_matrix - one_hot) ** 2, axis=1))), 4)


def _metrics_from_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0))
    prec, rec, f1_arr, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_arr[i]), 4),
            "support": int(supp[i]),
        }
        for i, lbl in enumerate(LABELS)
    }
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def evaluate_model(
    df: pd.DataFrame,
    model: Any | None = None,
    dataset_name: str = "evaluation_dataset.csv",
) -> dict[str, Any]:
    """Evaluate FinBERT and the keyword-heuristic baseline on ``df``."""
    if model is None:
        model = get_finbert_model()
    if model is None:
        raise RuntimeError("FinBERT model is unavailable; cannot run evaluation.")

    headlines = [preprocess_headline(h) or "neutral news" for h in df["Headline"].tolist()]
    y_true = df["Label"].tolist()
    y_true_idx = np.array([LABEL_TO_IDX[lbl] for lbl in y_true], dtype=int)

    # Measure real single-headline CPU latency + capture full probability matrix
    probs_rows: list[list[float]] = []
    finbert_preds: list[str] = []
    latencies_ms: list[float] = []

    for text in headlines:
        t0 = time.perf_counter()
        raw_out = model(text, truncation=True, max_length=512)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs = _parse_finbert_scores(raw_out)
        vec = [probs[lbl] for lbl in LABELS]
        probs_rows.append(vec)
        finbert_preds.append(LABELS[int(np.argmax(vec))])

    probs_matrix = np.array(probs_rows, dtype=float)
    finbert_metrics = _metrics_from_predictions(y_true, finbert_preds)
    ece, reliability_bins = compute_ece_and_bins(y_true_idx, probs_matrix, n_bins=10)
    brier = compute_multiclass_brier(y_true_idx, probs_matrix)

    # Keyword-heuristic baseline on the EXACT same headlines
    baseline_preds: list[str] = []
    for text in headlines:
        j_sent, _, _ = detect_financial_jargon(text)
        mapped = j_sent.lower()
        if mapped not in LABEL_TO_IDX:
            mapped = "neutral"
        baseline_preds.append(mapped)
    baseline_metrics = _metrics_from_predictions(y_true, baseline_preds)

    # Misclassified examples for real error analysis
    errors: list[dict[str, Any]] = []
    for i, (orig, true_lbl, pred_lbl) in enumerate(zip(df["Headline"].tolist(), y_true, finbert_preds)):
        if true_lbl != pred_lbl:
            errors.append({
                "headline": orig,
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "positive_prob": round(float(probs_matrix[i, 0]), 4),
                "neutral_prob": round(float(probs_matrix[i, 1]), 4),
                "negative_prob": round(float(probs_matrix[i, 2]), 4),
                "polarity": round(float(probs_matrix[i, 0] - probs_matrix[i, 2]), 4),
            })

    class_counts = {lbl: int(sum(1 for y in y_true if y == lbl)) for lbl in LABELS}

    return {
        "model_name": FINBERT_MODEL_NAME,
        "dataset_name": dataset_name,
        "dataset_note": (
            "Curated sanity benchmark for engineering validation and comparison. "
            "Not a substitute for large academic benchmarks such as Financial PhraseBank."
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "sample_count": len(y_true),
        "class_distribution": class_counts,
        "labels": LABELS,
        "finbert": {
            **finbert_metrics,
            "ece": ece,
            "brier_score": brier,
            "reliability_bins": reliability_bins,
        },
        "keyword_baseline": {
            **baseline_metrics,
            "description": "utils.detect_financial_jargon() lexical rule baseline",
        },
        "comparison_delta": {
            "accuracy_gain": round(finbert_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
            "macro_f1_gain": round(finbert_metrics["macro_f1"] - baseline_metrics["macro_f1"], 4),
        },
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "median": round(float(np.median(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "total_seconds": round(float(sum(latencies_ms) / 1000.0), 2),
        },
        "errors": errors,
        "error_count": len(errors),
    }


def load_saved_evaluation_results(
    path: str | Path = DEFAULT_EVAL_RESULTS_PATH,
) -> dict[str, Any] | None:
    """Load precomputed real evaluation JSON if present."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read evaluation results from %s: %s", target, exc)
        return None


def main() -> None:
    df = load_evaluation_dataset(DEFAULT_EVAL_CSV)
    print(f"Loaded {len(df)} labeled headlines from {DEFAULT_EVAL_CSV.name}")
    report = evaluate_model(df, dataset_name=DEFAULT_EVAL_CSV.name)
    DEFAULT_EVAL_RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved real evaluation results to {DEFAULT_EVAL_RESULTS_PATH.name}")
    print(
        f"FinBERT  — Accuracy: {report['finbert']['accuracy']:.4f} | "
        f"Macro F1: {report['finbert']['macro_f1']:.4f} | "
        f"ECE: {report['finbert']['ece']:.4f} | "
        f"Brier: {report['finbert']['brier_score']:.4f} | "
        f"Mean Latency: {report['latency_ms']['mean']:.1f} ms"
    )
    print(
        f"Baseline — Accuracy: {report['keyword_baseline']['accuracy']:.4f} | "
        f"Macro F1: {report['keyword_baseline']['macro_f1']:.4f}"
    )
    print(f"Errors: {report['error_count']} / {report['sample_count']}")


if __name__ == "__main__":
    main()
