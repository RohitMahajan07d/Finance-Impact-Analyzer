"""Genuine Explainable AI (XAI) utilities for ProsusAI/FinBERT.

Zero extra dependencies (reuses the already-cached FinBERT pipeline and NumPy):
- Information-theoretic uncertainty metrics (normalized Shannon entropy & top-2 margin).
- Batched word-level occlusion sensitivity (leave-one-out causal attribution):
  measures the actual polarity delta ``S(x) - S(x \\ {w_i})`` produced by
  removing each word from the headline and re-running FinBERT.
- Faithfulness / comprehensiveness check: measures how much polarity drops
  when the top-k highest-impact words are removed simultaneously.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import streamlit as st

from utils import (
    _parse_finbert_scores,
    get_finbert_model,
    preprocess_headline,
)

logger = logging.getLogger(__name__)

MAX_OCCLUSION_TOKENS = 28
_LOG2_3 = math.log2(3.0)


def compute_uncertainty_metrics(probabilities: dict[str, float]) -> dict[str, Any]:
    """Compute prediction uncertainty metrics from FinBERT softmax probabilities.

    Returns:
        - ``entropy_bits``: Shannon entropy H(p) in [0, log2(3) ≈ 1.585].
        - ``normalized_entropy``: H(p) / log2(3) in [0, 1] (0 = certain, 1 = uniform).
        - ``top1_label`` / ``top1_prob``: predicted class & probability.
        - ``top2_label`` / ``top2_prob``: runner-up class & probability.
        - ``margin``: p_(1) - p_(2) in [0, 1].
        - ``certainty_band``: ``"High"`` | ``"Moderate"`` | ``"Low"``.
    """
    ordered = sorted(
        [
            ("positive", max(0.0, float(probabilities.get("positive", 0.0)))),
            ("neutral", max(0.0, float(probabilities.get("neutral", 0.0)))),
            ("negative", max(0.0, float(probabilities.get("negative", 0.0)))),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    total = sum(p for _, p in ordered)
    if total <= 0:
        return {
            "entropy_bits": 0.0,
            "normalized_entropy": 1.0,
            "top1_label": "neutral",
            "top1_prob": 0.0,
            "top2_label": "positive",
            "top2_prob": 0.0,
            "margin": 0.0,
            "certainty_band": "Unavailable",
        }

    norm_probs = [(lbl, p / total) for lbl, p in ordered]
    entropy_bits = -sum(p * math.log2(p) for _, p in norm_probs if p > 0)
    norm_entropy = max(0.0, min(1.0, entropy_bits / _LOG2_3))

    top1_label, top1_prob = norm_probs[0]
    top2_label, top2_prob = norm_probs[1]
    margin = max(0.0, top1_prob - top2_prob)

    if top1_prob >= 0.80 and margin >= 0.50:
        band = "High"
    elif top1_prob >= 0.55 and margin >= 0.15:
        band = "Moderate"
    else:
        band = "Low"

    return {
        "entropy_bits": round(entropy_bits, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "top1_label": top1_label,
        "top1_prob": round(top1_prob, 4),
        "top2_label": top2_label,
        "top2_prob": round(top2_prob, 4),
        "margin": round(margin, 4),
        "certainty_band": band,
    }


def _score_texts_full(model: Any, texts: list[str], batch_size: int = 16) -> list[dict[str, float]]:
    """Run FinBERT in batches and return normalized probability dicts."""
    results: list[dict[str, float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        raw = model(batch, truncation=True, max_length=512)
        if isinstance(raw, dict) or (len(batch) == 1 and raw and isinstance(raw[0], dict)):
            raw = [raw]
        for item in raw:
            results.append(_parse_finbert_scores(item))
    return results


def compute_occlusion_from_model(
    headline: str,
    model: Any,
    max_tokens: int = MAX_OCCLUSION_TOKENS,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Pure, testable leave-one-out word occlusion attribution.

    For each word ``w_i`` in the preprocessed headline:
      - ``delta_polarity = (P_pos - P_neg)_base - (P_pos - P_neg)_{without w_i}``
      - Positive ``delta_polarity`` means ``w_i`` pushed sentiment **more positive**.
      - Negative ``delta_polarity`` means ``w_i`` pushed sentiment **more negative**.
      - ``comprehensiveness`` measures how much the predicted-class probability
        drops when the top-2 most influential words (matching the predicted sign)
        are removed simultaneously.
    """
    cleaned = preprocess_headline(headline)
    if not cleaned:
        return {"available": False, "reason": "Empty headline.", "tokens": []}
    if model is None:
        return {"available": False, "reason": "FinBERT model unavailable.", "tokens": []}

    words = cleaned.split()
    if len(words) < 2:
        return {
            "available": False,
            "reason": "Need at least 2 words to compute leave-one-out attribution.",
            "tokens": [],
        }

    truncated = False
    if len(words) > max_tokens:
        words = words[:max_tokens]
        truncated = True

    base_text = " ".join(words)
    variants = [base_text] + [
        " ".join(words[:idx] + words[idx + 1 :]) for idx in range(len(words))
    ]

    all_probs = _score_texts_full(model, variants, batch_size=batch_size)
    base_probs = all_probs[0]
    base_polarity = base_probs["positive"] - base_probs["negative"]
    base_label = max(base_probs, key=lambda k: base_probs[k])
    base_pred_prob = base_probs[base_label]

    token_rows: list[dict[str, Any]] = []
    for idx, word in enumerate(words):
        occ_probs = all_probs[idx + 1]
        occ_polarity = occ_probs["positive"] - occ_probs["negative"]
        delta_polarity = base_polarity - occ_polarity
        delta_pred_prob = base_pred_prob - occ_probs[base_label]
        token_rows.append({
            "index": idx,
            "token": word,
            "delta_polarity": round(float(delta_polarity), 4),
            "delta_pred_prob": round(float(delta_pred_prob), 4),
            "abs_impact": round(abs(float(delta_polarity)), 4),
            "occluded_polarity": round(float(occ_polarity), 4),
        })

    max_abs = max((row["abs_impact"] for row in token_rows), default=0.0)
    for row in token_rows:
        row["normalized_impact"] = (
            round(row["delta_polarity"] / max_abs, 4) if max_abs > 1e-6 else 0.0
        )

    # Faithfulness (comprehensiveness): drop top-2 tokens supporting base prediction
    supporting_sorted = sorted(
        token_rows,
        key=lambda r: r["delta_pred_prob"],
        reverse=True,
    )
    top_k_indices = {r["index"] for r in supporting_sorted[: min(2, len(words) - 1)]}
    top_k_words = [r["token"] for r in supporting_sorted[: min(2, len(words) - 1)]]
    ablated_text = " ".join(w for idx, w in enumerate(words) if idx not in top_k_indices)
    ablated_probs = _score_texts_full(model, [ablated_text], batch_size=1)[0]
    comprehensiveness = round(float(base_pred_prob - ablated_probs[base_label]), 4)
    ablated_polarity = ablated_probs["positive"] - ablated_probs["negative"]

    # Rank positive and negative drivers separately
    top_positive = sorted(
        [r for r in token_rows if r["delta_polarity"] > 0.005],
        key=lambda r: r["delta_polarity"],
        reverse=True,
    )[:5]
    top_negative = sorted(
        [r for r in token_rows if r["delta_polarity"] < -0.005],
        key=lambda r: r["delta_polarity"],
    )[:5]

    return {
        "available": True,
        "method": "Leave-one-out word occlusion sensitivity (real FinBERT inference)",
        "base_text": base_text,
        "base_label": base_label,
        "base_pred_prob": round(float(base_pred_prob), 4),
        "base_polarity": round(float(base_polarity), 4),
        "base_probabilities": {k: round(float(v), 4) for k, v in base_probs.items()},
        "truncated": truncated,
        "max_tokens": max_tokens,
        "tokens": token_rows,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "faithfulness": {
            "removed_tokens": top_k_words,
            "comprehensiveness_prob_drop": comprehensiveness,
            "ablated_polarity": round(float(ablated_polarity), 4),
            "polarity_shift": round(float(base_polarity - ablated_polarity), 4),
            "ablated_label": max(ablated_probs, key=lambda k: ablated_probs[k]),
        },
        "max_abs_impact": round(float(max_abs), 4),
    }


@st.cache_data(max_entries=100, show_spinner=False)
def explain_headline_cached(headline: str) -> dict[str, Any]:
    """Cached wrapper around live FinBERT word occlusion attribution."""
    try:
        model = get_finbert_model()
        return compute_occlusion_from_model(headline, model)
    except Exception as exc:
        logger.exception("Error computing token attribution: %s", exc)
        return {
            "available": False,
            "reason": "Failed to compute token-level attribution.",
            "tokens": [],
        }
