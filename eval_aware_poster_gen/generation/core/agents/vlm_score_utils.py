"""Utilities for normalizing VLM visual judge scores."""

from __future__ import annotations

import math
from typing import Any, Dict

VLM_SCORE_NORMALIZATION_VERSION = "vlm_score_norm_v1"
VLM_VISUAL_SCORE_KEYS = (
    "visual_hierarchy",
    "readability",
    "layout_balance",
    "figure_text_alignment",
    "aesthetic_coherence",
)


def _to_finite_float(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(score) or math.isinf(score):
        return None
    return score


def sanitize_vlm_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize VLM visual scores to a strict 0-1 scale.

    The VLM prompt asks for unit scores, but models sometimes return 5-point,
    10-point, or percentage scores. Keep the raw values for auditability and
    expose only normalized scores in ``visual_scores``.
    """
    sanitized = dict(report or {})
    raw_scores = sanitized.get("visual_scores_raw")
    if not isinstance(raw_scores, dict):
        raw_scores = sanitized.get("visual_scores")

    sanitized["score_normalization_version"] = VLM_SCORE_NORMALIZATION_VERSION

    if not isinstance(raw_scores, dict):
        sanitized["visual_scores_raw"] = raw_scores
        sanitized["visual_scores"] = {}
        sanitized["score_scale_detected"] = "unknown"
        sanitized["status"] = "failed"
        sanitized["reason"] = sanitized.get("reason") or "missing_visual_scores"
        return sanitized

    numeric_scores: Dict[str, float] = {}
    for key, value in raw_scores.items():
        score = _to_finite_float(value)
        if score is not None:
            numeric_scores[str(key)] = score

    if not numeric_scores:
        sanitized["visual_scores_raw"] = raw_scores
        sanitized["visual_scores"] = {}
        sanitized["score_scale_detected"] = "unknown"
        sanitized["status"] = "failed"
        sanitized["reason"] = sanitized.get("reason") or "no_numeric_visual_scores"
        return sanitized

    values = list(numeric_scores.values())
    min_score = min(values)
    max_score = max(values)
    scale = "unknown"
    divisor = 1.0

    if min_score >= 0.0 and max_score <= 1.0:
        scale = "unit"
    elif min_score >= 0.0 and max_score <= 5.0 and any(score > 1.0 for score in values):
        scale = "five_point"
        divisor = 5.0
    elif min_score >= 0.0 and max_score <= 10.0 and any(score > 5.0 for score in values):
        scale = "ten_point"
        divisor = 10.0
    elif min_score >= 0.0 and max_score <= 100.0 and any(score > 10.0 for score in values):
        scale = "percent"
        divisor = 100.0

    sanitized["visual_scores_raw"] = raw_scores
    sanitized["score_scale_detected"] = scale

    if scale == "unknown":
        sanitized["visual_scores"] = {}
        sanitized["status"] = "failed"
        sanitized["reason"] = sanitized.get("reason") or "unknown_visual_score_scale"
        return sanitized

    normalized = {}
    for key, score in numeric_scores.items():
        normalized[key] = round(max(0.0, min(1.0, score / divisor)), 4)
    sanitized["visual_scores"] = normalized
    return sanitized


