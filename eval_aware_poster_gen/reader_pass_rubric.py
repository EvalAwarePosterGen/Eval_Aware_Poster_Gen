"""Shared reader-task facets for reader-centered poster generation and evaluation."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Sequence


READER_PASS_RUBRIC: Dict[str, Dict[str, Any]] = {
    "skim_5s": {
        "label": "visual entry reader task",
        "short_label": "skim",
        "reader_task": "Find an approachable visual entry point and reading path without displacing content.",
        "observable_criteria": [
            "title and main visual anchor are immediately visible",
            "visual hierarchy guides attention without requiring detailed reading",
            "figures, tables, and text blocks feel approachable rather than dense",
            "section structure and reading path are visually clear",
            "visual entry is satisfied by a compact anchor, hierarchy, or reading path, not by adding oversized figures",
        ],
        "failure_modes": [
            "no clear visual entry point",
            "dense text dominates the first impression",
            "main figure/table is hidden, tiny, or unrelated to nearby text",
            "layout hierarchy makes the poster hard to start reading",
            "oversized visuals are selected merely to create visual impact",
        ],
        "score_field": "skim_5s_score",
        "priority": 1,
        "preferred_goal_roles": [
            "visual",
            "visual_entry",
            "visual_anchor",
            "layout",
            "hierarchy",
            "entry",
            "navigation",
            "attention",
        ],
    },
    "understand_30s": {
        "label": "Content-answerability reader task",
        "short_label": "understand",
        "reader_task": "Recover the paper's problem, method, results, and contribution from poster text.",
        "observable_criteria": [
            "problem, method, result, and contribution can be reconstructed from visible text",
            "section order supports a coherent scientific story",
            "main claims are concise enough for quick comprehension",
            "takeaways connect methods and results without forcing a deep read",
        ],
        "failure_modes": [
            "problem-method-result story is incomplete",
            "important sections are present but disconnected",
            "reader cannot tell what the contribution is",
            "bullets are too vague or too dense for 30-second understanding",
        ],
        "score_field": "understand_30s_score",
        "priority": 1,
        "preferred_goal_roles": [
            "problem",
            "method",
            "approach",
            "result",
            "finding",
            "contribution",
            "takeaway",
            "story",
        ],
    },
    "deep_read": {
        "label": "Evidence-verification reader task",
        "short_label": "deep",
        "reader_task": "Verify evidence, details, figure-text grounding, and scope or limitations.",
        "observable_criteria": [
            "key claims are supported by nearby figures, tables, or source-grounded details",
            "figure/table captions and surrounding text agree",
            "details are accurate enough to answer paper-specific questions",
            "scope, limitation, availability, or caveat information is visible when supported",
        ],
        "failure_modes": [
            "claims lack visible evidence",
            "visuals and nearby text do not correspond",
            "details are missing, misleading, or unsupported",
            "scope, limitations, or availability caveats are absent when needed",
        ],
        "score_field": "deep_read_score",
        "priority": 1,
        "preferred_goal_roles": [
            "evidence",
            "detail",
            "grounding",
            "figure",
            "table",
            "scope",
            "limitation",
            "availability",
            "caveat",
        ],
    },
}

READER_PASS_KEYS = tuple(READER_PASS_RUBRIC.keys())
READER_PASS_SET = set(READER_PASS_KEYS)
# Keep public keys stable, but use this order when content selection or repair
# needs a deterministic tie-breaker. It prevents visual entry from becoming a
# de facto first-stage optimization target.
READER_TASK_PLANNING_ORDER = ("understand_30s", "deep_read", "skim_5s")
READER_PASS_ALIASES = {
    "skim": "skim_5s",
    "5s": "skim_5s",
    "visual": "skim_5s",
    "visual_entry": "skim_5s",
    "skim_5s": "skim_5s",
    "understand": "understand_30s",
    "30s": "understand_30s",
    "content": "understand_30s",
    "content_understanding": "understand_30s",
    "understand_30s": "understand_30s",
    "deep": "deep_read",
    "evidence": "deep_read",
    "verification": "deep_read",
    "deep_read": "deep_read",
}


def normalize_reader_pass(value: Any, default: str = "understand_30s") -> str:
    """Return a stable reader-pass key without changing existing public keys."""
    key = READER_PASS_ALIASES.get(str(value or "").strip().lower())
    if key:
        return key
    return default if default in READER_PASS_SET else "understand_30s"


def normalize_reader_passes(raw_passes: Any, default: Sequence[str] = READER_PASS_KEYS) -> List[str]:
    """Normalize comma-separated or list reader-pass controls while preserving order."""
    if not raw_passes:
        return list(default)
    if isinstance(raw_passes, str):
        candidates = [part.strip() for part in raw_passes.split(",")]
    elif isinstance(raw_passes, Iterable):
        candidates = [str(part).strip() for part in raw_passes]
    else:
        return list(default)

    out: List[str] = []
    for candidate in candidates:
        key = READER_PASS_ALIASES.get(candidate.lower())
        if key and key not in out:
            out.append(key)
    return out or list(default)


def reader_pass_prompt_context(pass_keys: Sequence[str] | None = None) -> Dict[str, Any]:
    active = normalize_reader_passes(list(pass_keys) if pass_keys else None)
    instructions = []
    schema = {}
    for pass_key in active:
        rubric = READER_PASS_RUBRIC[pass_key]
        instructions.append(
            f"- {rubric['label']} ({pass_key}): {rubric['reader_task']}\n"
            f"   Observable criteria: {'; '.join(rubric['observable_criteria'])}.\n"
            f"   Common failures: {'; '.join(rubric['failure_modes'])}."
        )
        schema[pass_key] = {"score": 0.0, "strengths": [], "failures": []}
    return {
        "reader_pass_instructions": "\n".join(instructions),
        "reader_pass_schema": json.dumps(schema, indent=4),
        "reader_pass_ids": ", ".join(active),
        "qa_pass_labels": " | ".join([READER_PASS_RUBRIC[key]["short_label"] for key in active] + ["none"]),
    }


def reader_pass_trace() -> List[Dict[str, Any]]:
    """Return rubric rows suitable for persisted reader-state traces."""
    return [
        {
            "name": pass_key,
            "label": rubric["label"],
            "reader_task": rubric["reader_task"],
            "observable_criteria": list(rubric["observable_criteria"]),
            "failure_modes": list(rubric["failure_modes"]),
            "score_field": rubric["score_field"],
        }
        for pass_key, rubric in READER_PASS_RUBRIC.items()
    ]


def reader_goal_planner_guidance() -> str:
    """Human-readable guidance inserted into the ReaderGoalPlanner prompt."""
    lines = []
    for pass_key, rubric in READER_PASS_RUBRIC.items():
        lines.append(
            f"- {pass_key} / {rubric['label']}: {rubric['reader_task']} "
            f"Use as a parallel reader task for {', '.join(rubric['preferred_goal_roles'])} goals."
        )
    return "\n".join(lines)


def official_image_only_score_schema() -> str:
    score_fields = {
        rubric["score_field"]: 0.0
        for rubric in READER_PASS_RUBRIC.values()
    }
    score_fields.update({
        "readability": 0.0,
        "layout_balance": 0.0,
        "visual_hierarchy": 0.0,
        "aesthetic_coherence": 0.0,
        "scan_understanding": 0.0,
        "visual_text_grounding": 0.0,
        "hard_gate_cap": 1.0,
        "hard_gate_reasons": [],
    })
    return json.dumps(score_fields, indent=2)


def official_image_only_definitions() -> str:
    lines = []
    for rubric in READER_PASS_RUBRIC.values():
        lines.append(
            f"- {rubric['score_field']}: {rubric['label']}. {rubric['reader_task']} "
            f"Judge observable criteria: {'; '.join(rubric['observable_criteria'])}."
        )
    lines.extend([
        "- readability: text legibility, font size, contrast, and density from the poster image.",
        "- layout_balance: whether columns/regions are spatially balanced without hard overflow.",
        "- visual_hierarchy: whether title, main visual anchor, section grouping, and emphasis establish a clear reading path.",
        "- aesthetic_coherence: consistency of color, typography, spacing, and visual style.",
        "- scan_understanding: legacy compatibility field for quick poster understanding; do not use it to redefine the parallel reader tasks.",
        "- visual_text_grounding: whether figures/tables/images visibly support nearby text instead of feeling unrelated.",
        "- hard_gate_cap: cap the final reader-facing score when hard failures exist, such as unreadable text, severe overflow, missing main result, or unrelated visuals.",
    ])
    return "\n".join(lines)


def stage_role_alignment(goal: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether a reader goal is assigned to the stage implied by its role text."""
    stage = normalize_reader_pass(goal.get("stage"))
    inferred = _infer_stage_from_answer_type(goal) or _infer_stage_from_text(_goal_role_text(goal))
    aligned = inferred is None or inferred == stage
    return {
        "goal_id": goal.get("goal_id"),
        "stage": stage,
        "expected_stage": inferred or "ambiguous",
        "aligned": aligned,
        "reason": "ambiguous_role" if inferred is None else f"{inferred}_role_keywords",
    }


def _infer_stage_from_answer_type(goal: Dict[str, Any]) -> str | None:
    answer_type = str(goal.get("answer_type") or "").strip().lower()
    if not answer_type:
        return None
    for pass_key, rubric in READER_PASS_RUBRIC.items():
        if answer_type in set(rubric["preferred_goal_roles"]):
            return pass_key
    return None


def _goal_role_text(goal: Dict[str, Any]) -> str:
    return " ".join([
        str(goal.get("answer_type") or ""),
        str(goal.get("goal_coverage_role") or ""),
        str(goal.get("design_role") or ""),
        str(goal.get("question") or ""),
        str(goal.get("expected_answer") or ""),
        str(goal.get("poster_design_hint") or ""),
    ]).lower()


def _infer_stage_from_text(text: str) -> str | None:
    tokens = set(re.findall(r"[a-z0-9_]+", text or ""))
    joined = " ".join(sorted(tokens))
    for pass_key in ("deep_read", "understand_30s", "skim_5s"):
        keywords = set(READER_PASS_RUBRIC[pass_key]["preferred_goal_roles"])
        if tokens.intersection(keywords):
            return pass_key
    if any(phrase in joined for phrase in ["main visual", "visual anchor", "reading path"]):
        return "skim_5s"
    if any(phrase in joined for phrase in ["problem method", "method result", "main contribution"]):
        return "understand_30s"
    if any(phrase in joined for phrase in ["figure text", "table text", "support claim"]):
        return "deep_read"
    return None
