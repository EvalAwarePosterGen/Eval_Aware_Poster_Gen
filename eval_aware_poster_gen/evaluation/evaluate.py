"""Path-based evaluation for generated poster directories."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml
from eval_aware_poster_gen.config import ensure_dir, load_env, load_yaml, resolve_path
from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator
from eval_aware_poster_gen.generation.core.agents.vlm_score_utils import sanitize_vlm_report
from eval_aware_poster_gen.generation.core.state.poster_state import TimingMetrics, _get_model_config
from eval_aware_poster_gen.manifest import read_json, read_manifest, split_csv, write_json


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    fields = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _flatten(prefix: str, value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, child in value.items():
            out.update(_flatten(f"{prefix}.{key}" if prefix else str(key), child))
        return out
    if isinstance(value, list):
        return {f"{prefix}.count": len(value)}
    return {prefix: value}


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _score(row: Dict[str, Any], key: str) -> float | None:
    value = _to_float(row.get(key))
    return _clamp(value) if value is not None else None


def _weighted_mean(values: Iterable[tuple[str, float | None, float]]) -> tuple[float | None, List[str]]:
    total = 0.0
    weight_sum = 0.0
    missing: List[str] = []
    for name, value, weight in values:
        if value is None:
            missing.append(name)
            continue
        total += value * weight
        weight_sum += weight
    if weight_sum <= 0:
        return None, missing
    return _clamp(total / weight_sum), missing


def _prefixed_scores(prefix: str, values: Dict[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}.{key}": value for key, value in values.items()}


def _summarize(rows: List[Dict[str, Any]], group_key: str = "method") -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(group_key, "unknown")), []).append(row)
    summaries: List[Dict[str, Any]] = []
    for method, group in grouped.items():
        out: Dict[str, Any] = {group_key: method, "n": len(group)}
        numeric_fields = sorted({
            key for row in group for key, value in row.items()
            if key not in {group_key, "paper_id"} and _to_float(value) is not None
        })
        for field in numeric_fields:
            values = [_to_float(row.get(field)) for row in group]
            values = [value for value in values if value is not None]
            if not values:
                continue
            out[f"{field}.mean"] = statistics.fmean(values)
            out[f"{field}.std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            out[f"{field}.ci95"] = 1.96 * out[f"{field}.std"] / math.sqrt(len(values)) if len(values) > 1 else 0.0
        summaries.append(out)
    return summaries


def _load_first(content_dir: Path, names: Iterable[str], default: Any) -> Any:
    for name in names:
        value = read_json(content_dir / name, default=None)
        if value:
            return value
    return default


def _load_portable_trace(content_dir: Path) -> Dict[str, Any]:
    """Load the optional cross-system trace schema used by official hybrid eval."""
    trace = read_json(content_dir / "official_trace.json", default={}) or {}
    return trace if isinstance(trace, dict) else {}


def _internal_metrics(paper_dir: Path, poster_width: float, poster_height: float) -> Dict[str, Any]:
    content_dir = paper_dir / "content"
    portable_trace = _load_portable_trace(content_dir)
    story_board = _load_first(content_dir, ["repaired_story_board.json", "optimized_story_board.json", "story_board.json"], {})
    layout_data = _load_first(content_dir, ["final_design_layout.json", "styled_layout.json", "initial_layout_data.json"], [])
    column_analysis = _load_first(content_dir, ["final_column_analysis.json", "column_analysis.json"], {})
    color_scheme = read_json(content_dir / "color_scheme.json", default={}) or {}
    images = read_json(paper_dir / "assets" / "figures.json", default={}) or {}
    tables = read_json(paper_dir / "assets" / "tables.json", default={}) or {}
    reader_goals = read_json(content_dir / "reader_goals.json", default={}) or {}
    if portable_trace:
        sections = portable_trace.get("sections") or (portable_trace.get("spatial_content_plan") or {}).get("sections")
        if sections and not story_board:
            story_board = {"spatial_content_plan": {"sections": sections}}
        layout_data = layout_data or portable_trace.get("layout") or portable_trace.get("layout_data") or []
        column_analysis = column_analysis or portable_trace.get("column_analysis") or {}
        images = images or portable_trace.get("images") or portable_trace.get("figures") or {}
        tables = tables or portable_trace.get("tables") or {}
    if not story_board or not layout_data:
        return {"internal.status": "unavailable"}
    evaluator = PosterMetricEvaluator()
    state = {
        "poster_width": poster_width,
        "poster_height": poster_height,
        "story_board": story_board,
        "optimized_story_board": story_board,
        "design_layout": layout_data,
        "final_column_analysis": column_analysis,
        "color_scheme": color_scheme,
        "images": images,
        "tables": tables,
        "reader_goals": reader_goals,
    }
    metrics = evaluator.evaluate(state, story_board=story_board, layout_data=layout_data, column_analysis=column_analysis)
    write_json(content_dir / "metric_scores.json", metrics)
    return _flatten("internal", metrics)


def _style_distinctness_metrics(paper_dir: Path) -> Dict[str, Any]:
    report = read_json(paper_dir / "content" / "style_distinctness_report.json", default={}) or {}
    if not report:
        return {"style.status": "unavailable"}
    return _flatten("style", report)


def _image_message(poster_png: Path, text: str) -> str:
    image_data = base64.b64encode(poster_png.read_bytes()).decode()
    return json.dumps([
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
    ])


def _poster_png_path(paper_dir: Path) -> Path | None:
    """Resolve a poster preview image from generated output conventions."""
    preferred = [
        paper_dir / "poster.png",
        paper_dir / f"{paper_dir.name}.png",
    ]
    for candidate in preferred:
        if candidate.exists():
            return candidate
    candidates = sorted(
        path for path in paper_dir.glob("*.png")
        if not path.name.startswith(".")
    )
    return candidates[0] if candidates else None


def _vlm_report(paper_dir: Path, model_name: str, skip_existing: bool) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    content_dir = ensure_dir(paper_dir / "content")
    report_path = content_dir / "official_vlm_report.json"
    if skip_existing and report_path.exists():
        report = read_json(report_path, default={}) or {}
        scores = report.get("visual_scores", {})
        out = _flatten("official.vlm", scores)
        out.update(_flatten("internal.vlm", scores))
        return out
    poster_png = _poster_png_path(paper_dir)
    if not poster_png:
        return {"official.vlm.status": "missing_poster_png", "internal.vlm.status": "missing_poster_png"}
    prompt = """
You are an independent evaluator of a scientific poster image.
Judge only from the final poster image. Do not assume access to generation traces,
layout JSON, planner goals, or repair logs.

Return strict JSON:
{
  "visual_scores": {
    "visual_hierarchy": 0.0,
    "readability": 0.0,
    "layout_balance": 0.0,
    "figure_text_alignment": 0.0,
    "aesthetic_coherence": 0.0
  },
  "rationale": "brief evidence-based explanation"
}

All scores must be in [0, 1].
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("image-only visual judge for scientific poster images", _get_model_config(model_name), state, "official_vlm_eval")
    response = agent.step(_image_message(poster_png, prompt))
    report = extract_json(response.content)
    report.update({"status": "complete", "image_path": str(poster_png), "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
    report = sanitize_vlm_report(report)
    write_json(report_path, report)
    scores = report.get("visual_scores", {})
    out = _flatten("official.vlm", scores)
    out.update(_flatten("internal.vlm", scores))
    return out


def _qa_eval(paper_dir: Path, asset_dir: Path, model_name: str) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    qa = read_json(asset_dir / "qa.json", default={}) or {}
    questions = qa.get("questions") or qa.get("qa") or []
    poster_png = _poster_png_path(paper_dir)
    if not questions or not poster_png:
        return {"paper2poster.qa.status": "unavailable"}
    prompt = f"""
Grade whether the poster answers each question.
Return strict JSON: {{"avg_understanding_accuracy": 0.0, "avg_detail_accuracy": 0.0, "scores": [0.0]}}.
Scores must be 0.0-1.0.

Questions:
{json.dumps(questions, ensure_ascii=False, indent=2)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("PaperQuiz-style poster grader", _get_model_config(model_name), state, "qa_eval")
    report = extract_json(agent.step(_image_message(poster_png, prompt)).content)
    return _flatten("paper2poster.qa", report)


def _checklist_eval(paper_dir: Path, asset_dir: Path, model_name: str) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    checklist_path = asset_dir / "checklist.yaml"
    poster_png = _poster_png_path(paper_dir)
    if not checklist_path.exists() or not poster_png:
        return {"p2p.status": "unavailable"}
    with open(checklist_path, "r", encoding="utf-8") as f:
        checklist = yaml.safe_load(f) or {}
    prompt = f"""
Score this poster against the checklist.
Return strict JSON with 0.0-1.0 scores:
{{"common_score": 0.0, "specific_score": 0.0, "common_item_scores": [], "specific_item_scores": []}}

Checklist:
{yaml.safe_dump(checklist, allow_unicode=True, sort_keys=False)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("P2P-style checklist poster grader", _get_model_config(model_name), state, "checklist_eval")
    report = extract_json(agent.step(_image_message(poster_png, prompt)).content)
    write_json(paper_dir / "content" / "p2p_checklist_report.json", report)
    return _flatten("p2p", report)


def _goal_coverage_metrics(paper_dir: Path) -> Dict[str, Any]:
    content_dir = paper_dir / "content"
    report = _load_first(
        content_dir,
        ["goal_coverage_report.json", "goal_coverage_report_augmented.json", "goal_coverage_report_raw.json"],
        {},
    )
    if not report:
        return {"reader_goal.status": "unavailable"}
    covered = report.get("covered_goals") or []
    weak = report.get("weakly_covered_goals") or []
    missing = report.get("missing_goals") or []
    return {
        "reader_goal.status": report.get("status", "complete"),
        "reader_goal.fulfillment_score": report.get("overall_score"),
        "reader_goal.must_goal_coverage": report.get("must_goal_coverage"),
        "reader_goal.covered_goals.count": len(covered) if isinstance(covered, list) else 0,
        "reader_goal.weakly_covered_goals.count": len(weak) if isinstance(weak, list) else 0,
        "reader_goal.missing_goals.count": len(missing) if isinstance(missing, list) else 0,
        "reader_goal.source": report.get("source", ""),
    }


def _reader_critic_metrics(paper_dir: Path) -> Dict[str, Any]:
    report = read_json(paper_dir / "content" / "reader_critic_report.json", default={}) or {}
    if not report:
        return {"reader_critic.status": "unavailable"}
    passes = report.get("reader_passes") or {}
    skim = _to_float((passes.get("skim_5s") or {}).get("score")) if isinstance(passes, dict) else None
    understand = _to_float((passes.get("understand_30s") or {}).get("score")) if isinstance(passes, dict) else None
    deep = _to_float((passes.get("deep_read") or {}).get("score")) if isinstance(passes, dict) else None
    scan, _ = _weighted_mean([
        ("skim_5s", _clamp(skim) if skim is not None else None, 0.4),
        ("understand_30s", _clamp(understand) if understand is not None else None, 0.4),
        ("deep_read", _clamp(deep) if deep is not None else None, 0.2),
    ])
    overall = report.get("overall_scores") or {}
    return {
        "reader_critic.status": report.get("status", "complete"),
        "reader_critic.scan_understanding": round(scan, 4) if scan is not None else None,
        "reader_critic.skim_5s": round(_clamp(skim), 4) if skim is not None else None,
        "reader_critic.understand_30s": round(_clamp(understand), 4) if understand is not None else None,
        "reader_critic.deep_read": round(_clamp(deep), 4) if deep is not None else None,
        "reader_critic.paperquiz_readiness": overall.get("paperquiz_readiness"),
        "reader_critic.visual_hierarchy": overall.get("visual_hierarchy"),
        "reader_critic.readability": overall.get("readability"),
    }


def _reference_goal_eval(paper_dir: Path, asset_dir: Path, model_name: str, skip_existing: bool) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    goals = read_json(asset_dir / "reader_goals.json", default={}) or {}
    goal_items = goals.get("reader_goals") if isinstance(goals, dict) else None
    if not goal_items:
        return {"official.reference_goal.status": "unavailable"}
    poster_png = _poster_png_path(paper_dir)
    if not poster_png:
        return {"official.reference_goal.status": "missing_poster_png"}
    report_path = ensure_dir(paper_dir / "content") / "official_reference_goal_report.json"
    if skip_existing and report_path.exists():
        report = read_json(report_path, default={}) or {}
        return _flatten("official.reference_goal", report)
    prompt = f"""
Judge whether the final poster image lets a reader satisfy each frozen reader goal.
Use only the poster image and the frozen goals below. Do not use generation traces.

Return strict JSON:
{{
  "fulfillment_score": 0.0,
  "covered_goals": [],
  "weakly_covered_goals": [],
  "missing_goals": [],
  "rationale": "brief explanation"
}}

Frozen reader goals:
{json.dumps(goal_items, ensure_ascii=False, indent=2)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("image-only frozen reader-goal judge", _get_model_config(model_name), state, "official_goal_eval")
    response = agent.step(_image_message(poster_png, prompt))
    report = extract_json(response.content)
    report.update({"status": "complete", "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
    write_json(report_path, report)
    return _flatten("official.reference_goal", report)


def _diagnostic_scan_understanding(row: Dict[str, Any]) -> float | None:
    explicit = _score(row, "reader_critic.scan_understanding")
    if explicit is not None:
        return explicit
    scan, _ = _weighted_mean([
        ("visual_hierarchy", _score(row, "internal.vlm.visual_hierarchy"), 0.4),
        ("figure_text_alignment", _score(row, "internal.vlm.figure_text_alignment"), 0.3),
        ("p2p_common", _score(row, "p2p.common_score"), 0.3),
    ])
    return scan


def _official_scan_understanding(row: Dict[str, Any]) -> float | None:
    scan, _ = _weighted_mean([
        ("visual_hierarchy", _score(row, "official.vlm.visual_hierarchy"), 0.40),
        ("layout_balance", _score(row, "official.vlm.layout_balance"), 0.25),
        ("readability", _score(row, "official.vlm.readability"), 0.20),
        ("p2p_common", _score(row, "p2p.common_score"), 0.15),
    ])
    return scan


def _official_poster_proxy(row: Dict[str, Any]) -> float | None:
    image_proxy, _ = _weighted_mean([
        ("readability", _score(row, "official.vlm.readability"), 0.30),
        ("layout_balance", _score(row, "official.vlm.layout_balance"), 0.25),
        ("visual_hierarchy", _score(row, "official.vlm.visual_hierarchy"), 0.20),
        ("aesthetic_coherence", _score(row, "official.vlm.aesthetic_coherence"), 0.15),
        ("checklist_specific", _score(row, "p2p.specific_score"), 0.10),
    ])
    return image_proxy


def _qa_answerability(row: Dict[str, Any]) -> float | None:
    qa_answerability, _ = _weighted_mean([
        ("understanding", _score(row, "paper2poster.qa.avg_understanding_accuracy"), 0.5),
        ("detail", _score(row, "paper2poster.qa.avg_detail_accuracy"), 0.5),
    ])
    return qa_answerability


def _p2p_checklist_score(row: Dict[str, Any]) -> float | None:
    checklist, _ = _weighted_mean([
        ("common", _score(row, "p2p.common_score"), 0.5),
        ("specific", _score(row, "p2p.specific_score"), 0.5),
    ])
    return checklist


def _official_image_reader_score(row: Dict[str, Any], final_config: Dict[str, Any]) -> tuple[float | None, List[str], Dict[str, float | None]]:
    qa_answerability = _qa_answerability(row)
    scan = _official_scan_understanding(row)
    image_alignment = _score(row, "official.vlm.figure_text_alignment")
    checklist = _p2p_checklist_score(row)
    weights = final_config.get("image_reader_weights") or {}
    score, missing = _weighted_mean([
        ("qa_answerability", qa_answerability, float(weights.get("qa_answerability", 0.45))),
        ("scan_understanding", scan, float(weights.get("scan_understanding", 0.25))),
        ("image_visual_text_alignment", image_alignment, float(weights.get("image_visual_text_alignment", 0.20))),
        ("p2p_checklist", checklist, float(weights.get("p2p_checklist", 0.10))),
    ])
    return score, missing, {
        "qa_answerability": qa_answerability,
        "scan_understanding": scan,
        "image_visual_text_alignment": image_alignment,
        "p2p_checklist": checklist,
    }


def _official_trace_utility_score(row: Dict[str, Any], final_config: Dict[str, Any]) -> tuple[float | None, List[str], Dict[str, float | None]]:
    section_selection = _score(row, "internal.reader.role_coverage")
    evidence_fidelity = _score(row, "internal.subscores.content_fidelity")
    trace_grounding = _score(row, "internal.design.visual_text_grounding_score")
    weights = final_config.get("trace_utility_weights") or {}
    score, missing = _weighted_mean([
        ("section_selection", section_selection, float(weights.get("section_selection", 0.40))),
        ("evidence_fidelity", evidence_fidelity, float(weights.get("evidence_fidelity", 0.30))),
        ("trace_visual_text_grounding", trace_grounding, float(weights.get("trace_visual_text_grounding", 0.30))),
    ])
    return score, missing, {
        "section_selection": section_selection,
        "evidence_fidelity": evidence_fidelity,
        "trace_visual_text_grounding": trace_grounding,
    }


def _font_floor_score(row: Dict[str, Any]) -> float | None:
    min_body = _to_float(row.get("internal.design.min_body_font_size"))
    if min_body is None:
        return None
    if min_body < 36:
        return 0.30
    if min_body <= 36:
        return 0.75
    if min_body < 40:
        return 0.85
    if min_body < 42:
        return 0.93
    return 1.0


def _portable_readability_safety(row: Dict[str, Any]) -> float | None:
    score, _ = _weighted_mean([
        ("image_readability", _score(row, "official.vlm.readability"), 0.60),
        ("font_floor", _font_floor_score(row), 0.40),
    ])
    return score


def _official_portable_poster_proxy(row: Dict[str, Any], final_config: Dict[str, Any]) -> tuple[float | None, List[str], Dict[str, float | None]]:
    layout_health = _score(row, "internal.layout.layout_health")
    readability_safety = _portable_readability_safety(row)
    visual_hierarchy = _score(row, "official.vlm.visual_hierarchy")
    legacy_aesthetic = _score(row, "internal.subscores.aesthetic_proxy")
    weights = final_config.get("poster_proxy_weights") or {}
    score, missing = _weighted_mean([
        ("layout_health", layout_health, float(weights.get("layout_health", 0.45))),
        ("readability_safety", readability_safety, float(weights.get("readability_safety", 0.25))),
        ("visual_hierarchy", visual_hierarchy, float(weights.get("visual_hierarchy", 0.15))),
        ("legacy_aesthetic_proxy", legacy_aesthetic, float(weights.get("legacy_aesthetic_proxy", 0.15))),
    ])
    return score, missing, {
        "layout_health": layout_health,
        "readability_safety": readability_safety,
        "visual_hierarchy": visual_hierarchy,
        "legacy_aesthetic_proxy": legacy_aesthetic,
    }


def _official_hard_gate(row: Dict[str, Any]) -> tuple[float, List[str]]:
    cap = 1.0
    reasons: List[str] = []
    readability = _score(row, "official.vlm.readability")
    layout_balance = _score(row, "official.vlm.layout_balance")
    alignment = _score(row, "official.vlm.figure_text_alignment")
    overflow = _to_float(row.get("internal.layout.overflow_count")) or 0.0
    overlap = _to_float(row.get("internal.layout.overlap_count")) or 0.0
    long_bullets = _to_float(row.get("internal.content.long_bullet_count")) or 0.0
    total_bullets = _to_float(row.get("internal.content.total_bullet_count")) or 0.0
    min_body = _to_float(row.get("internal.design.min_body_font_size"))

    if readability is not None:
        if readability < 0.50:
            cap = min(cap, 0.60)
            reasons.append("severe_image_readability")
        elif readability < 0.65:
            cap = min(cap, 0.75)
            reasons.append("weak_image_readability")
    if layout_balance is not None and layout_balance < 0.60:
        cap = min(cap, 0.80)
        reasons.append("weak_image_layout_balance")
    if alignment is not None:
        if alignment < 0.35:
            cap = min(cap, 0.70)
            reasons.append("severe_image_text_misalignment")
        elif alignment < 0.50:
            cap = min(cap, 0.82)
            reasons.append("weak_image_text_alignment")
    if overflow > 0:
        cap = min(cap, 0.70)
        reasons.append("trace_overflow")
    if overlap > 0:
        cap = min(cap, 0.70)
        reasons.append("trace_overlap")
    if min_body is not None:
        if min_body < 36:
            cap = min(cap, 0.60)
            reasons.append("severe_small_body_font")
        elif min_body <= 36:
            cap = min(cap, 0.82)
            reasons.append("minimum_body_font")
        elif min_body < 40:
            cap = min(cap, 0.88)
            reasons.append("small_body_font")
        elif min_body < 42:
            cap = min(cap, 0.93)
            reasons.append("compressed_body_font")
    if total_bullets > 0 and long_bullets / total_bullets > 0.25:
        cap = min(cap, 0.85)
        reasons.append("dense_long_bullets")
    return cap, reasons


def _diagnostic_hard_gate(row: Dict[str, Any]) -> tuple[float, List[str]]:
    cap = 1.0
    reasons: List[str] = []
    overflow = _to_float(row.get("internal.layout.overflow_count")) or 0.0
    overlap = _to_float(row.get("internal.layout.overlap_count")) or 0.0
    key_mismatch = _to_float(row.get("internal.design.visual_text_key_mismatch_count")) or 0.0
    long_bullets = _to_float(row.get("internal.content.long_bullet_count")) or 0.0
    total_bullets = _to_float(row.get("internal.content.total_bullet_count")) or 0.0
    min_body = _to_float(row.get("internal.design.min_body_font_size"))

    if overflow > 0:
        cap = min(cap, 0.70)
        reasons.append("overflow")
    if overlap > 0:
        cap = min(cap, 0.70)
        reasons.append("overlap")
    if min_body is not None:
        if min_body < 36:
            cap = min(cap, 0.60)
            reasons.append("severe_small_body_font")
        elif min_body <= 36:
            cap = min(cap, 0.82)
            reasons.append("minimum_body_font")
        elif min_body < 40:
            cap = min(cap, 0.88)
            reasons.append("small_body_font")
        elif min_body < 42:
            cap = min(cap, 0.93)
            reasons.append("compressed_body_font")
    if total_bullets > 0 and long_bullets / total_bullets > 0.25:
        cap = min(cap, 0.85)
        reasons.append("dense_long_bullets")
    if key_mismatch >= 2:
        cap = min(cap, 0.80)
        reasons.append("multiple_key_visual_text_mismatches")
    elif key_mismatch > 0:
        cap = min(cap, 0.88)
        reasons.append("key_visual_text_mismatch")
    return cap, reasons


def _official_reader_centric_final(row: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    final_config = config.get("official_score") or config.get("final_score") or {}
    image_weight = float(final_config.get("image_reader_weight", 0.50))
    trace_weight = float(final_config.get("trace_utility_weight", 0.30))
    proxy_weight = float(final_config.get("poster_proxy_weight", 0.20))
    total_weight = max(image_weight + trace_weight + proxy_weight, 1e-9)
    image_weight /= total_weight
    trace_weight /= total_weight
    proxy_weight /= total_weight

    image_reader, image_missing, image_components = _official_image_reader_score(row, final_config)
    trace_utility, trace_missing, trace_components = _official_trace_utility_score(row, final_config)
    poster_proxy, proxy_missing, proxy_components = _official_portable_poster_proxy(row, final_config)

    reference_goal = _score(row, "official.reference_goal.fulfillment_score")
    image_proxy = _official_poster_proxy(row)
    image_only_score = None
    if image_reader is not None and image_proxy is not None:
        image_only_score = _clamp(0.80 * image_reader + 0.20 * image_proxy)

    missing = [f"image.{name}" for name in image_missing]
    missing.extend(f"trace.{name}" for name in trace_missing)
    missing.extend(f"proxy.{name}" for name in proxy_missing)

    generation_success = row.get("official.generation_success")
    if generation_success is False:
        return {
            "official.status": "generation_failed",
            "official.hybrid_score": 0.0,
            "official.reader_centric_score": 0.0,
            "official.reader_centric_score_raw": 0.0,
            "official.image_reader_score": round(image_reader, 4) if image_reader is not None else None,
            "official.trace_utility_score": round(trace_utility, 4) if trace_utility is not None else None,
            "official.poster_proxy_score": round(poster_proxy, 4) if poster_proxy is not None else None,
            "official.image_only_score": round(image_only_score, 4) if image_only_score is not None else None,
            "official.hard_gate_cap": 0.0,
            "official.hard_gate_passed": False,
            "official.hard_gate_reasons": "missing_poster_png",
            "official.missing_components": ",".join(missing),
            "official.input_policy": "poster_image_eval_assets_and_portable_trace",
        }

    if image_reader is None or trace_utility is None or poster_proxy is None:
        return {
            "official.status": "unavailable",
            "official.missing_components": ",".join(missing),
            "official.input_policy": "poster_image_eval_assets_and_portable_trace",
        }

    raw = _clamp(image_weight * image_reader + trace_weight * trace_utility + proxy_weight * poster_proxy)
    cap, reasons = _official_hard_gate(row)
    final = min(raw, cap)
    return {
        "official.status": "complete" if not missing else "partial",
        "official.hybrid_score": round(final, 4),
        "official.reader_centric_score": round(final, 4),
        "official.reader_centric_score_raw": round(raw, 4),
        "official.reader_utility_score": round(image_reader, 4),
        "official.image_reader_score": round(image_reader, 4),
        "official.trace_utility_score": round(trace_utility, 4),
        "official.poster_proxy_score": round(poster_proxy, 4),
        "official.image_only_score": round(image_only_score, 4) if image_only_score is not None else None,
        "official.image_poster_proxy_score": round(image_proxy, 4) if image_proxy is not None else None,
        "official.components.qa_answerability": round(image_components["qa_answerability"], 4) if image_components["qa_answerability"] is not None else None,
        "official.components.reference_goal_fulfillment": round(reference_goal, 4) if reference_goal is not None else None,
        "official.components.visual_text_grounding": round(trace_components["trace_visual_text_grounding"], 4) if trace_components["trace_visual_text_grounding"] is not None else None,
        "official.components.image_visual_text_alignment": round(image_components["image_visual_text_alignment"], 4) if image_components["image_visual_text_alignment"] is not None else None,
        "official.components.scan_understanding": round(image_components["scan_understanding"], 4) if image_components["scan_understanding"] is not None else None,
        "official.components.p2p_checklist": round(image_components["p2p_checklist"], 4) if image_components["p2p_checklist"] is not None else None,
        "official.components.section_selection": round(trace_components["section_selection"], 4) if trace_components["section_selection"] is not None else None,
        "official.components.evidence_fidelity": round(trace_components["evidence_fidelity"], 4) if trace_components["evidence_fidelity"] is not None else None,
        "official.components.trace_visual_text_grounding": round(trace_components["trace_visual_text_grounding"], 4) if trace_components["trace_visual_text_grounding"] is not None else None,
        "official.components.layout_health": round(proxy_components["layout_health"], 4) if proxy_components["layout_health"] is not None else None,
        "official.components.readability_safety": round(proxy_components["readability_safety"], 4) if proxy_components["readability_safety"] is not None else None,
        "official.components.visual_hierarchy": round(proxy_components["visual_hierarchy"], 4) if proxy_components["visual_hierarchy"] is not None else None,
        "official.components.legacy_aesthetic_proxy": round(proxy_components["legacy_aesthetic_proxy"], 4) if proxy_components["legacy_aesthetic_proxy"] is not None else None,
        "official.hard_gate_cap": round(cap, 4),
        "official.hard_gate_passed": not reasons and final == raw,
        "official.hard_gate_reasons": ";".join(reasons),
        "official.missing_components": ",".join(missing),
        "official.input_policy": "poster_image_eval_assets_and_portable_trace",
    }


def _diagnostic_reader_centric_final(row: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    final_config = config.get("diagnostic_score") or config.get("final_score") or {}
    reader_weight = float(final_config.get("reader_utility_weight", 0.80))
    proxy_weight = float(final_config.get("legacy_proxy_weight", 0.20))
    total_weight = max(reader_weight + proxy_weight, 1e-9)
    reader_weight /= total_weight
    proxy_weight /= total_weight

    qa_answerability, _ = _weighted_mean([
        ("understanding", _score(row, "paper2poster.qa.avg_understanding_accuracy"), 0.5),
        ("detail", _score(row, "paper2poster.qa.avg_detail_accuracy"), 0.5),
    ])
    reader_goal = _score(row, "reader_goal.fulfillment_score")
    if reader_goal is None:
        reader_goal = _score(row, "internal.reader.reader_goal_coverage")
    grounding = _score(row, "internal.design.visual_text_grounding_score")
    if grounding is None:
        grounding = _score(row, "official.vlm.figure_text_alignment") or _score(row, "internal.vlm.figure_text_alignment")
    scan = _diagnostic_scan_understanding(row)

    utility_weights = final_config.get("reader_utility_weights") or {}
    reader_utility, missing = _weighted_mean([
        ("qa_answerability", qa_answerability, float(utility_weights.get("qa_answerability", 0.35))),
        ("reader_goal_fulfillment", reader_goal, float(utility_weights.get("reader_goal_fulfillment", 0.25))),
        ("visual_text_grounding", grounding, float(utility_weights.get("visual_text_grounding", 0.20))),
        ("scan_understanding", scan, float(utility_weights.get("scan_understanding", 0.20))),
    ])
    legacy_proxy = _score(row, "internal.overall_score")

    if reader_utility is None or legacy_proxy is None:
        return {
            "diagnostic.status": "unavailable",
            "diagnostic.missing_components": ",".join(missing),
        }

    raw = _clamp(reader_weight * reader_utility + proxy_weight * legacy_proxy)
    cap, reasons = _diagnostic_hard_gate(row)
    final = min(raw, cap)
    return {
        "diagnostic.status": "complete" if not missing else "partial",
        "diagnostic.reader_centric_score": round(final, 4),
        "diagnostic.reader_centric_score_raw": round(raw, 4),
        "diagnostic.reader_utility_score": round(reader_utility, 4),
        "diagnostic.legacy_poster_proxy_score": round(legacy_proxy, 4),
        "diagnostic.components.qa_answerability": round(qa_answerability, 4) if qa_answerability is not None else None,
        "diagnostic.components.reader_goal_fulfillment": round(reader_goal, 4) if reader_goal is not None else None,
        "diagnostic.components.visual_text_grounding": round(grounding, 4) if grounding is not None else None,
        "diagnostic.components.scan_understanding": round(scan, 4) if scan is not None else None,
        "diagnostic.hard_gate_cap": round(cap, 4),
        "diagnostic.hard_gate_passed": not reasons and final == raw,
        "diagnostic.hard_gate_reasons": ";".join(reasons),
        "diagnostic.missing_components": ",".join(missing),
        "diagnostic.input_policy": "poster_image_eval_assets_and_agent_trace",
    }


def _final_alias_from_official(row: Dict[str, Any]) -> Dict[str, Any]:
    aliases = {
        "final.status": row.get("official.status"),
        "final.hybrid_score": row.get("official.hybrid_score"),
        "final.reader_centric_score": row.get("official.reader_centric_score"),
        "final.reader_centric_score_raw": row.get("official.reader_centric_score_raw"),
        "final.reader_utility_score": row.get("official.reader_utility_score"),
        "final.image_reader_score": row.get("official.image_reader_score"),
        "final.trace_utility_score": row.get("official.trace_utility_score"),
        "final.poster_proxy_score": row.get("official.poster_proxy_score"),
        "final.image_only_score": row.get("official.image_only_score"),
        "final.components.qa_answerability": row.get("official.components.qa_answerability"),
        "final.components.reference_goal_fulfillment": row.get("official.components.reference_goal_fulfillment"),
        "final.components.visual_text_grounding": row.get("official.components.visual_text_grounding"),
        "final.components.image_visual_text_alignment": row.get("official.components.image_visual_text_alignment"),
        "final.components.scan_understanding": row.get("official.components.scan_understanding"),
        "final.components.section_selection": row.get("official.components.section_selection"),
        "final.components.evidence_fidelity": row.get("official.components.evidence_fidelity"),
        "final.components.layout_health": row.get("official.components.layout_health"),
        "final.components.readability_safety": row.get("official.components.readability_safety"),
        "final.hard_gate_cap": row.get("official.hard_gate_cap"),
        "final.hard_gate_passed": row.get("official.hard_gate_passed"),
        "final.hard_gate_reasons": row.get("official.hard_gate_reasons"),
        "final.missing_components": row.get("official.missing_components"),
        "final.input_policy": row.get("official.input_policy"),
    }
    return {key: value for key, value in aliases.items() if value is not None}


def _evaluate_one(paper_id: str, posters_dir: Path, assets_dir: Path, config: Dict[str, Any], skip_existing: bool) -> Dict[str, Any]:
    method = posters_dir.name
    paper_dir = posters_dir / paper_id
    asset_dir = assets_dir / paper_id
    row: Dict[str, Any] = {"method": method, "paper_id": paper_id}
    if not paper_dir.exists():
        row["status"] = "missing_poster"
        row["official.generation_success"] = False
        return row
    row["status"] = "complete"
    row["official.generation_success"] = _poster_png_path(paper_dir) is not None
    metrics = config.get("metrics") or {}
    models = config.get("models") or {}
    poster = config.get("poster") or {}
    if metrics.get("internal", True):
        row.update(_internal_metrics(paper_dir, float(poster.get("width", 54)), float(poster.get("height", 36))))
    if metrics.get("style_distinctness", True):
        row.update(_style_distinctness_metrics(paper_dir))
    if metrics.get("vlm", False):
        row.update(_vlm_report(paper_dir, str(models.get("vlm_judge") or "gpt-4.1-2025-04-14"), skip_existing))
    if metrics.get("paper2poster_qa", False):
        row.update(_qa_eval(paper_dir, asset_dir, str(models.get("qa_judge") or "gpt-4.1")))
    if metrics.get("p2p_checklist", False):
        row.update(_checklist_eval(paper_dir, asset_dir, str(models.get("checklist_judge") or models.get("vlm_judge") or "gpt-4.1-2025-04-14")))
    row.update(_reference_goal_eval(paper_dir, asset_dir, str(models.get("goal_judge") or models.get("vlm_judge") or "gpt-4.1-2025-04-14"), skip_existing))
    row.update(_official_reader_centric_final(row, config))
    row.update(_goal_coverage_metrics(paper_dir))
    row.update(_reader_critic_metrics(paper_dir))
    row.update(_diagnostic_reader_centric_final(row, config))
    row.update(_final_alias_from_official(row))
    return row


def evaluate(args: argparse.Namespace) -> int:
    load_env()
    config = load_yaml(args.config)
    posters_dir = resolve_path(args.posters_dir or config.get("posters_dir"))
    assets_dir = resolve_path(args.eval_assets_dir or config.get("eval_assets_dir"))
    output_dir = resolve_path(args.output_dir or config.get("output_dir"))
    if posters_dir is None or assets_dir is None or output_dir is None:
        raise ValueError("evaluation requires posters_dir, eval_assets_dir, and output_dir")
    ensure_dir(output_dir)
    if args.dry_run and not (assets_dir / "manifest.json").exists():
        print(f"[evaluate] posters_dir={posters_dir}")
        print(f"[evaluate] eval_assets_dir={assets_dir}")
        print(f"[evaluate] output_dir={output_dir}")
        print(f"[evaluate] missing manifest: {assets_dir / 'manifest.json'}")
        return 0
    manifest = read_manifest(assets_dir)
    selected = split_csv(args.paper_ids) or list(config.get("paper_ids") or [])
    paper_ids = [paper["paper_id"] for paper in manifest.get("papers", []) if not selected or paper["paper_id"] in selected]
    workers = max(1, int(args.workers or (config.get("workers") or {}).get("api", 1)))
    if args.dry_run:
        print(f"[evaluate] posters_dir={posters_dir}")
        print(f"[evaluate] eval_assets_dir={assets_dir}")
        print(f"[evaluate] output_dir={output_dir}")
        print(f"[evaluate] papers={paper_ids}")
        return 0
    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_evaluate_one, paper_id, posters_dir, assets_dir, config, args.skip_existing): paper_id for paper_id in paper_ids}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"[evaluate] {row['method']}/{row['paper_id']}: {row.get('status')}")
    rows.sort(key=lambda row: row["paper_id"])
    summary = _summarize(rows)
    _write_csv(output_dir / "per_paper.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    write_json(output_dir / "latex_tables.json", {"per_paper": rows, "summary": summary})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one generated poster method against fixed eval assets.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--posters_dir", default=None)
    parser.add_argument("--eval_assets_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
