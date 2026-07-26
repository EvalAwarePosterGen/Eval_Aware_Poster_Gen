"""Path-based evaluation for generated poster directories."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml
from jinja2 import Template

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


def _bounded_float(value: Any, default: float | None = None) -> float | None:
    number = _to_float(value)
    if number is None:
        return default
    return max(0.0, min(1.0, number))


def _nested_get(value: Dict[str, Any], path: Iterable[str], default: Any = None) -> Any:
    current: Any = value
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _mean_present(values: Iterable[Any]) -> float | None:
    numbers = [_bounded_float(value) for value in values]
    numbers = [value for value in numbers if value is not None]
    return statistics.fmean(numbers) if numbers else None


def _weighted_mean(weighted_values: Iterable[Tuple[str, float, Dict[str, Any]]]) -> float | None:
    numerator = 0.0
    denominator = 0.0
    for key, weight, source in weighted_values:
        value = _bounded_float(source.get(key))
        if value is None:
            continue
        numerator += weight * value
        denominator += weight
    if denominator <= 0.0:
        return None
    return numerator / denominator


def _round_score(value: Any) -> float | None:
    number = _bounded_float(value)
    return round(number, 4) if number is not None else None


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


DEFAULT_FAILURE_AWARE_SCORE_FIELDS = [
    "official.image_only.reader_facing_score",
    "official.image_only.reader_utility_score",
    "legacy.original_metrics.overall_score",
    "legacy.original_metrics.subscores.content_fidelity",
    "legacy.original_metrics.subscores.paperquiz_coverage",
    "legacy.original_metrics.subscores.layout_health",
    "legacy.original_metrics.subscores.readability",
    "legacy.original_metrics.subscores.aesthetic_proxy",
    "legacy.original_metrics.readability_gpt4.1",
    "legacy.original_metrics.qa.avg_detail_accuracy",
    "legacy.original_metrics.qa.avg_understanding_accuracy",
    "legacy.original_metrics.p2p.common_score",
    "legacy.original_metrics.p2p.specific_score",
    "diagnostic.ours_only.reader_goal_fulfillment",
    "diagnostic.ours_only.must_goal_coverage",
    "diagnostic.ours_only.optimizer_delta",
    "diagnostic.ours_only.repair_success",
    "diagnostic.ours_only.overflow_rescue_success",
    "diagnostic.ours_only.evidence_traceability",
]


def _is_success_row(row: Dict[str, Any]) -> bool:
    artifact_value = row.get("generation.success")
    if artifact_value is not None:
        return _to_float(artifact_value) == 1.0
    poster_available = row.get("artifact.poster_available")
    if poster_available is not None:
        return _to_float(poster_available) == 1.0
    return row.get("status") == "complete"


def _summarize_failure_aware(
    rows: List[Dict[str, Any]],
    score_fields: Iterable[str] | None = None,
    group_key: str = "method",
    failure_penalty: float = 0.0,
) -> List[Dict[str, Any]]:
    fields = list(score_fields or DEFAULT_FAILURE_AWARE_SCORE_FIELDS)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(group_key, "unknown")), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for method, group in grouped.items():
        attempted = len(group)
        success_rows = [row for row in group if _is_success_row(row)]
        failure_count = attempted - len(success_rows)
        out: Dict[str, Any] = {
            group_key: method,
            "attempted": attempted,
            "success": len(success_rows),
            "failure": failure_count,
            "success_rate": len(success_rows) / attempted if attempted else 0.0,
        }
        for field in fields:
            success_values = [_to_float(row.get(field)) for row in success_rows]
            success_values = [value for value in success_values if value is not None]
            if not success_values:
                continue
            out[f"{field}.success_only_mean"] = statistics.fmean(success_values)
            penalized_total = sum(success_values) + (attempted - len(success_values)) * failure_penalty
            out[f"{field}.failure_penalized_mean"] = penalized_total / attempted if attempted else 0.0
        summaries.append(out)
    return summaries


def _load_first(content_dir: Path, names: Iterable[str], default: Any) -> Any:
    for name in names:
        value = read_json(content_dir / name, default=None)
        if value:
            return value
    return default


def _internal_metrics(paper_dir: Path, poster_width: float, poster_height: float) -> Dict[str, Any]:
    content_dir = paper_dir / "content"
    story_board = _load_first(content_dir, ["repaired_story_board.json", "optimized_story_board.json", "story_board.json"], {})
    layout_data = _load_first(content_dir, ["final_design_layout.json", "styled_layout.json", "initial_layout_data.json"], [])
    column_analysis = _load_first(content_dir, ["final_column_analysis.json", "column_analysis.json"], {})
    color_scheme = read_json(content_dir / "color_scheme.json", default={}) or {}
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


def _pptx_path(paper_dir: Path) -> Path | None:
    preferred = [
        paper_dir / "poster.pptx",
        paper_dir / f"{paper_dir.name}.pptx",
    ]
    for candidate in preferred:
        if candidate.exists():
            return candidate
    candidates = sorted(path for path in paper_dir.glob("*.pptx") if not path.name.startswith("."))
    return candidates[0] if candidates else None


def _infer_failure_stage(paper_dir: Path, poster_png: Path | None) -> str:
    if not paper_dir.exists():
        return "missing_output_dir"
    if poster_png:
        return "complete"
    content_dir = paper_dir / "content"
    if not content_dir.exists():
        return "no_content_trace"
    if not any((content_dir / name).exists() for name in ["raw.md", "structured_sections.json", "classified_visuals.json"]):
        return "parser"
    if not any((content_dir / name).exists() for name in ["story_board.json", "raw_story_board.json", "optimized_story_board.json"]):
        return "curator_or_storyboard"
    if not any((content_dir / name).exists() for name in ["initial_layout_data.json", "final_design_layout.json", "styled_layout.json"]):
        return "layout"
    if not (content_dir / "styled_layout.json").exists():
        return "font_or_styling"
    return "renderer_or_artifact_export"


def _poster_artifact_status(paper_dir: Path) -> Dict[str, Any]:
    poster_png = _poster_png_path(paper_dir) if paper_dir.exists() else None
    pptx = _pptx_path(paper_dir) if paper_dir.exists() else None
    content_dir = paper_dir / "content"
    trace_files = [
        "reader_goals.json",
        "goal_coverage_report.json",
        "goal_coverage_report_augmented.json",
        "metric_optimizer_trace.json",
        "reader_critic_report.json",
        "eval_aware_summary.json",
    ]
    poster_available = 1 if poster_png else 0
    trace_available = 1 if content_dir.exists() and any((content_dir / name).exists() for name in trace_files) else 0
    method_meta_available = 1 if (paper_dir / "method_meta.json").exists() else 0
    return {
        "artifact.poster_available": poster_available,
        "artifact.poster_png": str(poster_png) if poster_png else "",
        "artifact.pptx_available": 1 if pptx else 0,
        "artifact.method_meta_available": method_meta_available,
        "artifact.trace_available": trace_available,
        "artifact.failure_stage": _infer_failure_stage(paper_dir, poster_png),
        "generation.attempted": 1,
        "generation.success": poster_available,
        "generation.failure": 0 if poster_available else 1,
    }


def _vlm_report(paper_dir: Path, model_name: str, skip_existing: bool) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt

    content_dir = ensure_dir(paper_dir / "content")
    report_path = content_dir / "post_render_vlm_report.json"
    if skip_existing and report_path.exists():
        report = read_json(report_path, default={}) or {}
        return _flatten("internal.vlm", report.get("visual_scores", {}))
    poster_png = _poster_png_path(paper_dir)
    if not poster_png:
        return {"internal.vlm.status": "missing_poster_png"}
    metric_scores = read_json(content_dir / "metric_scores.json", default={}) or {}
    reader_critic_report = read_json(content_dir / "reader_critic_report.json", default={}) or {}
    prompt = Template(load_prompt("config/prompts/post_render_vlm_critic.txt")).render(
        metric_scores=json.dumps(metric_scores, indent=2),
        reader_critic_report=json.dumps(reader_critic_report, indent=2),
    )
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("final visual judge for scientific poster images", _get_model_config(model_name), state, "offline_vlm_eval")
    response = agent.step(_image_message(poster_png, prompt))
    report = extract_json(response.content)
    report.update({"status": "complete", "image_path": str(poster_png), "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
    report = sanitize_vlm_report(report)
    write_json(report_path, report)
    return _flatten("internal.vlm", report.get("visual_scores", {}))


def _qa_eval_report(
    paper_dir: Path,
    asset_dir: Path,
    model_name: str,
    skip_existing: bool = False,
    cache_name: str | None = None,
) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    cache_path = paper_dir / "eval_cache" / cache_name if cache_name else None
    if skip_existing and cache_path and cache_path.exists():
        return read_json(cache_path, default={}) or {}
    qa = read_json(asset_dir / "qa.json", default={}) or {}
    questions = qa.get("questions") or qa.get("qa") or []
    poster_png = _poster_png_path(paper_dir)
    if not questions or not poster_png:
        return {"status": "unavailable", "reason": "missing_questions_or_poster_png"}
    prompt = f"""
Grade whether the poster answers each question.
Return strict JSON: {{"avg_understanding_accuracy": 0.0, "avg_detail_accuracy": 0.0, "scores": [0.0]}}.
Scores must be 0.0-1.0.

Questions:
{json.dumps(questions, ensure_ascii=False, indent=2)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("PaperQuiz-style poster grader", _get_model_config(model_name), state, "qa_eval")
    report = extract_json(agent.step(_image_message(poster_png, prompt)).content) or {}
    report.setdefault("status", "complete")
    if cache_path:
        write_json(cache_path, report)
    return report


def _qa_eval(paper_dir: Path, asset_dir: Path, model_name: str) -> Dict[str, Any]:
    report = _qa_eval_report(paper_dir, asset_dir, model_name)
    return _flatten("paper2poster.qa", report)


def _checklist_eval_report(
    paper_dir: Path,
    asset_dir: Path,
    model_name: str,
    skip_existing: bool = False,
    cache_name: str | None = None,
) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    cache_path = paper_dir / "eval_cache" / cache_name if cache_name else None
    if skip_existing and cache_path and cache_path.exists():
        return read_json(cache_path, default={}) or {}
    checklist_path = asset_dir / "checklist.yaml"
    poster_png = _poster_png_path(paper_dir)
    if not checklist_path.exists() or not poster_png:
        return {"status": "unavailable", "reason": "missing_checklist_or_poster_png"}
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
    report = extract_json(agent.step(_image_message(poster_png, prompt)).content) or {}
    report.setdefault("status", "complete")
    if cache_path:
        write_json(cache_path, report)
    return report


def _checklist_eval(paper_dir: Path, asset_dir: Path, model_name: str) -> Dict[str, Any]:
    report = _checklist_eval_report(paper_dir, asset_dir, model_name)
    write_json(paper_dir / "content" / "p2p_checklist_report.json", report)
    return _flatten("p2p", report)


def _official_image_only_vlm_report(
    paper_dir: Path,
    asset_dir: Path,
    model_name: str,
    skip_existing: bool,
) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    cache_path = paper_dir / "eval_cache" / "official_image_only_vlm_report.json"
    if skip_existing and cache_path.exists():
        return read_json(cache_path, default={}) or {}
    poster_png = _poster_png_path(paper_dir)
    if not poster_png:
        return {"status": "missing_poster_png"}

    qa = read_json(asset_dir / "qa.json", default={}) or {}
    checklist: Dict[str, Any] = {}
    checklist_path = asset_dir / "checklist.yaml"
    if checklist_path.exists():
        with open(checklist_path, "r", encoding="utf-8") as f:
            checklist = yaml.safe_load(f) or {}
    questions = qa.get("questions") or qa.get("qa") or []
    prompt = f"""
You are evaluating a scientific poster as a reader. Use only the poster image and the shared evaluation assets below.
Do not assume access to the generation trace, storyboard, layout JSON, optimizer logs, or paper source text.

Return strict JSON with numeric 0.0-1.0 scores:
{{
  "readability": 0.0,
  "layout_balance": 0.0,
  "visual_hierarchy": 0.0,
  "aesthetic_coherence": 0.0,
  "scan_understanding": 0.0,
  "visual_text_grounding": 0.0,
  "hard_gate_cap": 1.0,
  "hard_gate_reasons": []
}}

Definitions:
- readability: text legibility, font size, contrast, and density from the poster image.
- layout_balance: whether columns/regions are spatially balanced without hard overflow.
- visual_hierarchy: whether the reader can identify the title, main claim, method, results, and takeaways.
- aesthetic_coherence: consistency of color, typography, spacing, and visual style.
- scan_understanding: how well a reader can understand the paper in a 5-30 second scan.
- visual_text_grounding: whether figures/tables/images visibly support nearby text instead of feeling unrelated.
- hard_gate_cap: cap the final reader-facing score when hard failures exist, such as unreadable text, severe overflow, missing main result, or unrelated visuals.

Shared QA questions:
{json.dumps(questions, ensure_ascii=False, indent=2)}

Shared checklist:
{yaml.safe_dump(checklist, allow_unicode=True, sort_keys=False)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("official image-only poster reader judge", _get_model_config(model_name), state, "official_image_only_eval")
    report = extract_json(agent.step(_image_message(poster_png, prompt)).content) or {}
    report.setdefault("status", "complete")
    report["input_policy"] = "poster_image_and_shared_eval_assets_only"
    write_json(cache_path, report)
    return report


def _official_score_from_components(components: Dict[str, Any]) -> Dict[str, Any]:
    reader_utility = _weighted_mean([
        ("qa_answerability", 0.35, components),
        ("checklist_fulfillment", 0.25, components),
        ("scan_understanding", 0.25, components),
        ("visual_text_grounding", 0.15, components),
    ])
    if reader_utility is None:
        return {}
    uncapped = reader_utility
    hard_gate_cap = _bounded_float(components.get("hard_gate_cap"), 1.0)
    reader_facing = min(uncapped, hard_gate_cap if hard_gate_cap is not None else 1.0)
    return {
        "reader_utility_score": round(reader_utility, 4),
        "reader_facing_score_uncapped": round(uncapped, 4),
        "reader_facing_score": round(reader_facing, 4),
    }


def _official_image_only_metrics(
    paper_dir: Path,
    asset_dir: Path,
    models: Dict[str, Any],
    skip_existing: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "official.image_only.input_policy": "poster_image_and_shared_eval_assets_only",
    }
    if not _poster_png_path(paper_dir):
        out.update({
            "official.image_only.status": "missing_poster_image",
            "official.image_only.reader_facing_score": 0.0,
        })
        return out

    qa_report = _qa_eval_report(
        paper_dir,
        asset_dir,
        str(models.get("qa_judge") or "gpt-4.1"),
        skip_existing=skip_existing,
        cache_name="official_shared_qa_report.json",
    )
    checklist_report = _checklist_eval_report(
        paper_dir,
        asset_dir,
        str(models.get("checklist_judge") or models.get("vlm_judge") or "gpt-4.1-2025-04-14"),
        skip_existing=skip_existing,
        cache_name="official_shared_checklist_report.json",
    )
    visual_report = _official_image_only_vlm_report(
        paper_dir,
        asset_dir,
        str(models.get("vlm_judge") or "gpt-4.1-2025-04-14"),
        skip_existing=skip_existing,
    )

    components: Dict[str, Any] = {
        "qa_answerability": _mean_present([
            qa_report.get("avg_detail_accuracy"),
            qa_report.get("avg_understanding_accuracy"),
        ]),
        "checklist_fulfillment": _mean_present([
            checklist_report.get("common_score"),
            checklist_report.get("specific_score"),
        ]),
        "scan_understanding": visual_report.get("scan_understanding"),
        "visual_text_grounding": visual_report.get("visual_text_grounding"),
        "readability": visual_report.get("readability"),
        "layout_balance": visual_report.get("layout_balance"),
        "visual_hierarchy": visual_report.get("visual_hierarchy"),
        "aesthetic_coherence": visual_report.get("aesthetic_coherence"),
        "hard_gate_cap": visual_report.get("hard_gate_cap", 1.0),
    }
    for key, value in components.items():
        out[f"official.image_only.{key}"] = _round_score(value)
    out.update({
        f"official.image_only.{key}": value
        for key, value in _official_score_from_components(components).items()
        if value is not None
    })
    out["official.image_only.status"] = "complete"
    if visual_report.get("hard_gate_reasons"):
        out["official.image_only.hard_gate_reasons.count"] = len(visual_report.get("hard_gate_reasons") or [])
    return out


def _copy_metric(source: Dict[str, Any], source_key: str, target: Dict[str, Any], target_key: str) -> None:
    if source_key in source:
        target[target_key] = source[source_key]


def _legacy_original_metrics(
    paper_dir: Path,
    asset_dir: Path,
    config: Dict[str, Any],
    skip_existing: bool,
    emit_compat_fields: bool = False,
) -> Dict[str, Any]:
    models = config.get("models") or {}
    poster = config.get("poster") or {}
    out: Dict[str, Any] = {
        "legacy.original_metrics.input_policy": "poster_trace_plus_shared_eval_assets",
    }
    compat: Dict[str, Any] = {}
    if not _poster_png_path(paper_dir):
        out["legacy.original_metrics.status"] = "missing_poster_image"
        return out

    internal = _internal_metrics(paper_dir, float(poster.get("width", 54)), float(poster.get("height", 36)))
    vlm = _vlm_report(paper_dir, str(models.get("vlm_judge") or "gpt-4.1-2025-04-14"), skip_existing)
    qa_report = _qa_eval_report(
        paper_dir,
        asset_dir,
        str(models.get("qa_judge") or "gpt-4.1"),
        skip_existing=skip_existing,
        cache_name="legacy_original_qa_report.json",
    )
    checklist_report = _checklist_eval_report(
        paper_dir,
        asset_dir,
        str(models.get("checklist_judge") or models.get("vlm_judge") or "gpt-4.1-2025-04-14"),
        skip_existing=skip_existing,
        cache_name="legacy_original_checklist_report.json",
    )
    qa = _flatten("paper2poster.qa", qa_report)
    checklist = _flatten("p2p", checklist_report)
    compat.update(internal)
    compat.update(vlm)
    compat.update(qa)
    compat.update(checklist)

    _copy_metric(compat, "internal.overall_score", out, "legacy.original_metrics.overall_score")
    _copy_metric(compat, "internal.subscores.content_fidelity", out, "legacy.original_metrics.subscores.content_fidelity")
    _copy_metric(compat, "internal.subscores.paperquiz_coverage", out, "legacy.original_metrics.subscores.paperquiz_coverage")
    _copy_metric(compat, "internal.subscores.layout_health", out, "legacy.original_metrics.subscores.layout_health")
    _copy_metric(compat, "internal.subscores.readability", out, "legacy.original_metrics.subscores.readability")
    _copy_metric(compat, "internal.subscores.aesthetic_proxy", out, "legacy.original_metrics.subscores.aesthetic_proxy")
    _copy_metric(compat, "internal.layout.layout_health", out, "legacy.original_metrics.layout_health")
    _copy_metric(compat, "internal.vlm.readability", out, "legacy.original_metrics.readability_gpt4.1")
    _copy_metric(compat, "internal.vlm.layout_balance", out, "legacy.original_metrics.layout_balance_gpt4.1")
    _copy_metric(compat, "paper2poster.qa.avg_detail_accuracy", out, "legacy.original_metrics.qa.avg_detail_accuracy")
    _copy_metric(compat, "paper2poster.qa.avg_understanding_accuracy", out, "legacy.original_metrics.qa.avg_understanding_accuracy")
    _copy_metric(compat, "p2p.common_score", out, "legacy.original_metrics.p2p.common_score")
    _copy_metric(compat, "p2p.specific_score", out, "legacy.original_metrics.p2p.specific_score")
    out["legacy.original_metrics.status"] = "complete" if "legacy.original_metrics.overall_score" in out else "partial"
    if emit_compat_fields:
        out.update(compat)
    return out


def _optimizer_delta(trace: Any, metric_scores: Dict[str, Any]) -> float | None:
    if not isinstance(trace, list) or not trace:
        return None
    start = _to_float(trace[0].get("current_score") if isinstance(trace[0], dict) else None)
    final_score = _to_float(metric_scores.get("overall_score"))
    if start is None:
        return None
    if final_score is None:
        last = trace[-1] if isinstance(trace[-1], dict) else {}
        delta = _to_float(last.get("score_delta"))
        final_score = start + delta if delta is not None else None
    if final_score is None:
        return None
    return round(final_score - start, 4)


def _accepted_optimizer_actions(trace: Any) -> int | None:
    if not isinstance(trace, list):
        return None
    return sum(1 for item in trace if isinstance(item, dict) and item.get("selected"))


def _diagnostic_ours_only_metrics(
    paper_dir: Path,
    method_family: str,
    artifact_status: Dict[str, Any],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "diagnostic.ours_only.input_policy": "ours_agent_trace_only",
        "diagnostic.ours_only.failure_stage": artifact_status.get("artifact.failure_stage", ""),
    }
    if method_family not in {"ours", "ours_ablation", "auto"}:
        out.update({
            "diagnostic.ours_only.status": "unavailable",
            "diagnostic.ours_only.reason": f"method_family={method_family}",
        })
        return out

    content_dir = paper_dir / "content"
    trace_probe = [
        content_dir / "reader_goals.json",
        content_dir / "goal_coverage_report.json",
        content_dir / "goal_coverage_report_augmented.json",
        content_dir / "metric_optimizer_trace.json",
        content_dir / "reader_critic_report.json",
        content_dir / "eval_aware_summary.json",
    ]
    if not content_dir.exists() or not any(path.exists() for path in trace_probe):
        out.update({
            "diagnostic.ours_only.status": "unavailable",
            "diagnostic.ours_only.reason": "missing_ours_trace",
        })
        return out

    goal_report = _load_first(content_dir, ["goal_coverage_report_augmented.json", "goal_coverage_report.json"], {})
    metric_scores = read_json(content_dir / "metric_scores.json", default={}) or {}
    summary = read_json(content_dir / "eval_aware_summary.json", default={}) or {}
    repair = read_json(content_dir / "layout_safe_repair_report.json", default={}) or {}
    self_critique = read_json(content_dir / "storyboard_self_critique.json", default={}) or {}
    validation = read_json(content_dir / "storyboard_validation_report.json", default={}) or {}
    trace = read_json(content_dir / "metric_optimizer_trace.json", default=[]) or []

    metric_scores = metric_scores or summary.get("metric_scores") or {}
    layout_metrics = metric_scores.get("layout") or {}
    overflow_count = _to_float(layout_metrics.get("overflow_count"))
    repair_pre = repair.get("pre_repair") or {}
    repair_post = repair.get("post_repair") or {}
    pre_overflow = _to_float(repair_pre.get("overflow_count"))
    post_overflow = _to_float(repair_post.get("overflow_count"))
    repair_success = None
    if repair:
        if post_overflow is not None and pre_overflow is not None:
            repair_success = 1.0 if post_overflow <= pre_overflow else 0.0
        elif repair.get("status") == "complete":
            repair_success = 1.0

    evidence_traceability = _mean_present([
        self_critique.get("evidence_grounding_score"),
        validation.get("evidence_grounding_score"),
        _nested_get(metric_scores, ["content", "source_fidelity_proxy"]),
    ])
    values = {
        "reader_goal_fulfillment": goal_report.get("overall_score"),
        "must_goal_coverage": goal_report.get("must_goal_coverage"),
        "optimizer_delta": _optimizer_delta(trace, metric_scores),
        "repair_success": repair_success,
        "overflow_rescue_success": 1.0 if overflow_count == 0 else 0.0 if overflow_count is not None else None,
        "evidence_traceability": evidence_traceability,
    }
    for key, value in values.items():
        if value is not None:
            out[f"diagnostic.ours_only.{key}"] = round(float(value), 4)
    accepted_count = _accepted_optimizer_actions(trace)
    if accepted_count is not None:
        out["diagnostic.ours_only.accepted_optimizer_actions"] = accepted_count
    out["diagnostic.ours_only.status"] = "complete" if artifact_status.get("artifact.poster_available") == 1 else "generation_failed"
    return out


def _configured_tracks(config: Dict[str, Any]) -> Dict[str, bool]:
    evaluation = config.get("evaluation") or {}
    tracks = evaluation.get("tracks")
    if not tracks:
        return {}
    if isinstance(tracks, list):
        tracks = {str(name): True for name in tracks}
    return {
        "official_image_only": bool(tracks.get("official_image_only") or tracks.get("official.image_only")),
        "legacy_original_metrics": bool(tracks.get("legacy_original_metrics") or tracks.get("legacy.original_metrics")),
        "diagnostic_ours_only": bool(tracks.get("diagnostic_ours_only") or tracks.get("diagnostic.ours_only")),
    }


def _method_name(posters_dir: Path, config: Dict[str, Any]) -> str:
    evaluation = config.get("evaluation") or {}
    return str(config.get("method") or config.get("method_name") or evaluation.get("method") or posters_dir.name)


def _evaluate_one(paper_id: str, posters_dir: Path, assets_dir: Path, config: Dict[str, Any], skip_existing: bool) -> Dict[str, Any]:
    method = _method_name(posters_dir, config)
    paper_dir = posters_dir / paper_id
    asset_dir = assets_dir / paper_id
    row: Dict[str, Any] = {"method": method, "paper_id": paper_id}
    artifact_status = _poster_artifact_status(paper_dir)
    row.update(artifact_status)
    if not paper_dir.exists():
        row["status"] = "missing_poster"
    else:
        row["status"] = "complete" if artifact_status.get("artifact.poster_available") == 1 else "generation_failed"

    tracks = _configured_tracks(config)
    if tracks:
        evaluation = config.get("evaluation") or {}
        models = config.get("models") or {}
        if tracks.get("official_image_only"):
            row.update(_official_image_only_metrics(paper_dir, asset_dir, models, skip_existing))
        if tracks.get("legacy_original_metrics"):
            row.update(_legacy_original_metrics(
                paper_dir,
                asset_dir,
                config,
                skip_existing,
                emit_compat_fields=bool(evaluation.get("emit_compat_fields", False)),
            ))
        if tracks.get("diagnostic_ours_only"):
            method_family = str(evaluation.get("method_family") or config.get("method_family") or "auto")
            row.update(_diagnostic_ours_only_metrics(paper_dir, method_family, artifact_status))
        return row

    if not paper_dir.exists():
        return row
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
    return row


def evaluate(args: argparse.Namespace) -> int:
    load_env()
    config = load_yaml(args.config)
    poster_config = config.get("poster_config")
    if poster_config:
        poster_config_path = resolve_path(poster_config)
        if poster_config_path:
            os.environ["EAPG_POSTER_CONFIG"] = str(poster_config_path)
    if args.method:
        config["method"] = args.method
    if args.method_family:
        evaluation_config = dict(config.get("evaluation") or {})
        evaluation_config["method_family"] = args.method_family
        config["evaluation"] = evaluation_config
        config["method_family"] = args.method_family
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
    evaluation = config.get("evaluation") or {}
    failure_aware_summary = _summarize_failure_aware(
        rows,
        score_fields=evaluation.get("score_fields") or DEFAULT_FAILURE_AWARE_SCORE_FIELDS,
        failure_penalty=float(evaluation.get("failure_penalty", 0.0)),
    )
    _write_csv(output_dir / "per_paper.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    _write_csv(output_dir / "summary_failure_aware.csv", failure_aware_summary)
    write_json(output_dir / "latex_tables.json", {
        "per_paper": rows,
        "summary": summary,
        "summary_failure_aware": failure_aware_summary,
    })
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one generated poster method against fixed eval assets.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--posters_dir", default=None)
    parser.add_argument("--eval_assets_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--method", default=None, help="Override the method label used in summary tables.")
    parser.add_argument("--method_family", default=None, choices=["ours", "ours_ablation", "external", "auto"], help="Controls whether ours-only diagnostics may read agent traces.")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
