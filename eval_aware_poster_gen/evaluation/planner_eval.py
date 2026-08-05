"""Intrinsic evaluation for ReaderGoalPlanner outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List

from eval_aware_poster_gen.config import ensure_dir, load_env, resolve_path
from eval_aware_poster_gen.generation.core.state.poster_state import TimingMetrics, _get_model_config
from eval_aware_poster_gen.manifest import read_json, split_csv, write_json
from eval_aware_poster_gen.reader_pass_rubric import (
    READER_PASS_KEYS,
    reader_goal_planner_guidance,
    stage_role_alignment,
)


REQUIRED_GOAL_FIELDS = {"goal_id", "stage", "question", "expected_answer", "priority"}
REQUIRED_STAGES = set(READER_PASS_KEYS)
VALID_PRIORITIES = {"must", "should", "nice"}
POSTER_UNSUITABLE_TERMS = {
    "appendix",
    "complete proof",
    "full proof",
    "formal proof",
    "derivation",
    "derive",
    "theorem",
    "lemma",
    "hyperparameter",
    "implementation detail",
    "full paper",
    "all details",
    "supplementary",
}
LLM_SCORE_FIELDS = (
    "relevance_score",
    "completeness_score",
    "reader_centered_score",
    "nonredundancy_score",
    "actionability_score",
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    fields = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "paper_id",
        "status",
        "planner.judge_status",
        "planner.judge_source",
        "planner.goal_count",
        "planner.schema_valid",
        "planner.stage_coverage",
        "planner.stage_role_alignment",
        "planner.must_goal_count",
        "planner.evidence_validity",
        "planner.visual_validity",
        "planner.nonempty_answer_rate",
        "planner.poster_suitability_proxy",
        "planner.relevance_score",
        "planner.completeness_score",
        "planner.reader_centered_score",
        "planner.nonredundancy_score",
        "planner.actionability_score",
        "planner.overall_score",
    ]
    ordered = [field for field in preferred if field in fields]
    ordered.extend(field for field in fields if field not in ordered)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: Dict[str, Any] = {"n": len(rows)}
    status_counts: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
    for status, count in sorted(status_counts.items()):
        out[f"status.{status}.count"] = count
    numeric_fields = sorted({
        key for row in rows for key, value in row.items()
        if key not in {"paper_id", "status", "planner.judge_status", "planner.judge_source"} and _to_float(value) is not None
    })
    for field in numeric_fields:
        values = [_to_float(row.get(field)) for row in rows]
        values = [value for value in values if value is not None]
        if not values:
            continue
        out[f"{field}.mean"] = statistics.fmean(values)
        out[f"{field}.std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        out[f"{field}.ci95"] = 1.96 * out[f"{field}.std"] / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return [out]


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item]
    return [str(value)]


def _clamp(value: Any, default: float = 0.0) -> float:
    number = _to_float(value)
    if number is None:
        number = default
    return max(0.0, min(1.0, number))


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+", text or ""))


def _available_evidence_ids(structured_sections: Dict[str, Any]) -> set[str]:
    sections = structured_sections.get("paper_sections") or []
    return {f"paper_section_{idx + 1}" for idx, _ in enumerate(sections)}


def _available_visual_ids(classified_visuals: Dict[str, Any], figures: Dict[str, Any] | None = None, tables: Dict[str, Any] | None = None) -> set[str]:
    ids: set[str] = set()
    for figure_id in (figures or {}).keys():
        ids.add(f"figure_{figure_id}")
    for table_id in (tables or {}).keys():
        ids.add(f"table_{table_id}")
    for value in classified_visuals.values():
        if isinstance(value, list):
            ids.update(str(item) for item in value if item)
        elif isinstance(value, str) and value:
            ids.add(value)
    return ids


def _goal_text(goal: Dict[str, Any]) -> str:
    return " ".join([
        str(goal.get("question") or ""),
        str(goal.get("expected_answer") or ""),
        str(goal.get("answer_type") or ""),
        str(goal.get("poster_design_hint") or ""),
    ]).strip()


def _poster_suitable(goal: Dict[str, Any]) -> bool:
    text = _goal_text(goal).lower()
    if any(term in text for term in POSTER_UNSUITABLE_TERMS):
        return False
    if _word_count(str(goal.get("expected_answer") or "")) > 90:
        return False
    return True


def _goal_count_score(goal_count: int) -> float:
    if 5 <= goal_count <= 9:
        return 1.0
    if goal_count == 0:
        return 0.0
    if goal_count < 5:
        return goal_count / 5.0
    return max(0.0, 1.0 - (goal_count - 9) * 0.12)


def _must_count_score(must_goal_count: int) -> float:
    if 3 <= must_goal_count <= 5:
        return 1.0
    if must_goal_count < 3:
        return must_goal_count / 3.0
    return max(0.0, 1.0 - (must_goal_count - 5) * 0.15)


def _deterministic_metrics(
    reader_goals: Dict[str, Any],
    structured_sections: Dict[str, Any],
    classified_visuals: Dict[str, Any],
    figures: Dict[str, Any] | None = None,
    tables: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    goals = reader_goals.get("reader_goals") or reader_goals.get("goals") or []
    if not isinstance(goals, list):
        goals = []

    evidence_ids = _available_evidence_ids(structured_sections)
    visual_ids = _available_visual_ids(classified_visuals, figures, tables)
    goal_count = len(goals)

    valid_schema_count = 0
    nonempty_answer_count = 0
    suitable_count = 0
    stages = set()
    must_goal_count = 0
    evidence_total = 0
    evidence_valid = 0
    visual_total = 0
    visual_valid = 0
    stage_role_total = 0
    stage_role_aligned = 0

    invalid_goals = []
    invalid_evidence_refs = []
    invalid_visual_refs = []
    invalid_stage_role_goals = []

    for index, goal in enumerate(goals):
        if not isinstance(goal, dict):
            invalid_goals.append({"index": index, "reason": "not_object"})
            continue

        missing = sorted(field for field in REQUIRED_GOAL_FIELDS if not goal.get(field))
        stage = str(goal.get("stage") or "")
        priority = str(goal.get("priority") or "")
        if stage in REQUIRED_STAGES:
            stages.add(stage)
        if priority == "must":
            must_goal_count += 1
        if priority and priority not in VALID_PRIORITIES:
            missing.append("valid_priority")
        if stage and stage not in REQUIRED_STAGES:
            missing.append("valid_stage")
        if not missing:
            valid_schema_count += 1
        else:
            invalid_goals.append({"goal_id": goal.get("goal_id", f"index_{index}"), "missing_or_invalid": missing})

        if str(goal.get("question") or "").strip() and str(goal.get("expected_answer") or "").strip():
            nonempty_answer_count += 1
        if _poster_suitable(goal):
            suitable_count += 1

        alignment = stage_role_alignment(goal)
        if alignment["expected_stage"] != "ambiguous":
            stage_role_total += 1
            if alignment["aligned"]:
                stage_role_aligned += 1
            else:
                invalid_stage_role_goals.append(alignment)

        for evidence_id in _as_list(goal.get("source_evidence") or goal.get("evidence_ids")):
            evidence_total += 1
            if evidence_id in evidence_ids:
                evidence_valid += 1
            else:
                invalid_evidence_refs.append({"goal_id": goal.get("goal_id"), "evidence_id": evidence_id})

        for visual_id in _as_list(goal.get("required_visuals") or goal.get("visual_ids")):
            visual_total += 1
            if visual_id in visual_ids:
                visual_valid += 1
            else:
                invalid_visual_refs.append({"goal_id": goal.get("goal_id"), "visual_id": visual_id})

    metrics = {
        "goal_count": goal_count,
        "schema_valid": valid_schema_count / max(goal_count, 1),
        "stage_coverage": len(stages.intersection(REQUIRED_STAGES)) / len(REQUIRED_STAGES),
        "must_goal_count": must_goal_count,
        "evidence_validity": evidence_valid / evidence_total if evidence_total else 0.0,
        "visual_validity": visual_valid / visual_total if visual_total else 1.0,
        "stage_role_alignment": stage_role_aligned / stage_role_total if stage_role_total else 1.0,
        "nonempty_answer_rate": nonempty_answer_count / max(goal_count, 1),
        "poster_suitability_proxy": suitable_count / max(goal_count, 1),
        "invalid_goals": invalid_goals,
        "invalid_evidence_refs": invalid_evidence_refs,
        "invalid_visual_refs": invalid_visual_refs,
        "invalid_stage_role_goals": invalid_stage_role_goals,
        "stage_set": sorted(stages),
        "evidence_ref_count": evidence_total,
        "visual_ref_count": visual_total,
    }
    score_terms = [
        _goal_count_score(goal_count),
        metrics["schema_valid"],
        metrics["stage_coverage"],
        metrics["stage_role_alignment"],
        metrics["evidence_validity"],
        metrics["visual_validity"],
        metrics["nonempty_answer_rate"],
        metrics["poster_suitability_proxy"],
    ]
    metrics["deterministic_score"] = sum(score_terms) / len(score_terms)
    return metrics


def _paper_context(structured_sections: Dict[str, Any], narrative_content: Dict[str, Any], classified_visuals: Dict[str, Any]) -> Dict[str, Any]:
    sections = []
    for idx, section in enumerate((structured_sections.get("paper_sections") or [])[:12]):
        content = str(section.get("content") or "")
        words = content.split()
        sections.append({
            "source_id": f"paper_section_{idx + 1}",
            "section_name": section.get("section_name", f"Section {idx + 1}"),
            "section_type": section.get("section_type", "unknown"),
            "content_excerpt": " ".join(words[:120]),
        })
    return {
        "title": structured_sections.get("title", ""),
        "abstract": " ".join(str(structured_sections.get("abstract") or "").split()[:160]),
        "narrative_content": narrative_content,
        "classified_visuals": classified_visuals,
        "paper_sections": sections,
    }


def _llm_judge(
    reader_goals: Dict[str, Any],
    structured_sections: Dict[str, Any],
    narrative_content: Dict[str, Any],
    classified_visuals: Dict[str, Any],
    deterministic: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    prompt = f"""
Evaluate whether these ReaderGoalPlanner outputs define good global reader goals for a scientific poster.

Judge only the reader goals. Do not evaluate the final poster, layout, or storyboard.

Score each dimension from 0.0 to 1.0:
- relevance_score: goals are grounded in the paper's core content.
- completeness_score: goals cover problem, method, result, contribution, and evidence.
- reader_centered_score: goals are phrased as reader-understanding needs, not paper outline labels.
- nonredundancy_score: goals are not repetitive.
- actionability_score: goals are concrete enough for a curator to assign poster sections and visuals.

Unified parallel reader-task rubric:
{reader_goal_planner_guidance()}

Reader-task role expectation: visual-entry goals belong in skim_5s; problem, method, result, contribution, story, and takeaway goals belong in understand_30s; evidence, detail, scope, limitation, availability, and caveat goals belong in deep_read. These are parallel facets, not a reading sequence.

Return strict JSON:
{{
  "relevance_score": 0.0,
  "completeness_score": 0.0,
  "reader_centered_score": 0.0,
  "nonredundancy_score": 0.0,
  "actionability_score": 0.0,
  "overall_score": 0.0,
  "strengths": [],
  "weaknesses": [],
  "rationale": "brief explanation"
}}

Paper context:
{json.dumps(_paper_context(structured_sections, narrative_content, classified_visuals), ensure_ascii=False, indent=2)}

Reader goals:
{json.dumps(reader_goals, ensure_ascii=False, indent=2)}

Deterministic checks:
{json.dumps(deterministic, ensure_ascii=False, indent=2)}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("reader-goal intrinsic evaluator", _get_model_config(model_name), state, "planner_eval")
    response = agent.step(prompt)
    report = extract_json(response.content)
    report["input_tokens"] = response.input_tokens
    report["output_tokens"] = response.output_tokens
    return report


def _sanitize_llm_report(report: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = dict(report)
    for field in LLM_SCORE_FIELDS:
        sanitized[field] = round(_clamp(sanitized.get(field)), 4)
    if "overall_score" in sanitized:
        sanitized["overall_score"] = round(_clamp(sanitized.get("overall_score")), 4)
    else:
        sanitized["overall_score"] = round(sum(sanitized[field] for field in LLM_SCORE_FIELDS) / len(LLM_SCORE_FIELDS), 4)
    return sanitized


def _flatten_row(paper_id: str, status: str, report: Dict[str, Any]) -> Dict[str, Any]:
    deterministic = report.get("deterministic_metrics") or {}
    llm = report.get("llm_judge") or {}
    row: Dict[str, Any] = {
        "paper_id": paper_id,
        "status": status,
        "planner.judge_status": report.get("judge_status", ""),
        "planner.judge_source": report.get("judge_source", ""),
        "planner.goal_count": deterministic.get("goal_count"),
        "planner.schema_valid": round(float(deterministic.get("schema_valid", 0.0)), 4),
        "planner.stage_coverage": round(float(deterministic.get("stage_coverage", 0.0)), 4),
        "planner.stage_role_alignment": round(float(deterministic.get("stage_role_alignment", 0.0)), 4),
        "planner.must_goal_count": deterministic.get("must_goal_count"),
        "planner.evidence_validity": round(float(deterministic.get("evidence_validity", 0.0)), 4),
        "planner.visual_validity": round(float(deterministic.get("visual_validity", 0.0)), 4),
        "planner.nonempty_answer_rate": round(float(deterministic.get("nonempty_answer_rate", 0.0)), 4),
        "planner.poster_suitability_proxy": round(float(deterministic.get("poster_suitability_proxy", 0.0)), 4),
        "planner.overall_score": report.get("overall_score"),
    }
    for field in LLM_SCORE_FIELDS:
        row[f"planner.{field}"] = llm.get(field)
    return row


def _paper_ids_from_posters_dir(posters_dir: Path, selected: Iterable[str] | None = None) -> List[str]:
    selected_ids = [paper_id for paper_id in (selected or []) if paper_id]
    if selected_ids:
        return selected_ids
    return sorted(path.name for path in posters_dir.iterdir() if path.is_dir())


def _evaluate_one(
    paper_id: str,
    posters_dir: Path,
    output_dir: Path,
    model_name: str,
    disable_llm_judge: bool,
    skip_existing: bool,
) -> Dict[str, Any]:
    paper_dir = posters_dir / paper_id
    content_dir = paper_dir / "content"
    report_path = output_dir / paper_id / "planner_eval_report.json"

    if skip_existing and report_path.exists():
        report = read_json(report_path, default={}) or {}
        return _flatten_row(paper_id, report.get("status", "complete"), report)

    if not paper_dir.exists():
        report = {"status": "missing_paper_dir", "judge_status": "skipped", "judge_source": "none", "overall_score": None}
        write_json(report_path, report)
        return _flatten_row(paper_id, "missing_paper_dir", report)

    reader_goals = read_json(content_dir / "reader_goals.json", default=None)
    if not reader_goals:
        report = {"status": "missing_reader_goals", "judge_status": "skipped", "judge_source": "none", "overall_score": None}
        write_json(report_path, report)
        return _flatten_row(paper_id, "missing_reader_goals", report)

    structured_sections = read_json(content_dir / "structured_sections.json", default={}) or {}
    classified_visuals = read_json(content_dir / "classified_visuals.json", default={}) or {}
    narrative_content = read_json(content_dir / "narrative_content.json", default={}) or {}
    figures = read_json(paper_dir / "assets" / "figures.json", default={}) or {}
    tables = read_json(paper_dir / "assets" / "tables.json", default={}) or {}
    deterministic = _deterministic_metrics(reader_goals, structured_sections, classified_visuals, figures, tables)
    report: Dict[str, Any] = {
        "status": "complete",
        "paper_id": paper_id,
        "reader_goals_path": str(content_dir / "reader_goals.json"),
        "deterministic_metrics": deterministic,
        "judge_status": "deterministic_only" if disable_llm_judge else "pending",
        "judge_source": "deterministic",
        "overall_score": round(float(deterministic["deterministic_score"]), 4),
    }

    if not disable_llm_judge:
        try:
            llm_report = _sanitize_llm_report(
                _llm_judge(reader_goals, structured_sections, narrative_content, classified_visuals, deterministic, model_name)
            )
            report["llm_judge"] = llm_report
            report["judge_status"] = "llm_complete"
            report["judge_source"] = "llm"
            report["overall_score"] = llm_report["overall_score"]
        except Exception as exc:
            report["judge_status"] = "llm_failed"
            report["judge_source"] = "deterministic"
            report["llm_error"] = str(exc)

    write_json(report_path, report)
    return _flatten_row(paper_id, "complete", report)


def evaluate_planner(args: argparse.Namespace) -> int:
    load_env()
    posters_dir = resolve_path(args.posters_dir)
    output_dir = resolve_path(args.output_dir)
    if posters_dir is None or output_dir is None:
        raise ValueError("evaluate-planner requires --posters_dir and --output_dir")
    ensure_dir(output_dir)

    selected = split_csv(args.paper_ids)
    paper_ids = _paper_ids_from_posters_dir(posters_dir, selected)
    if args.dry_run:
        print(f"[evaluate-planner] posters_dir={posters_dir}")
        print(f"[evaluate-planner] output_dir={output_dir}")
        print(f"[evaluate-planner] papers={paper_ids}")
        print(f"[evaluate-planner] llm_judge={'disabled' if args.disable_llm_judge else args.judge_model}")
        return 0

    rows = []
    for paper_id in paper_ids:
        row = _evaluate_one(
            paper_id,
            posters_dir,
            output_dir,
            args.judge_model,
            args.disable_llm_judge,
            args.skip_existing,
        )
        rows.append(row)
        print(f"[evaluate-planner] {paper_id}: {row.get('status')} ({row.get('planner.judge_status')})")

    rows.sort(key=lambda row: str(row.get("paper_id", "")))
    _write_csv(output_dir / "planner_eval.csv", rows)
    _write_csv(output_dir / "planner_eval_summary.csv", _summarize(rows))
    write_json(output_dir / "planner_eval.json", {"per_paper": rows, "summary": _summarize(rows)})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ReaderGoalPlanner outputs only.")
    parser.add_argument("--posters_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--judge_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--disable_llm_judge", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return evaluate_planner(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
