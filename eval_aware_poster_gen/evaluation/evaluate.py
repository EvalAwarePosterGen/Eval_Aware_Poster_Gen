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


def _evaluate_one(paper_id: str, posters_dir: Path, assets_dir: Path, config: Dict[str, Any], skip_existing: bool) -> Dict[str, Any]:
    method = posters_dir.name
    paper_dir = posters_dir / paper_id
    asset_dir = assets_dir / paper_id
    row: Dict[str, Any] = {"method": method, "paper_id": paper_id}
    if not paper_dir.exists():
        row["status"] = "missing_poster"
        return row
    row["status"] = "complete"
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
