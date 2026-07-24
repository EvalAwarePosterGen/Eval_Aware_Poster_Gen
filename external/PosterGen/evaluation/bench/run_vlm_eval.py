"""Run post-render VLM judging for normalized poster artifacts."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jinja2 import Template

try:
    from .common import append_jsonl, methods_root, read_json, run_root, write_json
except ImportError:  # pragma: no cover - direct script execution
    from common import append_jsonl, methods_root, read_json, run_root, write_json


POSTERGEN_ROOT = Path(__file__).resolve().parents[2]
if str(POSTERGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(POSTERGEN_ROOT))

from src.agents.vlm_score_utils import sanitize_vlm_report  # noqa: E402
from src.state.poster_state import TimingMetrics, _get_model_config  # noqa: E402


def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _run_one(paper_dir: Path, vision_model: str, skip_existing: bool, dry_run: bool) -> Dict[str, Any]:
    from utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt

    content_dir = paper_dir / "content"
    report_path = content_dir / "post_render_vlm_report.json"
    if skip_existing and report_path.exists():
        return {"status": "skipped", "reason": "post_render_vlm_report.json already exists"}

    poster_png = paper_dir / "poster.png"
    if not poster_png.exists():
        return {"status": "failed", "reason": "missing_poster_png"}
    if dry_run:
        return {"status": "dry_run", "poster_png": str(poster_png)}

    metric_scores = read_json(content_dir / "metric_scores.json", default={}) or {}
    reader_critic_report = read_json(content_dir / "reader_critic_report.json", default={}) or {}
    prompt = Template(load_prompt("config/prompts/post_render_vlm_critic.txt")).render(
        metric_scores=json.dumps(metric_scores, indent=2),
        reader_critic_report=json.dumps(reader_critic_report, indent=2),
    )
    image_data = base64.b64encode(poster_png.read_bytes()).decode()
    messages = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
    ]
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent(
        "final visual judge for scientific poster images",
        _get_model_config(vision_model),
        state,
        "offline_post_render_vlm_critic",
    )
    response = agent.step(json.dumps(messages))
    report = extract_json(response.content)
    report["status"] = "complete"
    report["image_path"] = str(poster_png)
    report["input_tokens"] = response.input_tokens
    report["output_tokens"] = response.output_tokens
    report = sanitize_vlm_report(report)
    write_json(report_path, report)
    return {
        "status": "complete",
        "report_path": str(report_path),
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
    }


def run_vlm_eval(args: argparse.Namespace) -> int:
    root = methods_root(args.run_id)
    methods = set(_split_csv(args.methods))
    paper_ids = set(_split_csv(args.paper_ids))
    status_path = run_root(args.run_id) / "vlm_eval_status.jsonl"
    if not root.exists():
        print(f"[vlm-eval] no methods dir: {root}")
        return 1

    tasks: List[Tuple[str, str, Path]] = []
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        if methods and method not in methods:
            continue
        for paper_dir in sorted(method_dir.iterdir()):
            if not paper_dir.is_dir():
                continue
            paper_id = paper_dir.name
            if paper_ids and paper_id not in paper_ids:
                continue
            tasks.append((method, paper_id, paper_dir))

    workers = max(1, int(getattr(args, "workers", 1) or 1))
    failed_count = 0
    started = time.perf_counter()

    def evaluate(task: Tuple[str, str, Path]) -> Dict[str, Any]:
        method, paper_id, paper_dir = task
        item_started = time.perf_counter()
        try:
            result = _run_one(paper_dir, args.vision_model, args.skip_existing, args.dry_run)
        except Exception as exc:
            result = {"status": "failed", "reason": str(exc)}
        result.update({
            "method": method,
            "paper_id": paper_id,
            "duration_seconds": round(time.perf_counter() - item_started, 3),
        })
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(evaluate, task): task for task in tasks}
        for future in as_completed(future_map):
            result = future.result()
            if result.get("status") == "failed":
                failed_count += 1
                if args.stop_on_error:
                    append_jsonl(status_path, result)
                    print(f"[vlm-eval] {result['method']}/{result['paper_id']}: failed")
                    raise RuntimeError(result.get("reason", "vlm_eval_failed"))
            append_jsonl(status_path, result)
            print(f"[vlm-eval] {result['method']}/{result['paper_id']}: {result['status']}")

    elapsed = time.perf_counter() - started
    print(
        f"[vlm-eval] processed {len(tasks)} artifacts "
        f"with workers={workers}, failed={failed_count}, elapsed={elapsed:.1f}s"
    )
    return 2 if failed_count else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run offline post-render VLM judging for normalized artifacts.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--vision_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_vlm_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
