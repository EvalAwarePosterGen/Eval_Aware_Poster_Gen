"""Run PosterGen deterministic internal metrics on normalized artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    from .common import append_jsonl, methods_root, read_json, run_root, write_json
except ImportError:  # pragma: no cover - direct script execution
    from common import append_jsonl, methods_root, read_json, run_root, write_json


POSTERGEN_ROOT = Path(__file__).resolve().parents[2]
if str(POSTERGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(POSTERGEN_ROOT))

from src.agents.eval_metrics import PosterMetricEvaluator  # noqa: E402


def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_first_existing(content_dir: Path, filenames: List[str], default: Any) -> Any:
    for filename in filenames:
        data = read_json(content_dir / filename, default=None)
        if data:
            return data
    return default


def _run_one(
    evaluator: PosterMetricEvaluator,
    paper_dir: Path,
    poster_width: float,
    poster_height: float,
    skip_existing: bool,
) -> Dict[str, Any]:
    content_dir = paper_dir / "content"
    metric_path = content_dir / "metric_scores.json"
    if skip_existing and metric_path.exists():
        return {"status": "skipped", "reason": "metric_scores.json already exists"}

    story_board = _load_first_existing(
        content_dir,
        ["repaired_story_board.json", "optimized_story_board.json", "story_board.json"],
        {},
    )
    layout_data = _load_first_existing(
        content_dir,
        ["final_design_layout.json", "styled_layout.json", "initial_layout_data.json"],
        [],
    )
    column_analysis = _load_first_existing(
        content_dir,
        ["final_column_analysis.json", "column_analysis.json"],
        {},
    )
    color_scheme = read_json(content_dir / "color_scheme.json", default={}) or {}

    if not story_board:
        return {"status": "failed", "reason": "missing_story_board"}
    if not layout_data:
        return {"status": "failed", "reason": "missing_layout_data"}

    state = {
        "poster_width": poster_width,
        "poster_height": poster_height,
        "story_board": story_board,
        "optimized_story_board": story_board,
        "design_layout": layout_data,
        "final_column_analysis": column_analysis,
        "color_scheme": color_scheme,
    }
    metrics = evaluator.evaluate(
        state,
        story_board=story_board,
        layout_data=layout_data,
        column_analysis=column_analysis,
    )
    write_json(metric_path, metrics)
    return {
        "status": "complete",
        "metric_scores_path": str(metric_path),
        "overall_score": metrics.get("overall_score"),
    }


def run_internal_eval(args: argparse.Namespace) -> int:
    evaluator = PosterMetricEvaluator()
    root = methods_root(args.run_id)
    methods = set(_split_csv(args.methods))
    paper_ids = set(_split_csv(args.paper_ids))
    status_path = run_root(args.run_id) / "internal_eval_status.jsonl"

    if not root.exists():
        print(f"[internal-eval] no methods dir: {root}")
        return 1

    count = 0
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
            result = _run_one(
                evaluator,
                paper_dir,
                args.poster_width,
                args.poster_height,
                args.skip_existing,
            )
            result.update({"method": method, "paper_id": paper_id})
            append_jsonl(status_path, result)
            print(f"[internal-eval] {method}/{paper_id}: {result['status']}")
            count += 1

    print(f"[internal-eval] processed {count} artifacts")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PosterGen deterministic internal metrics.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--methods", default=None, help="Comma-separated method names; default all")
    parser.add_argument("--paper_ids", default=None, help="Comma-separated paper ids; default all")
    parser.add_argument("--poster_width", type=float, default=54)
    parser.add_argument("--poster_height", type=float, default=36)
    parser.add_argument("--skip_existing", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_internal_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
