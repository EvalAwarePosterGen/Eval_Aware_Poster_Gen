"""Run reusable Paper2Poster evaluation metrics on normalized artifacts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from .common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        copy_tree,
        dataset_root,
        ensure_dir,
        methods_root,
        python_executable,
        read_json,
        run_command,
        run_root,
        write_json,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        copy_tree,
        dataset_root,
        ensure_dir,
        methods_root,
        python_executable,
        read_json,
        run_command,
        run_root,
        write_json,
    )


PAPER2POSTER_ROOT = PROJECT_ROOT / "Paper2Poster"
PAPER2POSTER_SCRIPT = PAPER2POSTER_ROOT / "Paper2Poster-eval" / "eval_poster_pipeline.py"
BASE_DIR_NAME = "Paper2Poster-data"
SAFE_DEFAULT_METRICS = "qa,word_count,token_count"
OFFICIAL_4O_METRICS = {"judge", "aesthetic_judge"}
LOCAL_MODEL_METRICS = {"stats"}
HEAVY_FIGURE_METRICS = {"figure_count"}
LIGHTWEIGHT_COUNT_METRICS = {"word_count", "token_count"}


def _metrics(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_papers(args: argparse.Namespace) -> List[Dict]:
    manifest = read_json(dataset_root(args.run_id, args.dataset) / "manifest.json", default={})
    papers = manifest.get("papers", [])
    if args.paper_ids:
        wanted = {item.strip() for item in args.paper_ids.split(",") if item.strip()}
        papers = [paper for paper in papers if paper.get("paper_id") in wanted]
    if args.limit is not None:
        papers = papers[: args.limit]
    return papers


def _stage_reference(workspace: Path, paper: Dict) -> Path:
    paper_id = paper["paper_id"]
    source_dir = Path(paper.get("paper_path", "")).parent
    target_dir = ensure_dir(workspace / BASE_DIR_NAME / paper_id)
    for filename in ("paper.pdf", "poster.png", "o3_qa.json", "meta.json", "metadata.json"):
        copy_file(source_dir / filename, target_dir / filename)
    return target_dir


def _metric_unavailable_reason(metric: str, reference_dir: Path, args: argparse.Namespace) -> str | None:
    if metric in OFFICIAL_4O_METRICS and not args.allow_official_4o_judge:
        return "requires_official_gpt_4o_judge_disabled"
    if metric in LOCAL_MODEL_METRICS and not args.allow_local_model_metrics:
        return "requires_local_or_hf_model_ppl_disabled"
    if metric in HEAVY_FIGURE_METRICS and not args.allow_heavy_figure_count:
        return "requires_docling_cuda_figure_count_disabled"
    if metric == "qa" and not (reference_dir / "o3_qa.json").exists():
        return "missing_o3_qa_json"
    if metric == "stats" and not (reference_dir / "poster.png").exists():
        return "missing_reference_poster_png"
    return None


def _stage_generated(workspace: Path, run_id: str, method: str, paper_id: str) -> bool:
    source_dir = methods_root(run_id) / method / paper_id
    poster_png = source_dir / "poster.png"
    if not poster_png.exists():
        return False
    target_dir = ensure_dir(workspace / method / BASE_DIR_NAME / paper_id)
    copy_file(poster_png, target_dir / "poster.png")
    return True


def _copy_results(workspace: Path, run_id: str, method: str, paper_id: str):
    source = workspace / "eval_results" / paper_id / method
    if not source.exists():
        return
    target = run_root(run_id) / "results" / "paper2poster" / method / paper_id
    copy_tree(source, target)


def _copy_metric_result(workspace: Path, run_id: str, method: str, paper_id: str, metric: str):
    expected = {
        "qa": "overall_qa_result.json",
        "judge": "judge_result.json",
        "stats": "stats_result.json",
        "figure_count": "figure_count.json",
        "aesthetic_judge": "aesthetic_judge_result.json",
    }.get(metric)
    if not expected:
        return
    source = workspace / "eval_results" / paper_id / method / expected
    if not source.exists():
        return
    copy_file(source, run_root(run_id) / "results" / "paper2poster" / method / paper_id / expected)


def _result_exists(run_id: str, method: str, paper_id: str, metric: str) -> bool:
    result_dir = run_root(run_id) / "results" / "paper2poster" / method / paper_id
    expected = {
        "qa": "overall_qa_result.json",
        "judge": "judge_result.json",
        "stats": "stats_result.json",
        "word_count": "word_count.json",
        "token_count": "token_count.json",
        "figure_count": "figure_count.json",
        "aesthetic_judge": "aesthetic_judge_result.json",
    }.get(metric)
    return bool(expected and (result_dir / expected).exists())


def _extract_text_from_image(image_path: Path) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("pytesseract and pillow are required for lightweight count metrics") from exc
    try:
        return pytesseract.image_to_string(Image.open(image_path))
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError("tesseract binary not found; install tesseract-ocr") from exc


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_tokens(text: str, model: str = "gpt-4o") -> int:
    try:
        import tiktoken
    except ImportError as exc:
        raise RuntimeError("tiktoken is required for token_count") from exc
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def _run_lightweight_count(run_id: str, method: str, paper_id: str, metric: str) -> Dict[str, Any]:
    poster_png = methods_root(run_id) / method / paper_id / "poster.png"
    if not poster_png.exists():
        raise RuntimeError("missing_normalized_poster_png")
    started = time.perf_counter()
    text = _extract_text_from_image(poster_png)
    if metric == "word_count":
        value_key = "word_count"
        value = _count_words(text)
    elif metric == "token_count":
        value_key = "token_count"
        value = _count_tokens(text)
    else:
        raise RuntimeError(f"unsupported_lightweight_metric:{metric}")
    result_dir = run_root(run_id) / "results" / "paper2poster" / method / paper_id
    write_json(result_dir / f"{metric}.json", {value_key: value})
    return {
        "return_code": 0,
        "status": "complete",
        "value": value,
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


def _run_upstream_metric(
    workspace: Path,
    env: Dict[str, str],
    run_id: str,
    method: str,
    paper_id: str,
    metric: str,
    qa_model_names: str,
    dry_run: bool,
) -> Dict[str, Any]:
    started = time.perf_counter()
    command = [
        python_executable(),
        str(PAPER2POSTER_SCRIPT),
        "--paper_name",
        paper_id,
        "--base_dir",
        BASE_DIR_NAME,
        "--poster_method",
        method,
        "--metric",
        metric,
    ]
    if metric == "qa":
        command.extend(["--qa_model_names", qa_model_names])
    return_code = run_command(command, cwd=workspace, env=env, dry_run=dry_run)
    if return_code == 0 and not dry_run:
        _copy_metric_result(workspace, run_id, method, paper_id, metric)
    return {
        "return_code": return_code,
        "status": "complete" if return_code == 0 else "failed",
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


def run_eval(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace) if args.workspace else run_root(args.run_id) / "eval_workspaces" / "paper2poster"
    ensure_dir(workspace)
    papers = _load_papers(args)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    metrics = _metrics(args.metrics)
    status_path = run_root(args.run_id) / "paper2poster_eval_status.jsonl"
    failed_count = 0
    skipped_count = 0

    if not PAPER2POSTER_SCRIPT.exists():
        print(f"[paper2poster-eval] missing script: {PAPER2POSTER_SCRIPT}")
        return 1

    env = {
        "PYTHONPATH": os.pathsep.join([
            str(PAPER2POSTER_ROOT),
            os.environ.get("PYTHONPATH", ""),
        ])
    }

    tasks: List[Tuple[str, str, str]] = []
    for paper in papers:
        paper_id = str(paper["paper_id"])
        reference_dir = _stage_reference(workspace, paper)
        for method in methods:
            if not _stage_generated(workspace, args.run_id, method, paper_id):
                append_jsonl(status_path, {
                    "paper_id": paper_id,
                    "method": method,
                    "status": "skipped",
                    "reason": "missing_normalized_poster_png",
                })
                skipped_count += 1
                continue
            for metric in metrics:
                if args.skip_existing and _result_exists(args.run_id, method, paper_id, metric):
                    append_jsonl(status_path, {
                        "paper_id": paper_id,
                        "method": method,
                        "metric": metric,
                        "status": "skipped",
                        "reason": "existing_result",
                    })
                    skipped_count += 1
                    continue
                unavailable = _metric_unavailable_reason(metric, reference_dir, args)
                if unavailable:
                    append_jsonl(status_path, {
                        "paper_id": paper_id,
                        "method": method,
                        "metric": metric,
                        "status": "skipped",
                        "reason": unavailable,
                    })
                    skipped_count += 1
                    continue
                if args.dry_run:
                    append_jsonl(status_path, {
                        "paper_id": paper_id,
                        "method": method,
                        "metric": metric,
                        "status": "dry_run",
                    })
                    skipped_count += 1
                    continue
                tasks.append((method, paper_id, metric))

    workers = max(1, int(getattr(args, "workers", 1) or 1))
    started = time.perf_counter()

    def evaluate(task: Tuple[str, str, str]) -> Dict[str, Any]:
        method, paper_id, metric = task
        try:
            if metric in LIGHTWEIGHT_COUNT_METRICS:
                result = _run_lightweight_count(args.run_id, method, paper_id, metric)
            else:
                result = _run_upstream_metric(
                    workspace,
                    env,
                    args.run_id,
                    method,
                    paper_id,
                    metric,
                    args.qa_model_names,
                    args.dry_run,
                )
        except Exception as exc:
            result = {"return_code": 1, "status": "failed", "reason": str(exc)}
        result.update({"method": method, "paper_id": paper_id, "metric": metric})
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(evaluate, task): task for task in tasks}
        for future in as_completed(future_map):
            result = future.result()
            if result.get("status") == "failed" or int(result.get("return_code", 0) or 0) != 0:
                failed_count += 1
            append_jsonl(status_path, result)
            print(f"[paper2poster-eval] {result['method']}/{result['paper_id']} {result['metric']}: {result['status']}")
            if failed_count and args.stop_on_error:
                return int(result.get("return_code", 1) or 1)

    elapsed = time.perf_counter() - started
    print(
        f"[paper2poster-eval] tasks={len(tasks)}, skipped={skipped_count}, failed={failed_count}, "
        f"workers={workers}, elapsed={elapsed:.1f}s"
    )
    return 2 if failed_count else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Paper2Poster reusable metrics.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default="paper2poster", help="Dataset folder under eval_runs/<run_id>/datasets")
    parser.add_argument("--methods", default="eval_aware,postergen_original")
    parser.add_argument("--metrics", default=SAFE_DEFAULT_METRICS, help="Comma-separated Paper2Poster metrics")
    parser.add_argument("--qa_model_names", default="gpt-4.1", help="Comma-separated Paper2Poster QA judge models")
    parser.add_argument(
        "--allow_official_4o_judge",
        action="store_true",
        help="Allow Paper2Poster upstream judge/aesthetic_judge, which are hard-coded to GPT-4o.",
    )
    parser.add_argument(
        "--allow_local_model_metrics",
        action="store_true",
        help="Allow Paper2Poster stats, which loads local/HF PPL models such as Llama/Qwen.",
    )
    parser.add_argument(
        "--allow_heavy_figure_count",
        action="store_true",
        help="Allow upstream figure_count, which uses docling/transformers and can touch CUDA.",
    )
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
