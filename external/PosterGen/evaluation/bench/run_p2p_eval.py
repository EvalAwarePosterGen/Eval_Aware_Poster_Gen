"""Run P2P/P2PEval checklist or full evalv2 metrics on normalized artifacts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import sys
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
        read_json,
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
        read_json,
        run_root,
        write_json,
    )


P2P_ROOT = PROJECT_ROOT / "P2P"


def _load_papers(args: argparse.Namespace) -> List[Dict[str, Any]]:
    manifest = read_json(dataset_root(args.run_id, args.dataset) / "manifest.json", default={})
    papers = manifest.get("papers", [])
    if args.paper_ids:
        wanted = {item.strip() for item in args.paper_ids.split(",") if item.strip()}
        papers = [paper for paper in papers if paper.get("paper_id") in wanted]
    if args.limit is not None:
        papers = papers[: args.limit]
    return papers


def _stage_support_files(workspace: Path):
    eval_root = ensure_dir(workspace / "eval")
    for filename in ("common.yaml", "xgboost_model.joblib"):
        copy_file(P2P_ROOT / "eval" / filename, eval_root / filename)


def _stage_reference(workspace: Path, paper: Dict[str, Any]) -> bool:
    paper_id = str(paper["paper_id"])
    target_dir = ensure_dir(workspace / "eval" / "data" / paper_id)
    copied = False
    explicit_files = {
        "paper.pdf": paper.get("paper_path"),
        "poster.pdf": paper.get("poster_pdf_path"),
        "poster.png": paper.get("reference_poster_path"),
        "checklist.yaml": paper.get("checklist_path"),
    }
    for filename, source in explicit_files.items():
        if source:
            dst = copy_file(Path(source), target_dir / filename)
            copied = copied or bool(dst)

    if paper.get("checklist_path"):
        source_dir = Path(paper.get("checklist_path", "")).parent
        for filename in ("paper.pdf", "poster.pdf", "poster.png", "checklist.yaml"):
            if (target_dir / filename).exists():
                continue
            dst = copy_file(source_dir / filename, target_dir / filename)
            copied = copied or bool(dst)
    return (target_dir / "poster.png").exists() and (target_dir / "checklist.yaml").exists()


def _stage_generated(workspace: Path, run_id: str, method: str, paper_id: str) -> bool:
    source_dir = methods_root(run_id) / method / paper_id
    poster_png = source_dir / "poster.png"
    if not poster_png.exists():
        return False
    target_dir = ensure_dir(workspace / "eval" / "temp-v2" / method / paper_id)
    copy_file(poster_png, target_dir / "poster.png")

    poster_json = source_dir / "poster.json"
    if poster_json.exists():
        copy_file(poster_json, target_dir / "poster.json")
    elif (source_dir / "content" / "story_board.json").exists():
        copy_file(source_dir / "content" / "story_board.json", target_dir / "poster.json")
    else:
        write_json(target_dir / "poster.json", {"method": method, "paper_id": paper_id})
    return True


def _normalized_item_score(items: Dict[str, Any]) -> float:
    total = 0.0
    max_total = 0.0
    for item in items.values():
        if not isinstance(item, dict):
            continue
        score = item.get("score", 0)
        max_score = item.get("max_score", 5)
        if score is None or score < 0:
            score = 0
        total += float(score)
        max_total += float(max_score or 5)
    return total / max_total if max_total else 0.0


def _run_checklist(workspace: Path, method: str, paper_id: str, judge_model: str) -> Dict[str, Any]:
    sys.path.insert(0, str(P2P_ROOT))
    old_cwd = Path.cwd()
    os.chdir(workspace)
    try:
        from eval.eval_checklist import eval_checklist

        ground_truth = f"eval/data/{paper_id}"
        generated = f"eval/temp-v2/{method}/{paper_id}/poster.png"
        result = eval_checklist(ground_truth, generated, judge_model=judge_model)
        return {
            "model": method,
            "file_id": paper_id,
            "common": result.get("common", {}),
            "specific": result.get("specific", {}),
            "common_score": _normalized_item_score(result.get("common", {})),
            "specific_score": _normalized_item_score(result.get("specific", {})),
        }
    finally:
        os.chdir(old_cwd)


def _run_full(workspace: Path, method: str, paper_id: str) -> Dict[str, Any]:
    sys.path.insert(0, str(P2P_ROOT))
    old_cwd = Path.cwd()
    os.chdir(workspace)
    try:
        import evalv2

        evalv2.init()
        result = evalv2.evaluate_pair_v2(method, paper_id)
        result["common_score"] = _normalized_item_score(result.get("common", {}))
        result["specific_score"] = _normalized_item_score(result.get("specific", {}))
        return result
    finally:
        os.chdir(old_cwd)


def _run_p2p_task(
    workspace: Path,
    method: str,
    paper_id: str,
    mode: str,
    judge_model: str,
    checklist_workers: int,
) -> Dict[str, Any]:
    os.environ["P2P_CHECKLIST_WORKERS"] = str(max(1, int(checklist_workers or 1)))
    started = time.perf_counter()
    result = _run_full(workspace, method, paper_id) if mode == "full" else _run_checklist(
        workspace,
        method,
        paper_id,
        judge_model,
    )
    result["duration_seconds"] = round(time.perf_counter() - started, 3)
    return result


def run_eval(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace) if args.workspace else run_root(args.run_id) / "eval_workspaces" / "p2p"
    ensure_dir(workspace)
    _stage_support_files(workspace)

    papers = _load_papers(args)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    status_path = run_root(args.run_id) / "p2p_eval_status.jsonl"
    results_jsonl = run_root(args.run_id) / "results" / "p2p" / "results.jsonl"

    if not papers:
        print("[p2p-eval] no P2PEval papers found; run download_p2peval first")
        return 1

    tasks: List[Tuple[str, str]] = []
    skipped_count = 0
    for paper in papers:
        paper_id = str(paper["paper_id"])
        if not _stage_reference(workspace, paper):
            append_jsonl(status_path, {
                "paper_id": paper_id,
                "status": "skipped",
                "reason": "missing_reference_poster_or_checklist",
            })
            continue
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
            result_path = run_root(args.run_id) / "results" / "p2p" / method / paper_id / "p2p_result.json"
            if args.skip_existing and result_path.exists():
                append_jsonl(status_path, {
                    "paper_id": paper_id,
                    "method": method,
                    "status": "skipped",
                    "mode": args.mode,
                    "reason": "existing_result",
                })
                skipped_count += 1
                continue
            if args.dry_run:
                append_jsonl(status_path, {
                    "paper_id": paper_id,
                    "method": method,
                    "status": "dry_run",
                    "mode": args.mode,
                })
                skipped_count += 1
                continue
            tasks.append((method, paper_id))

    workers = max(1, int(getattr(args, "workers", 1) or 1))
    checklist_workers = max(1, int(getattr(args, "checklist_workers", 10) or 10))
    failed_count = 0
    started = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                _run_p2p_task,
                workspace,
                method,
                paper_id,
                args.mode,
                args.judge_model,
                checklist_workers,
            ): (method, paper_id)
            for method, paper_id in tasks
        }
        for future in as_completed(future_map):
            method, paper_id = future_map[future]
            try:
                result = future.result()
                target_dir = ensure_dir(run_root(args.run_id) / "results" / "p2p" / method / paper_id)
                write_json(target_dir / "p2p_result.json", result)
                append_jsonl(results_jsonl, result)
                append_jsonl(status_path, {
                    "paper_id": paper_id,
                    "method": method,
                    "status": "complete",
                    "mode": args.mode,
                    "duration_seconds": result.get("duration_seconds"),
                })
                print(f"[p2p-eval] {method}/{paper_id}: complete")
            except Exception as exc:
                failed_count += 1
                append_jsonl(status_path, {
                    "paper_id": paper_id,
                    "method": method,
                    "status": "failed",
                    "mode": args.mode,
                    "reason": str(exc),
                })
                print(f"[p2p-eval] {method}/{paper_id}: failed")
                if args.stop_on_error:
                    raise

    elapsed = time.perf_counter() - started
    print(
        f"[p2p-eval] tasks={len(tasks)}, skipped={skipped_count}, failed={failed_count}, "
        f"workers={workers}, checklist_workers={checklist_workers}, elapsed={elapsed:.1f}s"
    )
    return 2 if failed_count else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run P2P/P2PEval metrics.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default="p2peval", help="Dataset folder under eval_runs/<run_id>/datasets")
    parser.add_argument("--methods", default="eval_aware,postergen_original")
    parser.add_argument("--mode", default="checklist", choices=["checklist", "full"])
    parser.add_argument("--judge_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--checklist_workers", type=int, default=10)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
