"""Score one normalized method directory without requiring a multi-method run."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    from .common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        ensure_dir,
        python_executable,
        read_json,
        run_command,
        write_json,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        ensure_dir,
        python_executable,
        read_json,
        run_command,
        write_json,
    )


POSTERGEN_ROOT = Path(__file__).resolve().parents[2]
if str(POSTERGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(POSTERGEN_ROOT))

from src.agents.eval_metrics import PosterMetricEvaluator  # noqa: E402

try:
    from .run_internal_eval import _run_one as run_internal_one
except ImportError:  # pragma: no cover - direct script execution
    from run_internal_eval import _run_one as run_internal_one


PAPER2POSTER_ROOT = PROJECT_ROOT / "Paper2Poster"
PAPER2POSTER_SCRIPT = PAPER2POSTER_ROOT / "Paper2Poster-eval" / "eval_poster_pipeline.py"
P2P_ROOT = PROJECT_ROOT / "P2P"
BASE_DIR_NAME = "Paper2Poster-data"
SAFE_PAPER2POSTER_METRICS = "qa,word_count,token_count,figure_count"
OFFICIAL_4O_METRICS = {"judge", "aesthetic_judge"}
LOCAL_MODEL_METRICS = {"stats"}


def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _disabled_paper2poster_metric_reason(metric: str, args: argparse.Namespace) -> str | None:
    if metric in OFFICIAL_4O_METRICS and not args.allow_official_4o_judge:
        return "requires_official_gpt_4o_judge_disabled"
    if metric in LOCAL_MODEL_METRICS and not args.allow_local_model_metrics:
        return "requires_local_or_hf_model_ppl_disabled"
    return None


def _paper_dirs(method_dir: Path, paper_ids: List[str], limit: int | None) -> List[Path]:
    wanted = set(paper_ids)
    dirs = [
        path for path in sorted(method_dir.iterdir())
        if path.is_dir() and not path.name.startswith("_") and (not wanted or path.name in wanted)
    ]
    return dirs[:limit] if limit is not None else dirs


def _load_dataset_papers(dataset_dir: Path | None, paper_ids: List[str], limit: int | None) -> List[Dict[str, Any]]:
    if not dataset_dir:
        return []
    manifest = read_json(dataset_dir / "manifest.json", default={})
    papers = manifest.get("papers", []) if isinstance(manifest, dict) else []
    if not papers:
        papers = []
        for paper_dir in sorted(dataset_dir.iterdir()):
            if not paper_dir.is_dir():
                continue
            papers.append({
                "paper_id": paper_dir.name,
                "paper_path": str(paper_dir / "paper.pdf"),
                "checklist_path": str(paper_dir / "checklist.yaml"),
            })
    wanted = set(paper_ids)
    if wanted:
        papers = [paper for paper in papers if str(paper.get("paper_id")) in wanted]
    return papers[:limit] if limit is not None else papers


def _dataset_by_id(dataset_dir: Path | None, paper_ids: List[str], limit: int | None) -> Dict[str, Dict[str, Any]]:
    return {str(paper.get("paper_id")): paper for paper in _load_dataset_papers(dataset_dir, paper_ids, limit)}


def _stage_paper2poster_reference(workspace: Path, paper: Dict[str, Any]) -> bool:
    paper_id = str(paper["paper_id"])
    source_dir = Path(paper.get("paper_path", "")).parent
    target_dir = ensure_dir(workspace / BASE_DIR_NAME / paper_id)
    copied = False
    for filename in ("paper.pdf", "poster.png", "o3_qa.json", "meta.json", "metadata.json"):
        copied = bool(copy_file(source_dir / filename, target_dir / filename)) or copied
    return copied and (target_dir / "paper.pdf").exists()


def _stage_paper2poster_generated(workspace: Path, method_dir: Path, method: str, paper_id: str) -> bool:
    poster_png = method_dir / paper_id / "poster.png"
    if not poster_png.exists():
        return False
    target_dir = ensure_dir(workspace / method / BASE_DIR_NAME / paper_id)
    copy_file(poster_png, target_dir / "poster.png")
    return True


def _score_paper2poster(
    method_dir: Path,
    method: str,
    dataset_dir: Path | None,
    output_dir: Path,
    args: argparse.Namespace,
) -> int:
    if not dataset_dir:
        print("[score-method-dir] paper2poster skipped: --dataset_dir is required")
        return 0
    if not PAPER2POSTER_SCRIPT.exists():
        print(f"[score-method-dir] paper2poster skipped: missing script {PAPER2POSTER_SCRIPT}")
        return 1

    paper_ids = _split_csv(args.paper_ids)
    dataset = _dataset_by_id(dataset_dir, paper_ids, args.limit)
    metrics = _split_csv(args.paper2poster_metrics)
    workspace = Path(args.workspace) if args.workspace else output_dir / "_workspaces" / "paper2poster"
    ensure_dir(workspace)
    status_path = output_dir / "score_status.jsonl"
    env = {
        "PYTHONPATH": os.pathsep.join([
            str(PAPER2POSTER_ROOT),
            os.environ.get("PYTHONPATH", ""),
        ])
    }

    for paper_id, paper in dataset.items():
        if not _stage_paper2poster_reference(workspace, paper):
            append_jsonl(status_path, {"metric_group": "paper2poster", "paper_id": paper_id, "status": "skipped", "reason": "missing_reference"})
            continue
        if not _stage_paper2poster_generated(workspace, method_dir, method, paper_id):
            append_jsonl(status_path, {"metric_group": "paper2poster", "paper_id": paper_id, "status": "skipped", "reason": "missing_poster_png"})
            continue
        for metric in metrics:
            disabled_reason = _disabled_paper2poster_metric_reason(metric, args)
            if disabled_reason:
                append_jsonl(status_path, {
                    "metric_group": "paper2poster",
                    "paper_id": paper_id,
                    "metric": metric,
                    "status": "skipped",
                    "reason": disabled_reason,
                })
                continue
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
                command.extend(["--qa_model_names", args.paper2poster_qa_model_names])
            return_code = run_command(command, cwd=workspace, env=env, dry_run=args.dry_run)
            append_jsonl(status_path, {
                "metric_group": "paper2poster",
                "paper_id": paper_id,
                "metric": metric,
                "return_code": return_code,
                "status": "complete" if return_code == 0 else "failed",
            })
            if return_code != 0 and args.stop_on_error:
                return return_code
        result_source = workspace / "eval_results" / paper_id / method
        result_target = output_dir / "paper2poster" / paper_id
        if result_source.exists() and not args.dry_run:
            if result_target.exists():
                import shutil

                shutil.rmtree(result_target)
            import shutil

            shutil.copytree(result_source, result_target)
    return 0


def _stage_p2p_support_files(workspace: Path):
    eval_root = ensure_dir(workspace / "eval")
    for filename in ("common.yaml", "xgboost_model.joblib"):
        copy_file(P2P_ROOT / "eval" / filename, eval_root / filename)


def _stage_p2p_reference(workspace: Path, paper: Dict[str, Any]) -> bool:
    paper_id = str(paper["paper_id"])
    source = Path(paper.get("checklist_path") or paper.get("paper_path", "")).parent
    target = ensure_dir(workspace / "eval" / "data" / paper_id)
    for filename in ("paper.pdf", "poster.pdf", "poster.png", "checklist.yaml"):
        copy_file(source / filename, target / filename)
    return (target / "poster.png").exists() and (target / "checklist.yaml").exists()


def _stage_p2p_generated(workspace: Path, method_dir: Path, method: str, paper_id: str) -> bool:
    source = method_dir / paper_id
    poster_png = source / "poster.png"
    if not poster_png.exists():
        return False
    target = ensure_dir(workspace / "eval" / "temp-v2" / method / paper_id)
    copy_file(poster_png, target / "poster.png")
    if (source / "poster.json").exists():
        copy_file(source / "poster.json", target / "poster.json")
    elif (source / "content" / "story_board.json").exists():
        copy_file(source / "content" / "story_board.json", target / "poster.json")
    else:
        write_json(target / "poster.json", {"method": method, "paper_id": paper_id})
    return True


def _score_p2p(
    method_dir: Path,
    method: str,
    dataset_dir: Path | None,
    output_dir: Path,
    args: argparse.Namespace,
) -> int:
    if not dataset_dir:
        print("[score-method-dir] p2p skipped: --dataset_dir is required")
        return 0

    paper_ids = _split_csv(args.paper_ids)
    dataset = _dataset_by_id(dataset_dir, paper_ids, args.limit)
    workspace = Path(args.workspace) if args.workspace else output_dir / "_workspaces" / "p2p"
    ensure_dir(workspace)
    _stage_p2p_support_files(workspace)
    status_path = output_dir / "score_status.jsonl"

    sys.path.insert(0, str(P2P_ROOT))
    for paper_id, paper in dataset.items():
        if not _stage_p2p_reference(workspace, paper):
            append_jsonl(status_path, {"metric_group": "p2p", "paper_id": paper_id, "status": "skipped", "reason": "missing_reference_or_checklist"})
            continue
        if not _stage_p2p_generated(workspace, method_dir, method, paper_id):
            append_jsonl(status_path, {"metric_group": "p2p", "paper_id": paper_id, "status": "skipped", "reason": "missing_poster_png"})
            continue
        if args.dry_run:
            append_jsonl(status_path, {"metric_group": "p2p", "paper_id": paper_id, "status": "dry_run"})
            continue
        try:
            old_cwd = Path.cwd()
            os.chdir(workspace)
            if args.p2p_mode == "full":
                import evalv2

                evalv2.init()
                result = evalv2.evaluate_pair_v2(method, paper_id)
            else:
                from eval.eval_checklist import eval_checklist

                raw = eval_checklist(
                    f"eval/data/{paper_id}",
                    f"eval/temp-v2/{method}/{paper_id}/poster.png",
                    judge_model=args.p2p_judge_model,
                )
                result = {
                    "model": method,
                    "file_id": paper_id,
                    "common": raw.get("common", {}),
                    "specific": raw.get("specific", {}),
                    "common_score": _normalized_item_score(raw.get("common", {})),
                    "specific_score": _normalized_item_score(raw.get("specific", {})),
                }
            os.chdir(old_cwd)
            target = ensure_dir(output_dir / "p2p" / paper_id)
            write_json(target / "p2p_result.json", result)
            append_jsonl(status_path, {"metric_group": "p2p", "paper_id": paper_id, "status": "complete", "mode": args.p2p_mode})
        except Exception as exc:
            try:
                os.chdir(old_cwd)
            except Exception:
                pass
            append_jsonl(status_path, {"metric_group": "p2p", "paper_id": paper_id, "status": "failed", "reason": str(exc)})
            if args.stop_on_error:
                raise
    return 0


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


def _score_internal(method_dir: Path, args: argparse.Namespace, output_dir: Path) -> int:
    evaluator = PosterMetricEvaluator()
    paper_ids = _split_csv(args.paper_ids)
    status_path = output_dir / "score_status.jsonl"
    processed = 0
    for paper_dir in _paper_dirs(method_dir, paper_ids, args.limit):
        result = run_internal_one(evaluator, paper_dir, args.poster_width, args.poster_height, args.skip_existing)
        result.update({"metric_group": "internal", "paper_id": paper_dir.name})
        append_jsonl(status_path, result)
        print(f"[score-method-dir] internal/{paper_dir.name}: {result['status']}")
        processed += 1
    print(f"[score-method-dir] internal processed {processed} artifacts")
    return 0


def score_method_dir(args: argparse.Namespace) -> int:
    method_dir = Path(args.method_dir).resolve()
    if not method_dir.exists():
        print(f"[score-method-dir] missing method_dir: {method_dir}")
        return 1
    method = args.method or method_dir.name
    dataset_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
    output_dir = ensure_dir(Path(args.output_dir).resolve() if args.output_dir else method_dir / "_results")
    metrics = set(_split_csv(args.metrics))

    if "internal" in metrics:
        code = _score_internal(method_dir, args, output_dir)
        if code != 0 and args.stop_on_error:
            return code
    if "paper2poster" in metrics:
        code = _score_paper2poster(method_dir, method, dataset_dir, output_dir, args)
        if code != 0 and args.stop_on_error:
            return code
    if "p2p" in metrics:
        code = _score_p2p(method_dir, method, dataset_dir, output_dir, args)
        if code != 0 and args.stop_on_error:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score one normalized method directory by path.")
    parser.add_argument("--method_dir", required=True, help="Directory containing <paper_id>/poster.png artifacts")
    parser.add_argument("--dataset_dir", default=None, help="Benchmark dataset directory with manifest.json or paper folders")
    parser.add_argument("--method", default=None, help="Method name; defaults to method_dir name")
    parser.add_argument("--metrics", default="internal", help="Comma-separated: internal,paper2poster,p2p")
    parser.add_argument("--paper2poster_metrics", default=SAFE_PAPER2POSTER_METRICS, help="Comma-separated Paper2Poster metrics")
    parser.add_argument("--paper2poster_qa_model_names", default="gpt-4.1")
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
    parser.add_argument("--p2p_mode", default="checklist", choices=["checklist", "full"])
    parser.add_argument("--p2p_judge_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--poster_width", type=float, default=54)
    parser.add_argument("--poster_height", type=float, default=36)
    parser.add_argument("--output_dir", default=None, help="Defaults to <method_dir>/_results")
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return score_method_dir(args)


if __name__ == "__main__":
    raise SystemExit(main())
