"""Batch-run Paper2Poster/PosterAgent as an external baseline."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

try:
    from .common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        dataset_root,
        ensure_dir,
        method_paper_dir,
        python_executable,
        read_json,
        run_command,
        run_root,
        safe_id,
        write_json,
    )
    from .normalize_artifacts import normalize_one
    from .paper2poster_assets import format_missing_assets, missing_paper2poster_assets
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        PROJECT_ROOT,
        append_jsonl,
        copy_file,
        dataset_root,
        ensure_dir,
        method_paper_dir,
        python_executable,
        read_json,
        run_command,
        run_root,
        safe_id,
        write_json,
    )
    from normalize_artifacts import normalize_one
    from paper2poster_assets import format_missing_assets, missing_paper2poster_assets


PAPER2POSTER_ROOT = PROJECT_ROOT / "Paper2Poster"
UPSTREAM_PIPELINE = PAPER2POSTER_ROOT / "PosterAgent" / "new_pipeline.py"
MODEL_ALIASES = {
    "gpt-4.1-2025-04-14": "gpt-4.1",
    "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "gpt-4o-2024-08-06": "4o",
}


def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_papers(args: argparse.Namespace) -> List[Dict[str, Any]]:
    manifest = read_json(dataset_root(args.run_id, args.dataset) / "manifest.json", default={})
    papers = manifest.get("papers", [])
    wanted = set(_split_csv(args.paper_ids))
    if wanted:
        papers = [paper for paper in papers if str(paper.get("paper_id")) in wanted]
    if args.limit is not None:
        papers = papers[: args.limit]
    return [paper for paper in papers if paper.get("paper_path") and Path(str(paper["paper_path"])).exists()]


def _method_name(args: argparse.Namespace) -> str:
    model_t = _upstream_model_name(args.model_name_t)
    model_v = _upstream_model_name(args.model_name_v)
    return args.method_name or safe_id(f"paper2poster_{model_t}_{model_v}")


def _upstream_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def _stage_paper_for_upstream(args: argparse.Namespace, paper: Dict[str, Any]) -> str:
    paper_id = safe_id(str(paper["paper_id"]))
    relative_dir = Path(args.stage_dir) / args.run_id / paper_id
    target_dir = ensure_dir(PAPER2POSTER_ROOT / relative_dir)
    copy_file(Path(paper["paper_path"]), target_dir / "paper.pdf")
    source_parent = Path(paper["paper_path"]).parent
    for filename in ("meta.json", "metadata.json", "o3_qa.json"):
        copy_file(source_parent / filename, target_dir / filename)
    if paper.get("meta_path"):
        copy_file(Path(paper["meta_path"]), target_dir / "meta.json")
    return (relative_dir / "paper.pdf").as_posix()


def _patched_pipeline_path(args: argparse.Namespace) -> Path:
    workspace = ensure_dir(run_root(args.run_id) / "eval_workspaces" / "paper2poster_generation")
    patched = workspace / "patched_new_pipeline.py"
    source = UPSTREAM_PIPELINE.read_text(encoding="utf-8")
    source = source.replace(
        "output_dir = f'<{args.model_name_t}_{args.model_name_v}>_generated_posters/{args.poster_path.replace(\"paper.pdf\", \"\")}'",
        "output_dir = f'{args.model_name_t}_{args.model_name_v}_generated_posters/{args.poster_path.replace(\"paper.pdf\", \"\")}'",
    )
    patched.write_text(source, encoding="utf-8")
    return patched


def _generated_root(args: argparse.Namespace) -> str:
    model_t = _upstream_model_name(args.model_name_t)
    model_v = _upstream_model_name(args.model_name_v)
    if args.use_upstream_output_dir and os.name != "nt":
        return f"<{model_t}_{model_v}>_generated_posters"
    return f"{model_t}_{model_v}_generated_posters"


def _command_for(args: argparse.Namespace, poster_path_arg: str) -> List[str]:
    use_upstream = args.use_upstream_output_dir and os.name != "nt"
    runner = ["-m", "PosterAgent.new_pipeline"] if use_upstream else [str(_patched_pipeline_path(args))]
    model_t = _upstream_model_name(args.model_name_t)
    model_v = _upstream_model_name(args.model_name_v)
    command = [
        python_executable(),
        *runner,
        "--poster_path",
        poster_path_arg,
        "--model_name_t",
        model_t,
        "--model_name_v",
        model_v,
        "--poster_width_inches",
        str(args.poster_width_inches),
        "--poster_height_inches",
        str(args.poster_height_inches),
        "--tmp_dir",
        str((run_root(args.run_id) / "eval_workspaces" / "paper2poster_tmp").resolve()),
        "--max_workers",
        str(args.max_workers),
    ]
    if args.no_blank_detection:
        command.append("--no_blank_detection")
    if args.conference_venue:
        command.extend(["--conference_venue", args.conference_venue])
    return command


def _copy_logs_to_normalized(source_output: Path, target_dir: Path):
    content_dir = ensure_dir(target_dir / "content")
    for filename in ("log.json", "detail_log.json"):
        copy_file(source_output / filename, content_dir / filename)
    log = read_json(source_output / "log.json", default={})
    if log:
        total_tokens = (
            int(log.get("input_tokens_t") or 0)
            + int(log.get("output_tokens_t") or 0)
            + int(log.get("input_tokens_v") or 0)
            + int(log.get("output_tokens_v") or 0)
        )
        timing = {
            "overall": {
                "total_runtime_seconds": log.get("time_taken"),
                "total_api_calls": None,
                "total_tokens": total_tokens,
                "source": "paper2poster_log",
            }
        }
        write_json(target_dir / "timing_cost_log.json", timing)


def _artifact_ready(target_dir: Path) -> bool:
    return (target_dir / "poster.png").exists() and (target_dir / "method_meta.json").exists()


def run_generation(args: argparse.Namespace) -> int:
    if not UPSTREAM_PIPELINE.exists():
        print(f"[paper2poster-generation] missing upstream pipeline: {UPSTREAM_PIPELINE}")
        return 1
    missing_assets = missing_paper2poster_assets(PAPER2POSTER_ROOT)
    if missing_assets:
        reason = format_missing_assets(missing_assets)
        print(f"[paper2poster-generation] {reason}")
        append_jsonl(run_root(args.run_id) / "paper2poster_generation_failures.jsonl", {
            "dataset": args.dataset,
            "method": _method_name(args),
            "paper_id": None,
            "return_code": 1,
            "reason": reason,
        })
        return 1

    papers = _load_papers(args)
    if not papers:
        print(f"[paper2poster-generation] no papers found for dataset={args.dataset}")
        return 1

    method = _method_name(args)
    env = {"PYTHONPATH": os.pathsep.join([str(PAPER2POSTER_ROOT), os.environ.get("PYTHONPATH", "")])}
    failures_path = run_root(args.run_id) / "paper2poster_generation_failures.jsonl"
    failed_count = 0

    for paper in papers:
        paper_id = safe_id(str(paper["paper_id"]))
        target_dir = method_paper_dir(args.run_id, method, paper_id)
        if args.skip_existing and (target_dir / "poster.png").exists():
            print(f"[paper2poster-generation] skip existing {method}/{paper_id}")
            continue

        poster_path_arg = _stage_paper_for_upstream(args, paper)
        command = _command_for(args, poster_path_arg)
        return_code = run_command(command, cwd=PAPER2POSTER_ROOT, env=env, dry_run=args.dry_run)
        if return_code != 0:
            failed_count += 1
            append_jsonl(failures_path, {
                "dataset": args.dataset,
                "method": method,
                "paper_id": paper_id,
                "return_code": return_code,
                "reason": "upstream_subprocess_failed",
            })
            if args.stop_on_error:
                return return_code
            continue
        if args.dry_run:
            continue

        source_output = PAPER2POSTER_ROOT / _generated_root(args) / Path(poster_path_arg).parent
        normalize_one(argparse.Namespace(
            run_id=args.run_id,
            dataset=args.dataset,
            method=method,
            paper_id=paper_id,
            source_output=str(source_output),
            poster_png=None,
            poster_pptx=None,
            poster_json=None,
            content_dir=None,
        ))
        if not (target_dir / "poster.png").exists():
            failed_count += 1
            append_jsonl(failures_path, {
                "dataset": args.dataset,
                "method": method,
                "paper_id": paper_id,
                "return_code": return_code,
                "reason": "missing_normalized_poster_png",
                "source_output": str(source_output),
                "target_dir": str(target_dir),
            })
            if args.stop_on_error:
                return 1
            continue
        _copy_logs_to_normalized(source_output, target_dir)
        meta = read_json(target_dir / "method_meta.json", default={})
        meta.update({
            "method": method,
            "dataset": args.dataset,
            "paper_id": paper_id,
            "paper_path": paper.get("paper_path"),
            "source_generator": "Paper2Poster.PosterAgent.new_pipeline",
            "requested_model_name_t": args.model_name_t,
            "requested_model_name_v": args.model_name_v,
            "upstream_model_alias_t": _upstream_model_name(args.model_name_t),
            "upstream_model_alias_v": _upstream_model_name(args.model_name_v),
        })
        write_json(target_dir / "method_meta.json", meta)
        if not _artifact_ready(target_dir):
            failed_count += 1
            append_jsonl(failures_path, {
                "dataset": args.dataset,
                "method": method,
                "paper_id": paper_id,
                "return_code": return_code,
                "reason": "missing_required_normalized_artifact",
                "target_dir": str(target_dir),
            })
            if args.stop_on_error:
                return 1
    return 1 if failed_count else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-run Paper2Poster PosterAgent baseline.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default="postergen_enriched")
    parser.add_argument("--method_name", default=None)
    parser.add_argument("--model_name_t", default="gpt-4.1-2025-04-14")
    parser.add_argument("--model_name_v", default="gpt-4.1-2025-04-14")
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--poster_width_inches", type=int, default=48)
    parser.add_argument("--poster_height_inches", type=int, default=36)
    parser.add_argument("--stage_dir", default="Paper2Poster-data")
    parser.add_argument("--max_workers", type=int, default=10)
    parser.add_argument("--conference_venue", default=None)
    parser.add_argument("--no_blank_detection", action="store_true")
    parser.add_argument("--use_upstream_output_dir", action="store_true", help="Use upstream <model_model> output dir; unsafe on Windows")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_generation(args)


if __name__ == "__main__":
    raise SystemExit(main())
