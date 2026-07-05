"""Batch-generate posters for benchmark papers with PosterGen methods."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

try:
    from .common import (
        POSTERGEN_ROOT,
        append_jsonl,
        dataset_root,
        method_paper_dir,
        python_executable,
        read_json,
        run_command,
        run_root,
    )
    from .normalize_artifacts import normalize_one
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        POSTERGEN_ROOT,
        append_jsonl,
        dataset_root,
        method_paper_dir,
        python_executable,
        read_json,
        run_command,
        run_root,
    )
    from normalize_artifacts import normalize_one


METHOD_FLAGS = {
    "eval_aware": [],
    "eval_aware_layout_safe_repair": [],
    "eval_aware_old_repair": ["--use_old_repair"],
    "postergen_original": ["--disable_eval_aware"],
    "eval_aware_no_optimizer": ["--disable_metric_optimizer"],
    "eval_aware_no_repair": ["--disable_repair"],
    "eval_aware_no_llm_critic": ["--disable_llm_reader_critic"],
    "eval_aware_no_reader_critic": ["--disable_reader_critic"],
}


def _first_existing_logo(filename: str) -> str:
    for path in (POSTERGEN_ROOT / "data").glob(f"*/{filename}"):
        if path.exists():
            return str(path)
    return ""


def _choose_existing_path(candidates: List[Any], fallback_filename: str) -> str:
    for candidate in candidates:
        if candidate and Path(str(candidate)).exists():
            return str(candidate)
    return _first_existing_logo(fallback_filename)


def _load_manifest(dataset: str, run_id: str, manifest_path: str = None) -> Dict[str, Any]:
    if manifest_path:
        return read_json(Path(manifest_path), default={})
    path = dataset_root(run_id, dataset) / "manifest.json"
    return read_json(path, default={})


def _load_postergen_local(limit: int = None) -> List[Dict[str, Any]]:
    papers = []
    for paper_pdf in sorted((POSTERGEN_ROOT / "data").glob("*/paper.pdf")):
        paper_dir = paper_pdf.parent
        papers.append({
            "paper_id": paper_dir.name,
            "title": paper_dir.name.replace("_", " "),
            "paper_path": str(paper_pdf),
            "logo_path": str(paper_dir / "logo.png") if (paper_dir / "logo.png").exists() else None,
            "aff_logo_path": str(paper_dir / "aff.png") if (paper_dir / "aff.png").exists() else None,
        })
        if limit is not None and len(papers) >= limit:
            break
    return papers


def _load_papers(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.dataset == "postergen_local":
        return _load_postergen_local(limit=args.limit)

    manifest = _load_manifest(args.dataset, args.run_id, args.manifest)
    papers = manifest.get("papers", [])
    if args.paper_ids:
        wanted = {item.strip() for item in args.paper_ids.split(",") if item.strip()}
        papers = [paper for paper in papers if paper.get("paper_id") in wanted]
    papers = [
        paper for paper in papers
        if paper.get("paper_path") and Path(str(paper.get("paper_path"))).exists()
    ]
    if args.limit is not None:
        papers = papers[: args.limit]
    return papers


def _method_list(value: str) -> List[str]:
    methods = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [method for method in methods if method not in METHOD_FLAGS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Known: {sorted(METHOD_FLAGS)}")
    return methods


def _command_for(args: argparse.Namespace, method: str, paper: Dict[str, Any], output_dir: Path) -> List[str]:
    paper_path = Path(paper["paper_path"]).resolve()
    paper_dir = paper_path.parent
    logo = _choose_existing_path(
        [paper.get("logo_path"), paper_dir / "logo.png", args.logo_fallback],
        "logo.png",
    )
    aff_logo = _choose_existing_path(
        [paper.get("aff_logo_path"), paper_dir / "aff.png", args.aff_logo_fallback],
        "aff.png",
    )

    command = [
        python_executable(),
        "-m",
        "src.workflow.pipeline",
        "--paper_path",
        str(paper_path),
        "--text_model",
        args.text_model,
        "--vision_model",
        args.vision_model,
        "--poster_width",
        str(args.poster_width),
        "--poster_height",
        str(args.poster_height),
        "--logo",
        logo,
        "--aff_logo",
        aff_logo,
        "--output_dir",
        str(output_dir),
        "--method_name",
        method,
        "--dataset_name",
        args.dataset,
        "--paper_id",
        str(paper["paper_id"]),
        *METHOD_FLAGS[method],
    ]
    if not args.enable_generation_vlm:
        command.append("--disable_post_render_vlm")
    return command


def run_generation(args: argparse.Namespace) -> int:
    papers = _load_papers(args)
    methods = _method_list(args.methods)
    if not papers:
        print(f"[generation] no papers found for dataset={args.dataset}")
        return 1

    failures_path = run_root(args.run_id) / "generation_failures.jsonl"
    for paper in papers:
        paper_id = str(paper["paper_id"])
        for method in methods:
            normalized_dir = method_paper_dir(args.run_id, method, paper_id)
            if args.skip_existing and (normalized_dir / "poster.png").exists():
                print(f"[generation] skip existing {method}/{paper_id}")
                continue

            output_dir = run_root(args.run_id) / "raw_outputs" / method / paper_id
            command = _command_for(args, method, paper, output_dir)
            return_code = run_command(command, cwd=POSTERGEN_ROOT, dry_run=args.dry_run)
            if return_code != 0:
                append_jsonl(failures_path, {
                    "dataset": args.dataset,
                    "method": method,
                    "paper_id": paper_id,
                    "return_code": return_code,
                    "output_dir": str(output_dir),
                })
                if args.stop_on_error:
                    return return_code
                continue

            if not args.dry_run:
                normalize_one(argparse.Namespace(
                    run_id=args.run_id,
                    dataset=args.dataset,
                    method=method,
                    paper_id=paper_id,
                    source_output=str(output_dir),
                    poster_png=None,
                    poster_pptx=None,
                    poster_json=None,
                    content_dir=None,
                ))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-run PosterGen benchmark methods.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default="paper2poster", choices=["paper2poster", "p2peval", "postergen_local", "postergen_enriched"])
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--methods", default="eval_aware,postergen_original")
    parser.add_argument("--paper_ids", default=None, help="Comma-separated paper ids")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--text_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--vision_model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--poster_width", type=float, default=54)
    parser.add_argument("--poster_height", type=float, default=36)
    parser.add_argument("--logo_fallback", default=None)
    parser.add_argument("--aff_logo_fallback", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--enable_generation_vlm", action="store_true", help="Keep PosterGen's in-pipeline post-render VLM judge enabled")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return run_generation(args)


if __name__ == "__main__":
    raise SystemExit(main())
