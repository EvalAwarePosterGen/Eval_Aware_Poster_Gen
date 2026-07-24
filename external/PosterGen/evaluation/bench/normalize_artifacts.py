"""Normalize generated poster artifacts into the benchmark run directory."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

try:
    from .common import (
        copy_file,
        copy_tree,
        find_poster_png,
        find_poster_pptx,
        method_paper_dir,
        read_json,
        run_root,
        safe_id,
        write_json,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        copy_file,
        copy_tree,
        find_poster_png,
        find_poster_pptx,
        method_paper_dir,
        read_json,
        run_root,
        safe_id,
        write_json,
    )


def _load_existing_index(index_path: Path) -> List[Dict[str, Any]]:
    return read_json(index_path, default=[])


def _upsert_index(index_path: Path, row: Dict[str, Any]):
    rows = _load_existing_index(index_path)
    rows = [
        existing for existing in rows
        if not (
            existing.get("method") == row.get("method")
            and existing.get("paper_id") == row.get("paper_id")
            and existing.get("dataset") == row.get("dataset")
        )
    ]
    rows.append(row)
    rows.sort(key=lambda item: (str(item.get("dataset")), str(item.get("method")), str(item.get("paper_id"))))
    write_json(index_path, rows)


def normalize_one(args: argparse.Namespace) -> Dict[str, Any]:
    source_output = Path(args.source_output).resolve() if args.source_output else None
    source_meta = read_json(source_output / "method_meta.json", default={}) if source_output else {}

    method = args.method or source_meta.get("method") or "external_import"
    paper_id = args.paper_id or source_meta.get("paper_id")
    if not paper_id and source_output:
        paper_id = source_meta.get("poster_name") or source_output.name
    paper_id = safe_id(str(paper_id or "paper"))

    target_dir = method_paper_dir(args.run_id, method, paper_id)

    poster_name = source_meta.get("poster_name") if isinstance(source_meta, dict) else None
    poster_png = Path(args.poster_png).resolve() if args.poster_png else None
    if poster_png is None and source_output:
        poster_png = find_poster_png(source_output, poster_name=poster_name)
    poster_pptx = Path(args.poster_pptx).resolve() if args.poster_pptx else None
    if poster_pptx is None and source_output:
        poster_pptx = find_poster_pptx(source_output, poster_name=poster_name)
    poster_json = Path(args.poster_json).resolve() if args.poster_json else None

    copied_png = copy_file(poster_png, target_dir / "poster.png") if poster_png else None
    copied_pptx = copy_file(poster_pptx, target_dir / "poster.pptx") if poster_pptx else None
    copied_json = copy_file(poster_json, target_dir / "poster.json") if poster_json else None

    content_dir = Path(args.content_dir).resolve() if args.content_dir else None
    if content_dir is None and source_output and (source_output / "content").exists():
        content_dir = source_output / "content"
    if content_dir and content_dir.exists():
        copy_tree(content_dir, target_dir / "content")

    if source_output:
        copy_file(source_output / "timing_cost_log.json", target_dir / "timing_cost_log.json")

    meta = {
        **source_meta,
        "dataset": args.dataset or source_meta.get("dataset"),
        "method": method,
        "paper_id": paper_id,
        "source_output": str(source_output) if source_output else None,
        "poster_png": str(copied_png) if copied_png else None,
        "poster_pptx": str(copied_pptx) if copied_pptx else None,
        "poster_json": str(copied_json) if copied_json else None,
        "content_dir": str(target_dir / "content") if (target_dir / "content").exists() else None,
        "normalized_dir": str(target_dir),
    }
    write_json(target_dir / "method_meta.json", meta)
    _upsert_index(run_root(args.run_id) / "artifact_manifest.json", meta)
    print(f"[normalize] {method}/{paper_id} -> {target_dir}")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize generated poster artifacts.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--paper_id", default=None)
    parser.add_argument("--source_output", default=None, help="PosterGen/PaperX/etc output directory")
    parser.add_argument("--poster_png", default=None, help="Explicit poster PNG path")
    parser.add_argument("--poster_pptx", default=None, help="Explicit poster PPTX path")
    parser.add_argument("--poster_json", default=None, help="Optional structured poster JSON path")
    parser.add_argument("--content_dir", default=None, help="Optional content artifact directory")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    normalize_one(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
